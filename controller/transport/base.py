# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""The protocol for every remote observation and lifecycle command, and its records.

The SSH transport and the fake transport share one safety contract: an
observation proves ownership, and readiness includes the exact model alias.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, NamedTuple, Protocol

from controller.operations import DeploymentSpec, NodeAssignment
from controller.telemetry import NodeTelemetry

CANARY_FINISH_REASONS = frozenset({"stop", "length"})
MAX_LOG_LINES = 500
_COMPLETION_PATH_RE = re.compile(r"/[A-Za-z0-9/._~-]{0,255}\Z")
_FINISH_REASON_RE = re.compile(r"[a-z_]{1,32}\Z")


class UnitState(str, Enum):
    UNKNOWN = "unknown"
    STARTING = "starting"
    RUNNING = "running"
    STOPPED = "stopped"
    FAILED = "failed"


@dataclass(frozen=True)
class NodeObservation:
    """Fresh facts that lifecycle decisions about one node rest on.

    ``deployment_id`` is set only when the transport can prove that the running
    unit belongs to that deployment. A process with ``managed=False`` is never
    stopped by the orchestrator. ``served_aliases`` comes from the endpoint's
    model list, so a healthy wrong model is never accepted as ready.
    """

    node_id: str
    reachable: bool
    free_memory_bytes: int
    unit_state: UnitState = UnitState.UNKNOWN
    deployment_id: str | None = None
    active_alias: str | None = None
    served_aliases: tuple[str, ...] = ()
    endpoint_healthy: bool = False
    managed: bool = False
    message: str = ""
    facts: Mapping[str, Any] = field(default_factory=dict)

    @property
    def is_process_running(self) -> bool:
        # The container of a launcher that failed can still run, and load a model.
        return self.unit_state in {UnitState.STARTING, UnitState.RUNNING} or bool(
            self.facts.get("container_running")
        )

    @property
    def shows_workload(self) -> bool:
        """Any trace of a deployment: owner, live process, endpoint, or alias."""
        return (
            self.deployment_id is not None
            or self.is_process_running
            or self.endpoint_healthy
            or bool(self.active_alias)
            or bool(self.served_aliases)
        )

    def ready_for(self, deployment_id: str, expected_alias: str) -> bool:
        return (
            self.reachable
            and self.managed
            and self.deployment_id == deployment_id
            and self.unit_state == UnitState.RUNNING
            and self.endpoint_healthy
            and self.served_aliases == (expected_alias,)
        )

    def ready_for_assignment(
        self, assignment: NodeAssignment, spec: DeploymentSpec
    ) -> bool:
        """Whether one rank is ready; a worker serves no endpoint to check."""
        if assignment.is_worker:
            return (
                self.reachable
                and self.managed
                and self.deployment_id == spec.deployment_id
                and self.unit_state == UnitState.RUNNING
            )
        return self.ready_for(spec.deployment_id, spec.expected_alias)

    def stopped_for(self, deployment_id: str, minimum_free_memory_bytes: int) -> bool:
        """Whether no process, endpoint or alias is left and the memory is free."""
        owns_target = self.deployment_id == deployment_id
        return (
            self.reachable
            and not owns_target
            and not self.is_process_running
            and not self.endpoint_healthy
            and not self.active_alias
            and not self.served_aliases
            and self.free_memory_bytes >= minimum_free_memory_bytes
        )

    def evidence_of(self, deployment_id: str) -> Mapping[str, Any]:
        """What a deployment left on the node, whatever workload the node shows.

        ``status`` and ``exit_code`` describe its container. ``exited`` is a proven
        exit after a completed launch, ``launcher_failed`` a launch that failed.
        """
        evidence: Mapping[str, Any] = self.facts.get("evidence", {})
        return evidence.get(deployment_id, {})


@dataclass(frozen=True)
class PreflightCheck:
    """The outcome of one read-only launch gate on a node."""

    name: str
    passed: bool
    message: str = ""
    remediation: str = ""


@dataclass(frozen=True)
class CommandResult:
    ok: bool
    message: str = ""
    code: str = "ok"
    # The node or its systemd did not answer, so the command may have taken effect.
    answer_lost: bool = False


@dataclass(frozen=True)
class LogChunk:
    lines: tuple[str, ...]
    next_cursor: str | None


def clamp_log_lines(requested: int) -> int:
    """Bound the number of log lines that one remote call returns."""
    return max(1, min(int(requested), MAX_LOG_LINES))


@dataclass(frozen=True)
class CanaryRequest:
    """One bounded chat completion; its values come from a reviewed spec."""

    timeout_seconds: int
    max_tokens: int
    prompt: str
    completion_path: str = "/v1/chat/completions"

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0 or self.max_tokens <= 0:
            raise ValueError("completion canary timeout and tokens must be positive")
        if not self.prompt.strip():
            raise ValueError("completion canary prompt must not be empty")
        if not _COMPLETION_PATH_RE.fullmatch(self.completion_path):
            raise ValueError("completion canary path must be a plain absolute URL path")

    def payload(self, alias: str) -> dict[str, Any]:
        return {
            "model": alias,
            "messages": [{"role": "user", "content": self.prompt}],
            "max_tokens": self.max_tokens,
            "temperature": 0,
        }


def canary_request_for(spec: DeploymentSpec) -> CanaryRequest | None:
    """Return the enabled completion canary of a spec, or ``None``.

    A spec persisted before the canary existed has no settings and stays
    without one. Malformed settings raise ``ValueError``.
    """
    settings = spec.profile.get("completion_canary")
    if not isinstance(settings, Mapping) or settings.get("enabled") is not True:
        return None
    timeout = settings.get("timeout_s")
    max_tokens = settings.get("max_tokens")
    prompt = settings.get("prompt")
    path = settings.get("completion_path", "/v1/chat/completions")
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, int)
        or isinstance(max_tokens, bool)
        or not isinstance(max_tokens, int)
        or not isinstance(prompt, str)
        or not isinstance(path, str)
    ):
        raise ValueError("completion canary settings are malformed")
    return CanaryRequest(timeout, max_tokens, prompt, path)


@dataclass(frozen=True)
class CanaryResult:
    """Evidence from one completion canary, never the prompt or generated text."""

    passed: bool
    code: str = "ok"
    message: str = ""
    http_status: int | None = None
    latency_ms: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None

    def evidence(self) -> dict[str, Any]:
        """Return the facts that may enter the journal."""
        return {
            "passed": self.passed,
            "http_status": self.http_status,
            "latency_ms": self.latency_ms,
            "completion_tokens": self.completion_tokens,
            "finish_reason": self.finish_reason,
        }


class _Completion(NamedTuple):
    """What a chat completion body reports; a missing or malformed fact is None."""

    content: str | None = None
    finish_reason: str | None = None
    tokens: int | None = None


def _parse_completion(body: str) -> _Completion:
    try:
        document = _mapping_or_empty(json.loads(body))
    except (ValueError, RecursionError):
        return _Completion()
    choices = document.get("choices")
    choice = (
        _mapping_or_empty(choices[0]) if isinstance(choices, list) and choices else {}
    )
    content = _mapping_or_empty(choice.get("message")).get("content")
    if not isinstance(content, str):
        content = None
    finish_reason = choice.get("finish_reason")
    if not isinstance(finish_reason, str):
        finish_reason = None
    elif not _FINISH_REASON_RE.fullmatch(finish_reason):
        # The reason reaches the journal, which holds no model text.
        finish_reason = "other"
    tokens = _mapping_or_empty(document.get("usage")).get("completion_tokens")
    if not isinstance(tokens, int) or isinstance(tokens, bool):
        tokens = None
    return _Completion(content, finish_reason, tokens)


def _mapping_or_empty(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def evaluate_canary_response(
    http_status: int | None, body: str, latency_ms: int | None
) -> CanaryResult:
    """Decide whether one chat completion proves the endpoint can generate.

    Empty ``content`` still passes: a reasoning model may spend every token on
    reasoning.
    """
    completion = _parse_completion(body)
    finish_reason = completion.finish_reason
    if http_status != 200:
        failure = f"completion canary returned HTTP {http_status or 'no response'}"
    elif finish_reason not in CANARY_FINISH_REASONS:
        failure = f"completion canary finished with {finish_reason or 'no choice'}"
    elif completion.tokens is None or completion.tokens <= 0:
        failure = "completion canary generated no completion tokens"
    else:
        failure = ""
    return CanaryResult(
        passed=not failure,
        code="completion_canary_failed" if failure else "ok",
        message=failure or "completion canary passed",
        http_status=http_status,
        latency_ms=latency_ms,
        completion_tokens=completion.tokens,
        finish_reason=finish_reason,
    )


def copy_prompt(lines: Sequence[str]) -> str:
    """Return the prompt that asks a model to repeat ``lines``."""
    return (
        "Copy the following lines exactly, character for character, and output "
        "nothing else (no code fence):\n" + "\n".join(lines)
    )


@dataclass(frozen=True)
class CopyResult:
    """Text-free outcome of one copy probe.

    ``verdict`` is ``pass`` when every line came back as a whole line, ``fail``
    when a reply with content missed one, and ``inconclusive`` when there was
    no content (a timeout, or all tokens spent on reasoning) or the token limit
    cut the copy short.
    """

    verdict: str
    matched_lines: int
    lines: int
    http_status: int | None = None
    latency_ms: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None

    def evidence(self) -> dict[str, Any]:
        """Return the facts that may enter the journal."""
        return {
            "verdict": self.verdict,
            "matched_lines": self.matched_lines,
            "lines": self.lines,
            "http_status": self.http_status,
            "latency_ms": self.latency_ms,
            "completion_tokens": self.completion_tokens,
            "finish_reason": self.finish_reason,
        }


def evaluate_copy_response(
    http_status: int | None, body: str, latency_ms: int | None, lines: Sequence[str]
) -> CopyResult:
    """Judge how many of ``lines`` one copy probe's reply repeats."""
    completion = _parse_completion(body)
    content = completion.content or ""
    # A reasoning model may reach the limit mid-copy; a runaway reply is
    # longer than the copy and still fails.
    cut_short = completion.finish_reason == "length" and len(content) < len(
        "\n".join(lines)
    )
    if http_status != 200 or not content.strip() or cut_short:
        verdict, matched = "inconclusive", 0
    else:
        reply = set(content.splitlines())
        matched = sum(line in reply for line in lines)
        verdict = "pass" if matched == len(lines) else "fail"
    return CopyResult(
        verdict,
        matched,
        len(lines),
        http_status,
        latency_ms,
        completion.tokens,
        completion.finish_reason,
    )


class NodeTransport(Protocol):
    """Synchronous access to the nodes.

    Implementations accept no arbitrary commands: ``spec`` is an allowlisted
    profile projection and ``assignment`` the role of one node.
    """

    def sample_telemetry(self, node_id: str) -> NodeTelemetry:
        """Read resource counters without observing or changing the lifecycle."""

    def observe(self, node_id: str) -> NodeObservation:
        """Return fresh facts; an unreachable node has ``reachable=False``."""

    def preflight(
        self, node_id: str, spec: DeploymentSpec, assignment: NodeAssignment
    ) -> Sequence[PreflightCheck]:
        """Run the read-only launch gates, before any deployment is stopped."""

    def drain(self, node_id: str, deployment_id: str) -> CommandResult:
        """Optionally reject new traffic before the deployment is stopped."""

    def start(
        self, node_id: str, spec: DeploymentSpec, assignment: NodeAssignment
    ) -> CommandResult:
        """Start exactly the named deployment role using its allowlisted profile."""

    def stop(
        self,
        node_id: str,
        deployment_id: str,
        *,
        timeout_seconds: float,
        force: bool = False,
    ) -> CommandResult:
        """Stop exactly one managed role; ``force`` escalates for that role only."""

    def recover(self, spec: DeploymentSpec) -> CommandResult:
        """Run the profile's reviewed stop path once runtime identity is proven.

        Implementations must reject unknown processes.
        """

    def completion_canary(
        self, node_id: str, spec: DeploymentSpec, request: CanaryRequest
    ) -> CanaryResult:
        """Send one chat completion to the endpoint that readiness observes.

        Implementations judge it with :func:`evaluate_canary_response` and
        return no text.
        """

    def copy_probe(
        self,
        node_id: str,
        spec: DeploymentSpec,
        request: CanaryRequest,
        lines: Sequence[str],
    ) -> CopyResult:
        """Send ``request``, whose prompt asks for ``lines``, like a canary.

        Implementations judge the reply with :func:`evaluate_copy_response` and
        return no text; a failed request is inconclusive.
        """

    def logs(
        self,
        node_id: str,
        deployment_id: str,
        cursor: str | None = None,
        limit: int = 100,
    ) -> LogChunk:
        """Return a bounded log tail of one named deployment."""

    def metrics(self, node_id: str, spec: DeploymentSpec) -> tuple[str, ...] | None:
        """Read the Prometheus samples of the endpoint that readiness observes.

        Returns a bounded number of bounded lines of the ``vllm:`` families and
        ``process_start_time_seconds``, without comments, histogram buckets or
        ``_created`` series; ``None`` when the endpoint returned no metrics.
        """

    def kernel_faults(
        self, node_id: str, limit: int, since: int | None = None
    ) -> LogChunk:
        """Return the last GPU fault lines (Xid, GPU lost) of this boot's kernel log.

        The journal is read, because members of ``adm`` or ``systemd-journal``
        can read it without root. ``since`` (seconds since the epoch) skips
        older lines. Of repeated bad register reads only the first is returned.
        An unreadable journal yields one line that says so.
        """
