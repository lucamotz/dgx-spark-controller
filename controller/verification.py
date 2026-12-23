# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Proofs around a lifecycle change: preflight, readiness, canary and release.

Nothing here starts, stops or adopts a process.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from controller.leases import OperationLeases
from controller.operations import (
    DeploymentSpec,
    NodeAssignment,
    OperationError,
    OperationPhase,
)
from controller.persistence import OperationJournal
from controller.transport.base import (
    CanaryRequest,
    NodeObservation,
    NodeTransport,
    canary_request_for,
)


class PreflightFailed(OperationError):
    """A read-only node or profile check refused the change."""

    def __init__(self, failures: Sequence[Mapping[str, str]]) -> None:
        summary = ", ".join(f"{item['node_id']}:{item['name']}" for item in failures)
        message = f"Preflight failed ({summary})."
        recipe_detail = next(
            (
                item["message"].rstrip(".")
                for item in failures
                if item["name"] == "recipe_commit" and item["message"]
            ),
            "",
        )
        if recipe_detail:
            message = f"{message} {recipe_detail}."
        super().__init__("preflight_failed", message, failures[0]["remediation"])


class VerificationFailed(OperationError):
    """An observation did not prove a safety invariant in time."""


class CompletionCanaryFailed(VerificationFailed):
    """A ready endpoint could not complete one bounded request."""

    def __init__(self, message: str, evidence: Mapping[str, Any]) -> None:
        super().__init__(
            "completion_canary_failed",
            message,
            "The endpoint passed health and alias checks but could not generate. "
            "Inspect the bounded runtime logs. Rollback has been attempted.",
        )
        self.evidence = dict(evidence)


def _runs_rank(observation: NodeObservation, spec: DeploymentSpec) -> bool:
    return (
        observation.managed
        and observation.deployment_id == spec.deployment_id
        and observation.is_process_running
    )


def _launch_failed(observation: NodeObservation, spec: DeploymentSpec) -> bool:
    return bool(observation.evidence_of(spec.deployment_id).get("launcher_failed"))


def _require_no_failed_launch(
    observation: NodeObservation, spec: DeploymentSpec
) -> None:
    if _launch_failed(observation, spec):
        raise VerificationFailed(
            "cluster_launcher_failed",
            f"The reviewed cluster launcher failed on node {observation.node_id}.",
            "Inspect the bounded rank logs. Targeted rollback has been attempted.",
        )


def require_canary_request(spec: DeploymentSpec) -> CanaryRequest | None:
    """The enabled canary of ``spec``; malformed settings fail its preflight."""
    try:
        return canary_request_for(spec)
    except ValueError as error:
        raise PreflightFailed(
            [
                {
                    "node_id": spec.node_ids[0],
                    "name": "completion_canary",
                    "message": str(error),
                    "remediation": "Correct the profile's completion canary "
                    "settings before loading it.",
                }
            ]
        ) from error


class PlacementVerifier:
    """Prove facts about a placement from fresh observations."""

    def __init__(
        self,
        journal: OperationJournal,
        transport: NodeTransport,
        leases: OperationLeases,
        *,
        poll_interval_seconds: float,
        sleeper: Callable[[float], None],
        monotonic: Callable[[], float],
    ) -> None:
        self._journal = journal
        self._transport = transport
        self._leases = leases
        self._poll_interval_seconds = max(0.0, poll_interval_seconds)
        self._sleep = sleeper
        self._monotonic = monotonic

    def require_preflight(self, specs: Iterable[DeploymentSpec]) -> None:
        """Run every read-only preflight check; report all failures at once."""
        failures = [
            {
                "node_id": assignment.node_id,
                "name": check.name,
                "message": check.message,
                "remediation": check.remediation,
            }
            for spec in specs
            for assignment in spec.assignments
            for check in self._transport.preflight(assignment.node_id, spec, assignment)
            if not check.passed
        ]
        if failures:
            raise PreflightFailed(failures)

    def prove_ready(
        self,
        operation_id: str,
        placements: Iterable[tuple[DeploymentSpec, CanaryRequest | None]],
    ) -> dict[str, dict[str, Any]]:
        """Wait until every rank is ready, then run each enabled canary.

        Returns the evidence of the canaries that ran, by deployment ID.
        """
        self._journal.advance(
            operation_id,
            phase=OperationPhase.LOADING,
            code="waiting_for_runtime",
            message="Waiting for runtime startup.",
        )
        self._journal.advance(
            operation_id,
            phase=OperationPhase.VERIFYING_READY,
            code="verifying_readiness",
            message="Verifying identity, health, and expected model alias.",
        )
        evidence: dict[str, dict[str, Any]] = {}
        for spec, canary in placements:
            self.wait_ready(operation_id, spec)
            if canary is not None:
                evidence[spec.deployment_id] = self._run_completion_canary(
                    operation_id, spec, canary
                )
        return evidence

    def wait_ready(self, operation_id: str, spec: DeploymentSpec) -> None:
        """Wait until every rank of ``spec`` is ready."""
        for assignment in spec.assignments:
            self._wait_rank_ready(operation_id, spec, assignment)

    def wait_released(
        self,
        operation_id: str,
        spec: DeploymentSpec,
        node_ids: Iterable[str] | None = None,
    ) -> None:
        """Wait until ``spec`` is gone from its nodes, or only from ``node_ids``."""
        for node_id in spec.node_ids if node_ids is None else node_ids:
            self._wait_until(
                operation_id,
                node_id,
                lambda observation: observation.stopped_for(
                    spec.deployment_id, spec.stopped_free_memory_bytes
                ),
                timeout_seconds=spec.stop_timeout_seconds,
                poll_seconds=self._poll_interval_seconds,
                timeout_error=VerificationFailed(
                    "memory_release_unverified",
                    f"Node {node_id} did not prove process/endpoint/alias removal "
                    "and memory recovery.",
                    "Do not start another model. Inspect the named unit and memory "
                    "state, then reconcile.",
                ),
            )

    def wait_idle(
        self, operation_id: str, spec: DeploymentSpec, node_ids: Iterable[str]
    ) -> None:
        """Wait until no model runs on ``node_ids``, where ``spec`` is to restart.

        The start scripts look only for their own container, not for another model.
        """
        for node_id in node_ids:
            self._wait_for_restart(
                operation_id,
                spec,
                node_id,
                lambda observation: observation.stopped_for(spec.deployment_id, 0),
            )

    def wait_idle_or_running(
        self, operation_id: str, spec: DeploymentSpec, node_id: str
    ) -> bool:
        """Wait until every node of ``spec`` is idle or runs its own rank.

        Only then can the start on ``node_id`` be repeated: a head script can start
        every rank. Returns whether its rank runs, so that no start is needed.
        """

        def is_idle_or_running(observation: NodeObservation) -> bool:
            _require_no_failed_launch(observation, spec)
            return _runs_rank(observation, spec) or observation.stopped_for(
                spec.deployment_id, 0
            )

        # The node to start on comes last, so that its answer is the newest.
        for each in sorted(spec.node_ids, key=lambda item: item == node_id):
            observation = self._wait_for_restart(
                operation_id, spec, each, is_idle_or_running
            )
        return _runs_rank(observation, spec)

    def rank_appears(
        self, operation_id: str, spec: DeploymentSpec, node_id: str
    ) -> bool:
        """Whether a start whose answer was lost takes effect on ``node_id``.

        The command can still be on its way, so an idle node proves nothing before
        the stop timeout is over. A launch that failed raises.
        """
        try:
            observation = self._wait_until(
                operation_id,
                node_id,
                lambda observation: (
                    _runs_rank(observation, spec) or _launch_failed(observation, spec)
                ),
                timeout_seconds=spec.stop_timeout_seconds,
                poll_seconds=self._poll_interval_seconds,
                timeout_error=VerificationFailed(
                    "start_not_observed", f"No rank appeared on {node_id}."
                ),
            )
        except VerificationFailed:
            return False
        _require_no_failed_launch(observation, spec)
        return True

    def _wait_for_restart(
        self,
        operation_id: str,
        spec: DeploymentSpec,
        node_id: str,
        allows_start: Callable[[NodeObservation], bool],
    ) -> NodeObservation:
        return self._wait_until(
            operation_id,
            node_id,
            allows_start,
            timeout_seconds=spec.stop_timeout_seconds,
            poll_seconds=self._poll_interval_seconds,
            timeout_error=VerificationFailed(
                "memory_release_unverified",
                f"{spec.deployment_id} was not started again, because {node_id} "
                "may still run it or another model.",
                "Inspect the node before another mutation.",
            ),
        )

    def _wait_rank_ready(
        self, operation_id: str, spec: DeploymentSpec, assignment: NodeAssignment
    ) -> None:
        node_id = assignment.node_id

        def ready(observation: NodeObservation) -> bool:
            if observation.ready_for_assignment(assignment, spec):
                return True
            _require_no_failed_launch(observation, spec)
            if observation.evidence_of(spec.deployment_id).get("exited"):
                raise VerificationFailed(
                    "cluster_container_exited",
                    f"The reviewed cluster container exited on node {node_id} after "
                    "its launcher completed.",
                    "Inspect the bounded rank logs. Targeted rollback has been "
                    "attempted.",
                )
            return False

        self._wait_until(
            operation_id,
            node_id,
            ready,
            timeout_seconds=spec.startup_timeout_seconds,
            poll_seconds=max(self._poll_interval_seconds, spec.readiness_poll_seconds),
            timeout_error=VerificationFailed(
                "readiness_timeout",
                f"Node {node_id} did not prove readiness for alias "
                f"{spec.expected_alias!r}.",
                "Check the named unit, endpoint health and served model alias. "
                "Rollback has been attempted.",
            ),
        )

    def _wait_until(
        self,
        operation_id: str,
        node_id: str,
        is_proven: Callable[[NodeObservation], bool],
        *,
        timeout_seconds: float,
        poll_seconds: float,
        timeout_error: VerificationFailed,
    ) -> NodeObservation:
        """Observe a node until ``is_proven`` returns true, raises or time is up.

        Returns the observation that proves it.
        """
        deadline = self._monotonic() + timeout_seconds
        while True:
            observation = self._transport.observe(node_id)
            if is_proven(observation):
                return observation
            if self._monotonic() >= deadline:
                raise timeout_error
            self._leases.renew(operation_id)
            self._sleep(poll_seconds)

    def _run_completion_canary(
        self, operation_id: str, spec: DeploymentSpec, request: CanaryRequest
    ) -> dict[str, Any]:
        """Require one bounded completion from the serving rank.

        The events and the result carry text-free evidence only, never the prompt
        or the reply. The prompt is part of the stored deployment spec.
        """
        serving = spec.serving_assignment
        self._journal.advance(
            operation_id,
            phase=OperationPhase.VERIFYING_READY,
            code="completion_canary_started",
            message=f"Sending one bounded completion request on {serving.node_id}.",
        )
        result = self._transport.completion_canary(serving.node_id, spec, request)
        evidence = {"node_id": serving.node_id, **result.evidence()}
        tokens = result.completion_tokens
        latency = result.latency_ms
        summary = (
            f"HTTP {result.http_status or 'none'}, "
            f"{'no' if tokens is None else tokens} completion tokens, "
            f"finish reason {result.finish_reason or 'none'}, "
            f"{'unmeasured' if latency is None else f'{latency} ms'}"
        )
        if result.passed:
            code = "completion_canary_passed"
            message = f"Completion canary passed on {serving.node_id} ({summary})."
        else:
            code = "completion_canary_failed"
            detail = (result.message or "no detail").strip().rstrip(".")[:300]
            message = (
                f"Completion canary failed on {serving.node_id} ({summary}): {detail}."
            )
        self._journal.advance(
            operation_id,
            phase=OperationPhase.VERIFYING_READY,
            code=code,
            message=message,
            details=evidence,
        )
        if not result.passed:
            raise CompletionCanaryFailed(message, evidence)
        return evidence
