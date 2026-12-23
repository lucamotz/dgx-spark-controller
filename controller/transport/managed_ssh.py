# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""The ``NodeTransport`` that observes and controls real nodes over SSH.

A single-node profile runs as one named ``systemd --user`` unit owned by
:class:`SystemdUserRunner`; a shared vLLM profile runs through the pinned
scripts of its :class:`ClusterScriptRecipe`. Every remote script is a fixed
template whose values come from validated configuration, never from the browser.
"""

from __future__ import annotations

import contextlib
import json
import re
import shlex
from collections.abc import Mapping, Sequence
from typing import Any

from controller.domain import DeploymentMode
from controller.operations import DeploymentSpec, NodeAssignment
from controller.runners.systemd_user import SystemdUserRunner
from controller.telemetry import NodeTelemetry
from controller.transport import cluster_scripts
from controller.transport.base import (
    CanaryRequest,
    CanaryResult,
    CommandResult,
    CopyResult,
    LogChunk,
    NodeObservation,
    PreflightCheck,
    UnitState,
    clamp_log_lines,
    evaluate_canary_response,
    evaluate_copy_response,
)
from controller.transport.managed_config import (
    DEPLOYMENT_ID_RE,
    ClusterScriptRecipe,
    ManagedSSHNode,
    required_mapping,
    required_string,
)
from controller.transport.observation import (
    cluster_observe_script,
    combine_observations,
    parse_cluster_observation,
    parse_unit_observation,
    unit_observe_script,
)
from controller.transport.preflight_checks import cluster_preflight, unit_preflight
from controller.transport.script_output import (
    UnreadableOutput,
    decode_b64,
    parse_fields,
)
from controller.transport.ssh import SSH_FAILED, SSHExecutionError, SSHExecutor
from controller.transport.telemetry import sample_ssh_telemetry

__all__ = [
    "ClusterScriptRecipe",
    "ManagedSSHNode",
    "ManagedSSHTransport",
]

# The bounded max_tokens keeps a valid completion far below this.
CANARY_BODY_LIMIT_BYTES = 64 * 1024
# A vLLM endpoint exports about a hundred samples without histogram buckets.
METRICS_LINES = 1_000
REMOTE_LINE_CHARS = 2_000


class ManagedSSHTransport:
    def __init__(
        self,
        executor: SSHExecutor,
        runner: SystemdUserRunner,
        nodes: Mapping[str, ManagedSSHNode],
        cluster_recipes: Sequence[ClusterScriptRecipe] = (),
    ) -> None:
        self._executor = executor
        self._runner = runner
        self._nodes = dict(nodes)
        if not self._nodes or any(key != node.id for key, node in self._nodes.items()):
            raise ValueError(
                "managed node registry must be non-empty and keyed by node id"
            )
        self._cluster_recipes = tuple(cluster_recipes)
        self._cluster_by_deployment = {
            recipe.deployment_id: recipe for recipe in self._cluster_recipes
        }
        if len(self._cluster_by_deployment) != len(self._cluster_recipes):
            raise ValueError("cluster deployment ids must be unique")

    def _node(self, node_id: str) -> ManagedSSHNode:
        try:
            return self._nodes[node_id]
        except KeyError as exc:
            raise KeyError(f"unknown managed node: {node_id}") from exc

    @staticmethod
    def unit_name(deployment_id: str) -> str:
        if not DEPLOYMENT_ID_RE.fullmatch(deployment_id):
            raise ValueError(
                "deployment id must use lowercase letters, digits, and hyphens "
                "(max 53 characters)"
            )
        return f"dgx-model-{deployment_id}"

    def sample_telemetry(self, node_id: str) -> NodeTelemetry:
        self._node(node_id)
        return sample_ssh_telemetry(self._executor, node_id)

    def observe(self, node_id: str) -> NodeObservation:
        node = self._node(node_id)
        own_recipes = [
            recipe for recipe in self._cluster_recipes if node_id in recipe.node_ids
        ]
        try:
            result = self._executor.run_script(
                node_id,
                unit_observe_script(node, own_recipes),
                timeout_seconds=15,
                check=True,
            )
            unit = parse_unit_observation(node, result.stdout)
        except (SSHExecutionError, UnreadableOutput) as exc:
            return _unreachable(node_id, exc)
        clusters = [
            observation
            for recipe in own_recipes
            if (observation := self._observe_cluster(node_id, recipe)) is not None
        ]
        return combine_observations(unit, clusters)

    def _observe_cluster(
        self, node_id: str, recipe: ClusterScriptRecipe
    ) -> NodeObservation | None:
        is_head = node_id == recipe.control_node_id
        # A per-node recipe has a launcher unit on every node.
        reads_launcher = is_head or recipe.per_node
        try:
            result = self._executor.run_script(
                node_id,
                cluster_observe_script(
                    recipe, is_head=is_head, reads_launcher=reads_launcher
                ),
                timeout_seconds=15,
                check=True,
            )
            return parse_cluster_observation(
                node_id,
                recipe,
                result.stdout,
                is_head=is_head,
                reads_launcher=reads_launcher,
            )
        except (SSHExecutionError, UnreadableOutput) as exc:
            return _unreachable(node_id, exc, {"cluster_probe_failed": True})

    def preflight(
        self, node_id: str, spec: DeploymentSpec, assignment: NodeAssignment
    ) -> Sequence[PreflightCheck]:
        if _is_shared_vllm(spec):
            recipe = self._cluster_by_deployment.get(spec.deployment_id)
            if recipe is None:
                return (
                    PreflightCheck(
                        "cluster_recipe",
                        False,
                        "cluster recipe is not registered",
                        "Restart with the reviewed profile registry.",
                    ),
                )
            return cluster_preflight(
                self._executor,
                self.observe,
                self._endpoint_root,
                node_id,
                spec,
                assignment,
                recipe,
            )
        self._node(node_id)
        return unit_preflight(self._executor, self.observe, node_id, spec)

    def drain(self, node_id: str, deployment_id: str) -> CommandResult:
        self._node(node_id)
        return CommandResult(
            True, f"deployment {deployment_id} has no configured proxy drain"
        )

    def start(
        self, node_id: str, spec: DeploymentSpec, assignment: NodeAssignment
    ) -> CommandResult:
        if _is_shared_vllm(spec):
            return self._start_cluster(node_id, spec, assignment)
        runner = required_mapping(spec.profile, "runner")
        recipe_id = required_string(runner, "script_id")
        return self._runner.start_unit(
            node_id, self.unit_name(spec.deployment_id), recipe_id
        )

    def _start_cluster(
        self, node_id: str, spec: DeploymentSpec, assignment: NodeAssignment
    ) -> CommandResult:
        recipe = self._cluster_by_deployment.get(spec.deployment_id)
        if recipe is None:
            return CommandResult(
                False, "cluster recipe is not registered", "cluster_recipe_missing"
            )
        if assignment.role == "worker" and not recipe.per_node:
            return CommandResult(
                True, "worker is started first by the reviewed head launcher"
            )
        target = node_id if recipe.per_node else recipe.control_node_id
        rendered = self._run_command(
            target,
            cluster_scripts.environment_overlay_script(recipe, target),
            timeout_seconds=15,
            code="cluster_environment_failed",
            success="controller environment overlay rendered",
            failure="cluster environment render failed",
        )
        if not rendered.ok:
            return rendered
        marked = self._write_cluster_markers(target, recipe)
        if not marked.ok:
            return marked
        launched = self._run_command(
            target,
            cluster_scripts.launch_script(recipe, target, spec.stop_timeout_seconds),
            timeout_seconds=max(60, spec.startup_timeout_seconds + 60),
            code="cluster_start_failed",
            success=(
                f"pinned launcher dispatched for the {assignment.role} rank on {target}"
                if recipe.per_node
                else "durable cluster launcher dispatched and both ranks are "
                "controller-owned"
            ),
        )
        # Without an answer the rank may run, which only an observation can tell.
        if not launched.ok and not launched.answer_lost:
            self._stop_cluster(target, recipe, spec.stop_timeout_seconds)
        return launched

    def stop(
        self,
        node_id: str,
        deployment_id: str,
        *,
        timeout_seconds: float,
        force: bool = False,
    ) -> CommandResult:
        recipe = self._cluster_by_deployment.get(deployment_id)
        if recipe is None:
            return self._runner.stop_unit(
                node_id,
                self.unit_name(deployment_id),
                timeout_seconds=timeout_seconds,
                force=force,
            )
        if not recipe.per_node and node_id != recipe.control_node_id:
            return CommandResult(
                True, "worker was stopped by the reviewed head stop script"
            )
        return self._stop_cluster(node_id, recipe, timeout_seconds)

    def recover(self, spec: DeploymentSpec) -> CommandResult:
        """Stop only a recognized reviewed cluster recipe, marker or not."""
        recipe = self._cluster_by_deployment.get(spec.deployment_id)
        if recipe is None or not _is_shared_vllm(spec):
            return CommandResult(
                False,
                "recovery is not supported for this profile",
                "recovery_not_supported",
            )
        for node_id in recipe.node_ids:
            refusal = self._recovery_refusal(node_id, recipe)
            if refusal is not None:
                return refusal
        if not recipe.per_node:
            return self._stop_cluster(
                recipe.control_node_id, recipe, spec.stop_timeout_seconds
            )
        head_first = sorted(
            recipe.node_ids, key=lambda item: (item != recipe.control_node_id, item)
        )
        for node_id in head_first:
            result = self._stop_cluster(node_id, recipe, spec.stop_timeout_seconds)
            if not result.ok:
                return result
        return CommandResult(True, "pinned stop script completed on every rank")

    def _recovery_refusal(
        self, node_id: str, recipe: ClusterScriptRecipe
    ) -> CommandResult | None:
        """Why the stop script must not run, judging by one node; None if it may."""
        observation = self._observe_cluster(node_id, recipe)
        if observation is None:
            return None
        # Recovery is destructive, so a failed identity probe must never be
        # treated like a successful observation of an absent container.
        if not observation.reachable:
            return CommandResult(
                False,
                f"runtime identity could not be proven on {node_id}",
                "node_unreachable",
            )
        exact_stopped_container = (
            observation.unit_state is UnitState.STOPPED
            and not observation.is_process_running
            and not observation.endpoint_healthy
            and observation.facts.get("static_identity_matches")
        )
        if observation.facts.get("identity_matches") or exact_stopped_container:
            return None
        return CommandResult(
            False,
            f"recognized container identity does not match on {node_id}",
            "recovery_identity_mismatch",
        )

    def completion_canary(
        self, node_id: str, spec: DeploymentSpec, request: CanaryRequest
    ) -> CanaryResult:
        reply = self._post_completion(node_id, spec, request)
        if isinstance(reply, str):
            return CanaryResult(False, "completion_canary_failed", reply)
        return evaluate_canary_response(*reply)

    def copy_probe(
        self,
        node_id: str,
        spec: DeploymentSpec,
        request: CanaryRequest,
        lines: Sequence[str],
    ) -> CopyResult:
        reply = self._post_completion(node_id, spec, request)
        if isinstance(reply, str):
            return CopyResult("inconclusive", 0, len(lines))
        return evaluate_copy_response(*reply, lines)

    def _post_completion(
        self, node_id: str, spec: DeploymentSpec, request: CanaryRequest
    ) -> tuple[int | None, str, int | None] | str:
        """Return status, body and latency in ms, or why the request was not sent."""
        payload = json.dumps(
            request.payload(spec.expected_alias), separators=(",", ":")
        )
        try:
            result = self._executor.run_script(
                node_id,
                _completion_script(
                    self._endpoint_root(node_id, spec.deployment_id), request, payload
                ),
                timeout_seconds=request.timeout_seconds + 30,
            )
        except (SSHExecutionError, ValueError) as exc:
            return str(exc)
        if not result.ok:
            # Never echo the script's output: it may hold response text.
            return f"completion canary script exited with status {result.returncode}"
        fields = parse_fields(result.stdout)
        status_text, _, seconds_text = fields.get("RESULT", "").partition(" ")
        status = (
            int(status_text) if re.fullmatch(r"[1-5][0-9]{2}", status_text) else None
        )
        try:
            latency_ms: int | None = max(0, round(float(seconds_text) * 1000))
        except (ValueError, OverflowError):
            latency_ms = None
        return status, decode_b64(fields.get("BODY_B64", "")), latency_ms

    def logs(
        self,
        node_id: str,
        deployment_id: str,
        cursor: str | None = None,
        limit: int = 100,
    ) -> LogChunk:
        # A tail is always read from its end, so there is no cursor to follow.
        del cursor
        recipe = self._cluster_by_deployment.get(deployment_id)
        if recipe is None:
            return self._runner.unit_logs(
                node_id, self.unit_name(deployment_id), limit=limit
            )
        return self._read_log(
            node_id,
            cluster_scripts.container_logs_script(recipe, clamp_log_lines(limit)),
            timeout_seconds=15,
            name="log",
        )

    def metrics(self, node_id: str, spec: DeploymentSpec) -> tuple[str, ...] | None:
        try:
            result = self._executor.run_script(
                node_id,
                _metrics_script(self._endpoint_root(node_id, spec.deployment_id)),
                timeout_seconds=30,
            )
        except SSHExecutionError:
            return None
        return tuple(result.stdout.splitlines()) if result.ok else None

    def kernel_faults(
        self, node_id: str, limit: int, since: int | None = None
    ) -> LogChunk:
        self._node(node_id)
        return self._read_log(
            node_id,
            _kernel_faults_script(
                clamp_log_lines(limit), None if since is None else int(since)
            ),
            timeout_seconds=30,
            name="kernel log",
        )

    def _read_log(
        self, node_id: str, script: str, *, timeout_seconds: float, name: str
    ) -> LogChunk:
        """Return a script's output; an SSH failure becomes the one line of it."""
        try:
            result = self._executor.run_script(
                node_id, script, timeout_seconds=timeout_seconds
            )
        except SSHExecutionError as exc:
            return LogChunk((f"{name} retrieval failed: {exc}",), None)
        return LogChunk(tuple(result.stdout.splitlines()), None)

    def _endpoint_root(self, node_id: str, deployment_id: str) -> str:
        """Return the URL root that readiness observation uses on a node.

        A shared vLLM rank is reached over loopback, an independent unit at the
        node's management address.
        """
        recipe = self._cluster_by_deployment.get(deployment_id)
        if recipe is not None:
            return f"http://127.0.0.1:{recipe.endpoint_port}"
        return self._node(node_id).endpoint_root

    def _run_command(
        self,
        node_id: str,
        script: str,
        *,
        timeout_seconds: float,
        code: str,
        success: str,
        failure: str = "",
    ) -> CommandResult:
        """Run one fixed script; ``failure`` describes one that failed silently."""
        try:
            result = self._executor.run_script(
                node_id, script, timeout_seconds=timeout_seconds
            )
        except SSHExecutionError as exc:
            return CommandResult(False, str(exc), code, answer_lost=True)
        if not result.ok:
            return CommandResult(
                False,
                result.detail or failure,
                code,
                answer_lost=result.returncode == SSH_FAILED,
            )
        return CommandResult(True, success)

    def _write_cluster_markers(
        self, target: str, recipe: ClusterScriptRecipe
    ) -> CommandResult:
        script = cluster_scripts.write_marker_script(recipe)
        for node_id in recipe.nodes_started_from(target):
            written = self._run_command(
                node_id,
                script,
                timeout_seconds=15,
                code="cluster_ownership_marker_failed",
                success="ownership marker written",
                failure="ownership marker failed",
            )
            if not written.ok:
                return written
        return CommandResult(True, "ownership markers written")

    def _remove_cluster_markers(self, target: str, recipe: ClusterScriptRecipe) -> None:
        script = cluster_scripts.remove_marker_script(recipe)
        for node_id in recipe.nodes_started_from(target):
            with contextlib.suppress(SSHExecutionError):
                self._executor.run_script(node_id, script, timeout_seconds=15)

    def _stop_cluster(
        self, target: str, recipe: ClusterScriptRecipe, timeout_seconds: float
    ) -> CommandResult:
        """Run the pinned stop script on ``target``: the control node, or one rank."""
        try:
            self._executor.run_script(
                target,
                cluster_scripts.launcher_reset_script(recipe),
                timeout_seconds=max(30, timeout_seconds),
            )
        except SSHExecutionError as exc:
            return CommandResult(
                False, str(exc), "cluster_stop_failed", answer_lost=True
            )
        stopped = self._run_command(
            target,
            cluster_scripts.stop_script(recipe),
            timeout_seconds=max(30, timeout_seconds + 30),
            code="cluster_stop_failed",
            success=(
                f"pinned stop script completed on {target}"
                if recipe.per_node
                else "cluster stop script completed"
            ),
        )
        if stopped.ok:
            self._remove_cluster_markers(target, recipe)
        return stopped


def _is_shared_vllm(spec: DeploymentSpec) -> bool:
    return spec.profile.get("deployment_mode") == DeploymentMode.SHARED_VLLM.value


def _unreachable(
    node_id: str, error: Exception, facts: Mapping[str, Any] | None = None
) -> NodeObservation:
    return NodeObservation(
        node_id=node_id,
        reachable=False,
        free_memory_bytes=0,
        message=str(error),
        facts=facts or {},
    )


def _completion_script(root: str, request: CanaryRequest, payload: str) -> str:
    return f"""set -u
body_file=$(mktemp)
cleanup() {{
  test ! -e "$body_file" || unlink "$body_file"
}}
trap cleanup EXIT HUP INT TERM
result=$(printf '%s' {shlex.quote(payload)} | curl -sS -o "$body_file" \\
  -w '%{{http_code}} %{{time_total}}' --max-time {request.timeout_seconds} \\
  -H 'Content-Type: application/json' --data-binary @- \\
  {shlex.quote(root + request.completion_path)} 2>/dev/null || true)
printf '%s\\n' "RESULT=$result" \\
  "BODY_B64=$(head -c {CANARY_BODY_LIMIT_BYTES} "$body_file" | base64 -w0)"
"""


def _metrics_script(root: str) -> str:
    return f"""set -u
body=$(curl -fsS --max-time 10 {shlex.quote(root + "/metrics")} 2>/dev/null) \\
  || exit 3
printf '%s\\n' "$body" | grep -E '^(vllm:|process_start_time_seconds )' \\
  | grep -vE '_(bucket|created)\\{{' | head -n {METRICS_LINES} \\
  | cut -c1-{REMOTE_LINE_CHARS} || true
"""


def _kernel_faults_script(limit: int, since: int | None) -> str:
    window = "" if since is None else f" --since=@{since}"
    # A GPU whose registers stop answering logs a bad read every second.
    return f"""set -u
if [ -z "$(journalctl -k -b -n 1 -q --no-pager 2>/dev/null)" ]; then
  echo 'no kernel log of this boot is readable for the node user'
  exit 0
fi
journalctl -k -b{window} -q --no-pager --no-hostname -o short-iso 2>/dev/null \\
  | grep -E 'NVRM: (Xid|.*fallen off the bus|.*bad register read)' \\
  | awk '!/bad register read/ || !seen++' | tail -n {limit} \\
  | cut -c1-{REMOTE_LINE_CHARS} || true
"""
