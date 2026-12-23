# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""The ``crash-report`` and ``quality-report`` operations of the watchdog.

The watchdog (:mod:`controller.watchdog`) submits a crash report when a
deployment the controller last left serving fails its readiness probes, or
when one of its own recovery attempts ends without serving, and a quality
report on evidence of degraded output (:mod:`controller.quality_watch`). Under
the deployment's leases a report:

1. Observes every rank again and reads its kernel log for GPU faults. A crash
   report ends here when every rank is ready again.
2. Writes a support bundle with each rank's state, logs and kernel GPU faults
   and the serving rank's metrics, before anything is stopped.
3. Records the deployment ``failed``, still desired ``ready``, and decides
   whether the watchdog may start a recovery attempt, and from when. Without
   positive evidence of a crash (or an opt-in to recover degraded output), or
   with anything on a node the controller cannot identify, it ends
   ``needs-attention``.

A report never starts or stops a process.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from controller.domain import AutoRecovery, ModelProfile, NodeConfig
from controller.operations import (
    DeploymentRecord,
    DeploymentSpec,
    NodeAssignment,
    OperationAction,
    OperationError,
    OperationPhase,
    OperationRecord,
    OperationState,
    utc_now,
)
from controller.orchestrator import OperationOrchestrator
from controller.paths import write_private_json
from controller.persistence import OperationJournal
from controller.projection import ProjectionError, validate_placement
from controller.quality_watch import describe_degradation, still_degraded
from controller.resources import (
    operation_deployment_id,
    readable_lines,
    redact_secrets,
    safe_text,
    unread_node_message,
)
from controller.transport.base import NodeObservation, NodeTransport, UnitState

WATCHDOG = "watchdog"
LOG_LINES = 200
KERNEL_FAULT_LINES = 50
# A deployment whose probes keep failing while every report finds it ready is
# left to the operator after this many such reports within an hour.
FLAPPING_REPORTS = 3
_LOG_LINE_CHARS = 2_000
# Kernel lines after which the GPU needs a reset before it can serve again:
# Xid 79 (fallen off the bus), 119 and 120 (GSP firmware), 154 (the driver's
# recovery action changed to anything but None, such as GPU Reset Required),
# and the bad register reads that came before them on a GB10. Application
# Xids such as 13, 31 or 43 do not count: the GPU works again once the
# process that caused them exits.
_GPU_FAULT_RE = re.compile(
    r"NVRM: (?:Xid \([^)]*\): (79|119|120|154(?!.* to 0x0 ))\b"
    r"|.*(bad register read|fallen off the bus))"
)


def watchdog_key(operation_id: str, step: str) -> str:
    """The idempotency key of a watchdog ``step`` that follows ``operation_id``."""
    return f"watchdog:{operation_id}:{step}"


def rank_problem(
    observation: NodeObservation, assignment: NodeAssignment, spec: DeploymentSpec
) -> str:
    """Why one rank fails readiness; empty when it is ready."""
    if observation.ready_for_assignment(assignment, spec):
        return ""
    if not observation.reachable:
        return "node unreachable"
    if not observation.managed or observation.deployment_id != spec.deployment_id:
        evidence = observation.evidence_of(spec.deployment_id)
        status, code = evidence.get("status"), evidence.get("exit_code")
        if status and status != "running":
            return f"container {status}" + (
                "" if code is None else f" with exit code {code}"
            )
        if observation.shows_workload:
            return "runtime identity or ownership does not match"
        return "process or container gone"
    if observation.unit_state is not UnitState.RUNNING:
        return f"unit {observation.unit_state.value}"
    if not observation.endpoint_healthy:
        return "health check did not return 200"
    return "expected model alias missing"


def rank_problems(
    spec: DeploymentSpec, observations: Mapping[str, NodeObservation]
) -> dict[str, str]:
    """Each rank that fails readiness, by node, with the reason."""
    return {
        assignment.node_id: problem
        for assignment in spec.assignments
        if (problem := rank_problem(observations[assignment.node_id], assignment, spec))
    }


def gpu_fault(lines: Sequence[str]) -> str:
    """Name the GPU fault in kernel log lines, such as ``GPU fault (Xid 154)``."""
    kinds = dict.fromkeys(
        f"Xid {match[1]}" if match[1] else match[2]
        for line in lines
        if (match := _GPU_FAULT_RE.search(line))
    )
    return f"GPU fault ({', '.join(kinds)})" if kinds else ""


def gpu_faults(
    transport: NodeTransport, node_ids: Iterable[str], after: OperationRecord
) -> dict[str, str]:
    """Each node's GPU fault in its kernel log since ``after`` was created.

    ``after`` is the operation a deployment's current state follows. The
    watchdog and every report read from its start, so a fault stays visible
    until a report records it, also after a restart. Only the current boot is
    read: a reboot resets the GPU.
    """
    since = int(datetime.fromisoformat(after.created_at).timestamp())
    return {
        node_id: fault
        for node_id in node_ids
        if (
            fault := gpu_fault(
                transport.kernel_faults(node_id, KERNEL_FAULT_LINES, since=since).lines
            )
        )
    }


def gpu_fault_message(faults: Mapping[str, str]) -> str:
    """Name each node's GPU fault and what the watchdog does about it."""
    return (
        ", ".join(f"{node_id}: {fault}" for node_id, fault in faults.items())
        + ". No reload can succeed until the GPU is reset, so the watchdog stops "
        "nothing and starts no recovery."
    )


def foreign_ranks(
    deployment_id: str, observations: Mapping[str, NodeObservation]
) -> list[str]:
    """Nodes running a workload the controller cannot prove is this deployment's."""
    return [
        node_id
        for node_id, observation in observations.items()
        if observation.shows_workload
        and not (observation.managed and observation.deployment_id == deployment_id)
    ]


def only_own_workload(
    deployment_id: str, observations: Mapping[str, NodeObservation]
) -> bool:
    """Whether every node answers and runs nothing but this deployment.

    Only then may the watchdog stop a degraded deployment through baseline
    recovery.
    """
    return all(
        observation.reachable for observation in observations.values()
    ) and not foreign_ranks(deployment_id, observations)


def crash_proven(
    deployment_id: str, observations: Mapping[str, NodeObservation]
) -> bool:
    """Whether a rank is gone and the others run only this deployment.

    Only then may the watchdog stop what is left through baseline recovery.
    """
    return only_own_workload(deployment_id, observations) and not all(
        observation.shows_workload for observation in observations.values()
    )


@dataclass(frozen=True)
class _Case:
    """What a report found when it observed its deployment."""

    operation: OperationRecord
    record: DeploymentRecord
    spec: DeploymentSpec
    observations: Mapping[str, NodeObservation]
    faults: Mapping[str, str]

    @property
    def is_quality(self) -> bool:
        return self.operation.action is OperationAction.QUALITY_REPORT

    @property
    def symptom(self) -> str:
        if self.is_quality:
            return describe_degradation(self.operation.request)
        return "stopped serving"

    @property
    def problems(self) -> dict[str, str]:
        return {**rank_problems(self.spec, self.observations), **self.faults}

    @property
    def every_rank_runs(self) -> bool:
        return all(
            observation.shows_workload for observation in self.observations.values()
        )


class CrashReporter:
    """Execute queued crash and quality reports on the lifecycle worker."""

    def __init__(
        self,
        journal: OperationJournal,
        orchestrator: OperationOrchestrator,
        transport: NodeTransport,
        nodes: Mapping[str, NodeConfig],
        profiles: Mapping[str, ModelProfile],
        bundle_dir: Path | None,
    ) -> None:
        self.journal = journal
        self.orchestrator = orchestrator
        self.transport = transport
        self._nodes = nodes
        self._profiles = profiles
        self._bundle_dir = bundle_dir
        # Names the catalog this reporter decides with; a schedule from
        # another one is decided again.
        self.catalog = uuid.uuid4().hex

    def run(self, operation_id: str) -> OperationRecord:
        operation, claimed = self.journal.claim_operation(operation_id)
        if not claimed:
            return operation
        try:
            with self.orchestrator.maintenance_leases(
                operation_id, operation.node_ids, "Acquiring the deployment's leases."
            ):
                return self._report(operation)
        except OperationError as error:
            return self.journal.finish_with_error(operation_id, error)

    def _report(self, operation: OperationRecord) -> OperationRecord:
        # Deployment records are never deleted, and the watchdog reports only
        # known ones.
        record = self.journal.get_deployment(str(operation.request["deployment_id"]))
        assert record is not None
        if record.owning_operation_id != operation.request["after_operation_id"]:
            quality = operation.action is OperationAction.QUALITY_REPORT
            return self.journal.finish(
                operation.id,
                state=OperationState.CANCELLED,
                code="quality_report_superseded"
                if quality
                else "crash_report_superseded",
                message="Another operation changed the deployment before the "
                "report ran. Nothing was changed.",
                result=_unchanged_result(operation, record),
            )
        case = self._observe(operation, record)
        if case.is_quality:
            watch = self._profiles[record.profile_id].quality_watch
            if not case.faults and not still_degraded(watch, operation.request):
                return self._finish_ready(
                    case,
                    "degradation_not_confirmed",
                    "The profile's quality watch no longer counts the evidence on "
                    f"{record.id} as degraded.",
                )
        elif not case.problems:
            if self._is_flapping(record.id):
                return self._finish_flapping(case)
            return self._finish_ready(
                case,
                "crash_not_confirmed",
                f"Every rank of {record.id} is ready again.",
            )
        ranks, bundle = self._collect_diagnostics(case)
        return self._record_failure(case, ranks, bundle)

    def _observe(self, operation: OperationRecord, record: DeploymentRecord) -> _Case:
        """Observe every rank; refuse if one without a GPU fault is unreachable."""
        self.journal.advance(
            operation.id,
            phase=OperationPhase.REFRESHING,
            code="refreshing_nodes",
            message=f"Observing every rank of {record.id}.",
        )
        spec = DeploymentSpec.from_dict(record.spec)
        observations = {
            node_id: self.transport.observe(node_id) for node_id in spec.node_ids
        }
        after = self.journal.get_operation(str(operation.request["after_operation_id"]))
        assert after is not None
        # The watchdog's evidence holds even when a kernel log is unreadable now.
        faults = {
            **gpu_faults(self.transport, spec.node_ids, after),
            **operation.request.get("gpu_faults", {}),
        }
        # A rank whose GPU needs a reset may hang its observation, and the
        # report stops nothing on it anyway.
        unread = [
            unread_node_message(node_id, observation.message)
            for node_id, observation in observations.items()
            if not observation.reachable and node_id not in faults
        ]
        if unread:
            raise OperationError(
                "node_unreachable",
                " ".join(unread),
                "The watchdog reports again once every node answers.",
            )
        return _Case(operation, record, spec, observations, faults)

    def _finish_ready(self, case: _Case, code: str, message: str) -> OperationRecord:
        self._save(case, "ready")
        return self.journal.finish(
            case.operation.id,
            state=OperationState.SUCCEEDED,
            code=code,
            message=f"{message} Nothing was stopped.",
            result=_unchanged_result(case.operation, case.record),
        )

    def _finish_flapping(self, case: _Case) -> OperationRecord:
        self._save(case, "ready")
        return self.journal.finish_with_error(
            case.operation.id,
            OperationError(
                "deployment_flapping",
                f"{case.record.id} failed its readiness probes {FLAPPING_REPORTS} "
                "times within an hour but was ready whenever a report checked, so "
                "the watchdog stopped watching it.",
                "Check the endpoint's health under load, then load the profile "
                "again to resume watching.",
            ),
            needs_attention=True,
            result=_unchanged_result(case.operation, case.record),
        )

    def _is_flapping(self, deployment_id: str) -> bool:
        """Whether earlier reports found the deployment ready often enough."""
        cutoff = utc_now(-3600)
        earlier = [
            other
            for other in self.journal.list_operations()
            if other.action is OperationAction.CRASH_REPORT
            and other.state is OperationState.SUCCEEDED
            and other.created_at >= cutoff
            and other.request.get("deployment_id") == deployment_id
            and other.result
            and other.result.get("crashed") is False
        ]
        return len(earlier) >= FLAPPING_REPORTS - 1

    def _collect_diagnostics(
        self, case: _Case
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Journal and bundle every rank's evidence before anything is stopped."""
        self.journal.advance(
            case.operation.id,
            phase=OperationPhase.RECONCILING,
            code="collecting_diagnostics",
            message="Collecting each rank's container state, last log lines and kernel "
            "faults, and the serving rank's metrics, before anything is stopped.",
        )
        problems = case.problems
        ranks = [
            self._diagnose(case, assignment, problems.get(assignment.node_id, ""))
            for assignment in case.spec.assignments
        ]
        for rank in ranks:
            self.orchestrator.note(
                case.operation.id,
                "rank_diagnostics",
                _rank_note(rank),
                {
                    key: rank[key]
                    for key in ("node_id", "container_status", "exit_code")
                },
            )
        serving = next(item for item in case.spec.assignments if not item.is_worker)
        metrics = self.transport.metrics(serving.node_id, case.spec)
        return ranks, self._write_bundle(case, ranks, metrics)

    def _diagnose(
        self, case: _Case, assignment: NodeAssignment, problem: str
    ) -> dict[str, Any]:
        node_id = assignment.node_id
        observation = case.observations[node_id]
        evidence = observation.evidence_of(case.record.id)
        lines = self.transport.logs(node_id, case.record.id, limit=LOG_LINES).lines
        faults = self.transport.kernel_faults(node_id, KERNEL_FAULT_LINES).lines
        return {
            "node_id": node_id,
            "role": assignment.role,
            "problem": problem,
            "unit_state": observation.unit_state.value,
            "managed": observation.managed,
            "deployment_id": observation.deployment_id,
            "endpoint_healthy": observation.endpoint_healthy,
            "served_aliases": list(observation.served_aliases),
            "free_memory_bytes": observation.free_memory_bytes,
            "swap_used_bytes": observation.facts.get("swap_used_bytes"),
            "container_status": evidence.get("status"),
            "exit_code": evidence.get("exit_code"),
            "message": redact_secrets(observation.message),
            "log_tail": _bundle_lines(lines[-LOG_LINES:]),
            "kernel_faults": _bundle_lines(faults[-KERNEL_FAULT_LINES:]),
        }

    def _write_bundle(
        self,
        case: _Case,
        ranks: list[dict[str, Any]],
        metrics: tuple[str, ...] | None,
    ) -> str | None:
        """Write the support bundle; return its path below the log directory."""
        if self._bundle_dir is None:
            return None
        path = self._bundle_dir / f"{case.operation.id}.json"
        bundle = {
            "schema_version": 1,
            "operation_id": case.operation.id,
            "action": case.operation.action.value,
            "created_at": utc_now(),
            "deployment_id": case.record.id,
            "profile_id": case.record.profile_id,
            "profile_revision": case.spec.profile.get("revision"),
            "trigger": dict(case.operation.request),
            "ranks": ranks,
            "metrics": None if metrics is None else _bundle_lines(metrics),
        }
        write_private_json(path, bundle)
        return f"{self._bundle_dir.name}/{path.name}"

    def _record_failure(
        self, case: _Case, ranks: list[dict[str, Any]], bundle: str | None
    ) -> OperationRecord:
        """Record the deployment ``failed`` and schedule or refuse its recovery."""
        profile = self._profiles[case.record.profile_id]
        attempt = 1 + self._recent_attempts(case.record.id, profile.auto_recover)
        refusal = (
            _refusal_for_evidence(case, profile)
            or self._refusal_for_profile(case, profile)
            or _refusal_for_budget(case, profile.auto_recover, attempt)
        )
        self.journal.advance(
            case.operation.id,
            phase=OperationPhase.COMMITTING,
            code="recording_degradation" if case.is_quality else "recording_crash",
            message=f"Recording {case.record.id} failed and still desired ready.",
        )
        self._save(case, "failed")
        result: dict[str, Any] = {
            "deployment_id": case.record.id,
            "ranks": [
                {key: rank[key] for key in ("node_id", "role", "problem", "exit_code")}
                for rank in ranks
            ],
            "support_bundle": bundle,
        }
        if not case.is_quality:
            result["crashed"] = True
        if refusal:
            return self.journal.finish_with_error(
                case.operation.id, refusal, needs_attention=True, result=result
            )
        delay = _recovery_delay(case, profile, attempt)
        max_attempts = profile.auto_recover.max_attempts
        result["auto_recovery"] = {
            "catalog": self.catalog,
            "attempt": attempt,
            "max_attempts": max_attempts,
            "not_before": utc_now(delay),
        }
        return self.journal.finish(
            case.operation.id,
            state=OperationState.SUCCEEDED,
            code="quality_recovery_scheduled"
            if case.is_quality
            else "crash_recovery_scheduled",
            message=(f"{case.record.id} {case.symptom}. " if case.is_quality else "")
            + f"Automatic recovery {attempt} of {max_attempts} starts "
            + (f"in {delay} s." if delay else "now."),
            result=result,
        )

    def _recent_attempts(self, deployment_id: str, policy: AutoRecovery) -> int:
        """Count the recoveries that started within the profile's window."""
        cutoff = utc_now(-policy.window_s)
        return sum(
            other.action is OperationAction.RECOVER
            and other.requester == WATCHDOG
            and other.state is not OperationState.CANCELLED
            and other.created_at >= cutoff
            and operation_deployment_id(other) == deployment_id
            for other in self.journal.list_operations()
        )

    def _refusal_for_profile(
        self, case: _Case, profile: ModelProfile
    ) -> OperationError | None:
        """Why the catalog's profile does not allow recovering this deployment."""
        record = case.record
        # An enabled quality_watch.recover implies auto_recover.enabled.
        if not profile.auto_recover.enabled:
            return OperationError(
                "deployment_crashed",
                f"{record.id} stopped serving. Profile {profile.profile_id} does "
                "not enable automatic recovery.",
                "Read the crash report, then recover baseline for the profile and "
                "load it again.",
            )
        revision = case.spec.profile.get("revision")
        if revision != profile.revision:
            return OperationError(
                "profile_revision_changed",
                f"{record.id} ran revision {revision} of profile "
                f"{profile.profile_id}, but the catalog holds revision "
                f"{profile.revision}, so the watchdog does not load it.",
                "Load the profile deliberately in a maintenance window.",
            )
        try:
            validate_placement(
                profile, [self._nodes[node_id] for node_id in record.node_ids]
            )
        except ProjectionError as error:
            return OperationError(
                "placement_not_allowed",
                f"Profile {profile.profile_id} no longer admits the nodes "
                f"{record.id} ran on, so the watchdog does not load it.",
                error.remediation,
            )
        return None

    def _save(self, case: _Case, observed_state: str) -> None:
        """Record what the report proved, owned by the report."""
        self.journal.save_deployment(
            replace(
                case.record,
                desired_state="ready",
                observed_state=observed_state,
                owning_operation_id=case.operation.id,
                updated_at=utc_now(),
            )
        )


def _refusal_for_evidence(case: _Case, profile: ModelProfile) -> OperationError | None:
    """Why a recovery could not help or might stop someone else's work."""
    deployment_id = case.record.id
    if case.faults:
        return OperationError(
            "gpu_fault",
            gpu_fault_message(case.faults),
            "Reset the GPU (on a DGX Spark, reboot the node), then load the "
            "profile again.",
        )
    foreign = foreign_ranks(deployment_id, case.observations)
    if foreign:
        return OperationError(
            "deployment_unrecognized",
            f"{deployment_id} {case.symptom}, but {', '.join(foreign)} "
            f"{'runs' if len(foreign) == 1 else 'run'} a workload the controller "
            "cannot prove is this deployment's, so the watchdog stops nothing.",
            "Stop that workload with the tool that started it, then recover "
            "baseline for the profile and load it again.",
        )
    if case.is_quality and not profile.quality_watch.recover:
        return OperationError(
            "output_degraded",
            f"{deployment_id} {case.symptom}. Profile {profile.profile_id} does not "
            "enable quality_watch.recover, so the watchdog stops nothing.",
            "Inspect the running server if needed, then recover baseline for "
            "the profile and load it again.",
        )
    if not case.is_quality and case.every_rank_runs:
        return OperationError(
            "deployment_unhealthy",
            f"{deployment_id} fails readiness while every rank still runs, so "
            "the watchdog stops nothing.",
            "Check the endpoint. If it hangs, recover baseline and load the "
            "profile. If it serves, load the profile again to resume watching.",
        )
    return None


def _refusal_for_budget(
    case: _Case, policy: AutoRecovery, attempt: int
) -> OperationError | None:
    if attempt <= policy.max_attempts:
        return None
    window = (
        f"{policy.window_s // 60} min"
        if policy.window_s < 3600
        else f"{policy.window_s / 3600:g} h"
    )
    return OperationError(
        "crash_loop_detected",
        f"{case.record.id} {case.symptom if case.is_quality else 'is not serving'} "
        f"after {attempt - 1} automatic recoveries within {window}, so the watchdog "
        "stopped.",
        f"Read the {'quality' if case.is_quality else 'crash'} reports for the "
        "cause, then load the profile deliberately once it is fixed.",
    )


def _recovery_delay(case: _Case, profile: ModelProfile, attempt: int) -> int:
    """Seconds until the attempt may start: none, then a doubling backoff."""
    delay = 0 if attempt == 1 else profile.auto_recover.backoff_s * 2 ** (attempt - 2)
    # The hold keeps a degraded server for inspection; a crashed one is gone.
    if case.is_quality and case.every_rank_runs:
        return max(delay, profile.quality_watch.hold_s)
    return delay


def _unchanged_result(
    operation: OperationRecord, record: DeploymentRecord
) -> dict[str, Any]:
    """The result of a report that recorded no failure."""
    result: dict[str, Any] = {"deployment_id": record.id}
    if operation.action is OperationAction.CRASH_REPORT:
        result["crashed"] = False
    return result


def _bundle_lines(lines: Iterable[str]) -> list[str]:
    return [redact_secrets(line)[:_LOG_LINE_CHARS] for line in lines]


def _rank_note(rank: Mapping[str, Any]) -> str:
    """One rank's state, last log and kernel lines as the browser can show them."""
    summary = f"{rank['node_id']} ({rank['role']}): {rank['problem'] or 'ready'}."
    note = summary
    if lines := readable_lines(rank["log_tail"], limit=3):
        note += f" Last log lines: {' | '.join(lines)}"
    if faults := readable_lines(rank["kernel_faults"], limit=1):
        note += f" Kernel log: {faults[0]}"
    return note if safe_text(note) == note else summary
