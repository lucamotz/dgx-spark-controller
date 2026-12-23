# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Watch serving deployments and drive their automatic crash recovery.

A host-level thread looks at the journal every 30 seconds. It never stops or
starts anything itself; it only queues operations on the lifecycle worker:

- A deployment the controller last left serving gets the full readiness check
  of every rank. Failed probes in a row queue a ``crash-report``
  (:mod:`controller.crash_report`). A GPU fault that needs a reset queues it at
  once.
- Evidence of degraded output (:mod:`controller.quality_watch`) queues a
  ``quality-report``.
- A report that scheduled a recovery gets it once its time has come: baseline
  recovery, then a load of the same profile. A schedule made with another
  catalog (before a restart or reload) is decided again by a new report.
- A recovery attempt that ended without serving queues another crash report,
  which retries within the profile's budget or ends ``needs-attention``. An
  attempt that itself ended ``needs-attention`` is left to the operator.
- A report that found a workload it cannot identify is repeated once the nodes
  prove a crash.

Nothing is queued while the watchdog is paused, while any lifecycle operation
is queued or running, or while any lease is held. The watchdog also leaves a
deployment alone once an operator's operation used its nodes after its crash
report, because the operator has taken over.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import Executor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from controller.app import ApplicationError, ControllerApplication
from controller.crash_report import (
    WATCHDOG,
    crash_proven,
    gpu_fault_message,
    gpu_faults,
    rank_problems,
    watchdog_key,
)
from controller.domain import ModelProfile
from controller.operations import (
    RECIPE_ACTIONS,
    DeploymentRecord,
    DeploymentSpec,
    OperationAction,
    OperationRecord,
    OperationState,
    utc_now,
)
from controller.paths import write_private_json
from controller.quality_watch import (
    QualityMonitor,
    describe_degradation,
    evidence_to_judge_again,
)
from controller.resources import (
    operation_deployment_id,
    redacted_traceback,
    safe_text,
)

logger = logging.getLogger(__name__)

PROBE_SECONDS = 30.0
CONFIRM_PROBES = 3
CONFIRM_SECONDS = 60.0
# A crash report that failed (for example on an unreachable node) is
# repeated at most this often for the same deployment state.
REPORT_RETRY_SECONDS = 300.0
_SERVING_OWNERS = frozenset({OperationAction.LOAD, OperationAction.UPDATE})
_REPORTS = frozenset({OperationAction.CRASH_REPORT, OperationAction.QUALITY_REPORT})
_ACTIVE = frozenset({OperationState.QUEUED, OperationState.RUNNING})
_LEFT_NOTHING = frozenset({OperationState.FAILED, OperationState.CANCELLED})


def desktop_notify(title: str, message: str) -> None:
    """Log the event and show it as a macOS notification where possible."""
    logger.warning("%s: %s", title, message)
    osascript = shutil.which("osascript")
    if osascript is None:
        return
    # Not waited for: a slow notification must never hold up the watchdog.
    subprocess.Popen(  # noqa: S603 - fixed script; title and message are arguments
        [
            osascript,
            "-e",
            "on run argv",
            "-e",
            "display notification (item 2 of argv) with title (item 1 of argv)",
            "-e",
            "end run",
            title,
            message,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


@dataclass
class _Suspect:
    """Failed probes of one deployment since its owner last changed."""

    owner_id: str
    since: float
    first_failed_at: str
    failures: int = 0


@dataclass(frozen=True)
class _Status:
    """Where the watchdog stands with a deployment and the operation that owns it."""

    state: str
    record: DeploymentRecord
    owner: OperationRecord


class DeploymentWatchdog:
    """Detect crashed or degraded deployments; queue reports and recoveries."""

    def __init__(
        self,
        *,
        app: Callable[[], ControllerApplication | None],
        state_path: Path,
        monotonic: Callable[[], float] = time.monotonic,
        notify: Callable[[str, str], None] = desktop_notify,
        probes: Executor | None = None,
    ) -> None:
        self._app = app
        self._state_path = state_path
        self._monotonic = monotonic
        self._notify = notify
        self._quality = QualityMonitor(monotonic, probes)
        self._mutex = threading.Lock()
        self._paused = _read_paused(state_path)
        self._suspects: dict[str, _Suspect] = {}
        self._announced: set[str] = set()
        # Owners whose GPU fault was announced, so that a repeated report
        # does not announce it again.
        self._gpu_alerted: set[str] = set()
        # Outcomes that finished before this process started were announced
        # by the process that saw them.
        self._started_at = utc_now()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._loop, name="dgx-watchdog", daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def paused(self) -> bool:
        with self._mutex:
            return self._paused

    def save(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Pause or resume the watchdog; the switch survives a restart."""
        if set(body) != {"paused"} or not isinstance(body["paused"], bool):
            raise ApplicationError(
                "invalid_request",
                "Send only a boolean paused field.",
                'Send {"paused": true} or {"paused": false}.',
            )
        with self._mutex:
            write_private_json(
                self._state_path, {"schema_version": 1, "paused": body["paused"]}
            )
            self._paused = body["paused"]
            self._suspects.clear()
            self._quality.clear()
        return self.overview()

    def overview(self) -> dict[str, Any]:
        """The pause switch and every watched or recovering deployment."""
        app = self._app()
        items = []
        if app is not None:
            busy = {
                operation_deployment_id(operation)
                for operation in app.journal.list_operations(states=list(_ACTIVE))
            }
            for record in app.journal.list_deployments():
                status = self._status(app, record)
                if record.profile_id in app.profiles and (status or record.id in busy):
                    profile = app.profiles[record.profile_id]
                    items.append(
                        self._resource(profile, record, status, record.id in busy)
                    )
        return {"paused": self.paused(), "deployments": items}

    def _resource(
        self,
        profile: ModelProfile,
        record: DeploymentRecord,
        status: _Status | None,
        busy: bool,
    ) -> dict[str, Any]:
        with self._mutex:
            suspect = self._suspects.get(record.id)
        if busy or status is None:
            state = "busy"
        elif status.state == "watching" and suspect:
            state = "failing"
        else:
            state = status.state
        schedule = _recovery_schedule(status.owner) if status else {}
        return {
            "deployment_id": record.id,
            "profile_id": record.profile_id,
            "auto_recover": profile.auto_recover.enabled,
            "quality_watch": self._quality.resource(record.id, profile.quality_watch)
            if profile.quality_watch.enabled
            else None,
            "degraded": status is not None
            and status.owner.action is OperationAction.QUALITY_REPORT,
            "state": state,
            "failed_probes": suspect.failures if suspect else 0,
            "operation_id": record.owning_operation_id,
            "attempt": schedule.get("attempt"),
            "max_attempts": schedule.get("max_attempts"),
            "next_attempt_at": schedule.get("not_before")
            if state == "recovery-scheduled"
            else None,
            "message": safe_text(status.owner.error_message)
            if status and state == "needs-attention"
            else None,
        }

    def tick(self) -> None:
        """Probe watched deployments and queue at most one operation."""
        app = self._app()
        if app is None or self.paused() or not app.lifecycle_idle():
            with self._mutex:
                self._suspects.clear()
            self._quality.clear()
            return
        for record in app.journal.list_deployments():
            status = self._status(app, record)
            if status is None or status.state != "watching":
                self._clear_suspect(record.id)
                self._quality.forget(record.id)
            if status is None:
                continue
            self._announce(app, status)
            if self._queue_next_step(app, status):
                return

    def _queue_next_step(self, app: ControllerApplication, status: _Status) -> bool:
        """Queue what the deployment needs now; return whether anything was."""
        match status.state:
            case "watching":
                return self._probe(app, status)
            case "report-due":
                return _repeat_report(app, status)
            case "needs-attention":
                return _report_after_foreign_workload(app, status)
            case "recovery-scheduled" if (
                _recovery_schedule(status.owner)["not_before"] <= utc_now()
            ):
                app.submit_recovery(status.owner.id, lambda: not self.paused())
                return True
        return False

    def _status(
        self, app: ControllerApplication, record: DeploymentRecord
    ) -> _Status | None:
        """Where the watchdog stands with one deployment, or ``None``."""
        owner = (
            app.journal.get_operation(record.owning_operation_id)
            if record.owning_operation_id
            else None
        )
        if (
            owner is None
            or record.profile_id not in app.profiles
            or not set(record.node_ids).issubset(app.nodes)
            or owner.state in _ACTIVE
        ):
            return None
        if _left_serving(record, owner):
            return _Status("watching", record, owner)
        if (
            owner.requester != WATCHDOG
            # A recovery of another deployment took a node from this one.
            or operation_deployment_id(owner) != record.id
        ):
            return None
        if owner.state is OperationState.NEEDS_ATTENTION:
            return _Status("needs-attention", record, owner)
        if _operator_used_nodes_since(app, record, owner):
            return _Status("superseded", record, owner)
        if owner.action not in _REPORTS:
            # A recovery attempt that ended without a serving load.
            return _Status("report-due", record, owner)
        schedule = _recovery_schedule(owner)
        if owner.state is not OperationState.SUCCEEDED or not schedule:
            return None
        attempt = watchdog_key(owner.id, "recover")
        # The catalog may have changed since the report decided, and a recovery
        # that did not start or failed before changing anything leaves the
        # deployment to its report.
        if schedule["catalog"] != app.crash_reporter.catalog or any(
            operation.idempotency_key == attempt
            for operation in app.journal.list_operations()
        ):
            return _Status("report-due", record, owner)
        return _Status("recovery-scheduled", record, owner)

    def _probe(self, app: ControllerApplication, status: _Status) -> bool:
        """Probe one watched deployment; return whether a report was queued."""
        record, owner = status.record, status.owner
        spec = DeploymentSpec.from_dict(record.spec)
        # An unreadable kernel log shows no fault, like an unreachable node.
        faults = gpu_faults(app.transport, spec.node_ids, owner)
        if faults:
            self._clear_suspect(record.id)
            if owner.id not in self._gpu_alerted:
                self._gpu_alerted.add(owner.id)
                self._notify(
                    f"{app.profiles[record.profile_id].display_name} has a GPU fault",
                    safe_text(gpu_fault_message(faults)),
                )
            return _submit_report(
                app, status, OperationAction.CRASH_REPORT, {"gpu_faults": faults}
            )
        observations = app.refresh_observations(spec.node_ids)
        problems = rank_problems(spec, observations)
        if not problems:
            self._clear_suspect(record.id)
            return self._probe_quality(app, status, spec)
        # A network loss is no evidence of a crash, and recovery needs every
        # node anyway.
        if not all(observation.reachable for observation in observations.values()):
            self._clear_suspect(record.id)
            return False
        suspect = self._count_failure(record.id, owner.id)
        return suspect is not None and _submit_report(
            app,
            status,
            OperationAction.CRASH_REPORT,
            {
                "failed_probes": suspect.failures,
                "first_failed_at": suspect.first_failed_at,
                "problems": problems,
            },
        )

    def _probe_quality(
        self, app: ControllerApplication, status: _Status, spec: DeploymentSpec
    ) -> bool:
        """Look for degraded output; return whether a report was queued."""
        profile = app.profiles[status.record.profile_id]
        for collect in (self._quality.low_acceptance, self._quality.failed_copies):
            evidence = collect(app.transport, profile, spec, status.owner.id)
            if evidence and _submit_report(
                app, status, OperationAction.QUALITY_REPORT, evidence
            ):
                return True
        return False

    def _clear_suspect(self, deployment_id: str) -> None:
        with self._mutex:
            self._suspects.pop(deployment_id, None)

    def _count_failure(self, deployment_id: str, owner_id: str) -> _Suspect | None:
        """Count a failed probe; return the suspect once its crash is confirmed."""
        with self._mutex:
            now = self._monotonic()
            suspect = self._suspects.get(deployment_id)
            if suspect is None or suspect.owner_id != owner_id:
                suspect = _Suspect(owner_id, now, utc_now())
                self._suspects[deployment_id] = suspect
            suspect.failures += 1
            confirmed = (
                suspect.failures >= CONFIRM_PROBES
                and now - suspect.since >= CONFIRM_SECONDS
            )
            return self._suspects.pop(deployment_id) if confirmed else None

    def _announce(self, app: ControllerApplication, status: _Status) -> None:
        """Notify once about a crash, a recovery, or an end needing attention."""
        owner = status.owner
        if (
            owner.requester != WATCHDOG
            or owner.id in self._announced
            or owner.updated_at < self._started_at
        ):
            return
        name = app.profiles[status.record.profile_id].display_name
        if announcement := _announcement(name, owner):
            title, message = announcement
            self._announced.add(owner.id)
            self._notify(title, safe_text(message))

    def _loop(self) -> None:
        while not self._stop.wait(PROBE_SECONDS):
            try:
                self.tick()
            except Exception as error:
                # The watchdog must outlive one bad tick (e.g. a reload).
                logger.error("watchdog tick failed:\n%s", redacted_traceback(error))


def _submit_report(
    app: ControllerApplication,
    status: _Status,
    action: OperationAction,
    evidence: Mapping[str, Any],
) -> bool:
    """Queue a report unless one on the same state failed recently."""
    if _report_failed_recently(app, status.owner):
        return False
    app.submit_report(action, status.record.id, status.owner.id, evidence)
    return True


def _repeat_report(app: ControllerApplication, status: _Status) -> bool:
    """Decide a stale schedule, or an attempt that did not serve, again."""
    record, owner = status.record, status.owner
    node_ids = DeploymentSpec.from_dict(record.spec).node_ids
    if _report_failed_recently(app, owner) or not all(
        observation.reachable
        for observation in app.refresh_observations(node_ids).values()
    ):
        return False
    if owner.action is OperationAction.QUALITY_REPORT:
        watch = app.profiles[record.profile_id].quality_watch
        evidence = evidence_to_judge_again(watch, owner.request)
        app.submit_report(owner.action, record.id, owner.id, evidence)
    else:
        app.submit_report(OperationAction.CRASH_REPORT, record.id, owner.id, {})
    return True


def _report_after_foreign_workload(app: ControllerApplication, status: _Status) -> bool:
    """Report again once the workload that blocked a recovery is gone."""
    record, owner = status.record, status.owner
    if (
        owner.error_code != "deployment_unrecognized"
        or not _retry_due(owner)
        or _operator_used_nodes_since(app, record, owner)
        or _report_failed_recently(app, owner)
        or not crash_proven(record.id, app.refresh_observations(record.node_ids))
    ):
        return False
    app.submit_report(OperationAction.CRASH_REPORT, record.id, owner.id, {})
    return True


def _left_serving(record: DeploymentRecord, owner: OperationRecord) -> bool:
    """Whether ``owner`` left the deployment serving, so that it is watched."""
    if record.desired_state != "ready":
        return False
    if owner.state is OperationState.SUCCEEDED:
        result = owner.result or {}
        if owner.action is OperationAction.CRASH_REPORT:
            return not result["crashed"]
        if owner.action is OperationAction.QUALITY_REPORT:
            return "auto_recovery" not in result
        return owner.action in _SERVING_OWNERS
    # A rolled-back switch, or an update that failed after its restore, leaves
    # a deployment it proved ready owned by the failed operation.
    return (
        record.observed_state == "ready"
        and owner.action in _SERVING_OWNERS
        and owner.requester != WATCHDOG
    )


def _recovery_schedule(report: OperationRecord) -> dict[str, Any]:
    return (report.result or {}).get("auto_recovery") or {}


def _retry_due(operation: OperationRecord) -> bool:
    return operation.updated_at <= utc_now(-REPORT_RETRY_SECONDS)


def _report_failed_recently(app: ControllerApplication, owner: OperationRecord) -> bool:
    """Whether the newest report on the same deployment state failed recently."""
    for operation in app.journal.list_operations():
        if (
            operation.action in _REPORTS
            and operation.request.get("after_operation_id") == owner.id
        ):
            return operation.state is OperationState.FAILED and not _retry_due(
                operation
            )
    return False


def _operator_used_nodes_since(
    app: ControllerApplication, record: DeploymentRecord, since: OperationRecord
) -> bool:
    """Whether an operator's operation used the nodes after ``since``.

    Reconciliation only reads, and an operation that failed or was cancelled
    left the nodes as it found them.
    """
    nodes = set(record.node_ids)
    for operation in app.journal.list_operations():
        if operation.id == since.id:
            return False
        if (
            operation.action in RECIPE_ACTIONS
            or operation.action is OperationAction.RECONCILE
            or operation.state in _LEFT_NOTHING
            or (
                operation.requester == WATCHDOG
                and operation_deployment_id(operation) == record.id
            )
        ):
            continue
        if nodes.intersection(operation.node_ids):
            return True
    return False


def _announcement(name: str, owner: OperationRecord) -> tuple[str, str] | None:
    """The title and message of a watchdog outcome worth a notification."""
    if owner.state is OperationState.NEEDS_ATTENTION:
        return f"{name} needs attention", owner.error_message or ""
    if owner.action is OperationAction.LOAD and owner.state is OperationState.SUCCEEDED:
        return f"{name} is serving again", "Automatic recovery finished."
    schedule = _recovery_schedule(owner)
    if not schedule:
        return None
    recovery = (
        f"Automatic recovery {schedule['attempt']} of {schedule['max_attempts']} "
        "is scheduled."
    )
    if owner.action is OperationAction.QUALITY_REPORT:
        degradation = describe_degradation(owner.request)
        return f"{name} output is degraded", f"It {degradation}. {recovery}"
    problems = ", ".join(
        f"{rank['node_id']}: {rank['problem']}"
        for rank in (owner.result or {})["ranks"]
        if rank["problem"]
    )
    return f"{name} stopped serving", f"{problems}. {recovery}"


def _read_paused(path: Path) -> bool:
    """The saved pause switch; an unreadable file keeps the watchdog paused."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        logger.warning("watchdog state %s is unreadable, so it stays paused", path)
        return True
    return not isinstance(value, Mapping) or value.get("paused") is not False
