# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""The ``update`` operation: update every node and restore what was serving.

One operation holds the cluster lease and every node lease from start to end.
Its order is a contract: prove that every node can be updated and every serving
deployment restored; download everything while the deployments keep serving;
only then stop them, install, and reboot the nodes that installed something;
restore the deployments through the normal readiness and canary checks.

A node whose install fails or cannot start, or that refuses its reboot, is
not rebooted; the others still are, the deployments are still restored, and
the operation ends ``needs-attention``. If the stop fails, nothing is installed
and the deployments are restored at once. Only the restore repeats a step: its
preflight, and a start whose answer was lost.
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import subprocess
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from controller.operations import (
    DeploymentRecord,
    DeploymentSpec,
    OperationError,
    OperationPhase,
    OperationRecord,
    OperationState,
)
from controller.orchestrator import MaintenanceStopUndone, OperationOrchestrator
from controller.persistence import OperationJournal
from controller.resources import (
    readable_lines,
    redacted_traceback,
    safe_text,
    unread_node_message,
)
from controller.transport.base import NodeObservation, NodeTransport
from controller.updates.node_reports import (
    NodeFacts,
    RunStatus,
    UpdateCheck,
    UpdateNodeError,
)
from controller.updates.nodeops import UpdateNodeOps, relay_hosts, relay_tunnels
from controller.updates.relay import UpdateRelay
from controller.updates.settings import UpdateSettings

logger = logging.getLogger(__name__)

_RUN_LABELS = {"download": "Downloading", "apply": "Installing"}
_CHECK_ADVICE = {
    "node_unreachable": "Check the connection to the node and the update source, "
    "then update again.",
    "update_check_failed": "The update helper stopped early on the node. Check its "
    "free disk space and its apt sources, then update again.",
    "update_running": "Wait until the helper's run on the node has finished, then "
    "update again.",
    "systemd_unavailable": "Check systemd on the node, then update again.",
}


@contextlib.contextmanager
def _keep_host_awake() -> Iterator[None]:
    """Hold off macOS idle sleep while an update runs.

    The relay and every tunnel live on this host; sleep in the middle of an
    update would strand the nodes with the model stopped.
    """
    caffeinate = shutil.which("caffeinate")
    if caffeinate is None:
        yield
        return
    process = subprocess.Popen(  # noqa: S603 - fixed argv
        [caffeinate, "-i", "-w", str(os.getpid())],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        yield
    finally:
        process.terminate()
        process.wait(timeout=5)


@dataclass
class _Update:
    """One update operation and what it has done so far."""

    operation_id: str
    node_ids: Sequence[str]
    stopped: list[DeploymentRecord] = field(default_factory=list)
    mutated: bool = False
    before: dict[str, NodeFacts] = field(default_factory=dict)
    installed: dict[str, RunStatus] = field(default_factory=dict)
    rebooted: set[str] = field(default_factory=set)
    after: dict[str, NodeFacts] = field(default_factory=dict)
    restored: list[str] = field(default_factory=list)
    canary: dict[str, Any] | None = None
    relay: dict[str, object] = field(default_factory=dict)


class ClusterUpdateEngine:
    """Execute queued ``update`` operations on the lifecycle worker."""

    def __init__(
        self,
        journal: OperationJournal,
        orchestrator: OperationOrchestrator,
        transport: NodeTransport,
        node_ops: UpdateNodeOps,
        relay: UpdateRelay,
        settings: Callable[[], UpdateSettings],
        live_recipe_operations: Callable[[], Collection[str]],
        *,
        download_timeout_seconds: float = 4 * 3600,
        install_timeout_seconds: float = 2 * 3600,
        reboot_timeout_seconds: float = 45 * 60,
        poll_seconds: float = 10.0,
        sleeper: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.journal = journal
        self.orchestrator = orchestrator
        self.transport = transport
        self.node_ops = node_ops
        self.relay = relay
        self._settings = settings
        self._live_recipe_operations = live_recipe_operations
        self._timeouts = {
            "download": download_timeout_seconds,
            "apply": install_timeout_seconds,
        }
        self._reboot_timeout = reboot_timeout_seconds
        self._poll = poll_seconds
        self._sleep = sleeper
        self._monotonic = monotonic

    def run(self, operation_id: str) -> OperationRecord:
        operation, claimed = self.journal.claim_operation(operation_id)
        if not claimed:
            return operation
        update = _Update(operation_id, operation.node_ids)
        try:
            with (
                _keep_host_awake(),
                self.orchestrator.maintenance_leases(
                    operation_id,
                    operation.node_ids,
                    "Acquiring cluster maintenance leases.",
                ),
            ):
                return self._update(update)
        except OperationError as error:
            failure = error
        except Exception as error:
            if isinstance(error, UpdateNodeError | OSError) and not update.mutated:
                # Relay and tunnel setup fail outside every node step.
                failure = OperationError(
                    getattr(error, "code", "relay_failed"),
                    f"The update relay failed: {error}",
                    "Check the controller's connection to the nodes and that port "
                    "18877 is free on every node, then retry.",
                )
            else:
                # Last resort: a claimed update must never stay running or hide a
                # stopped model.
                logger.error("update engine failed:\n%s", redacted_traceback(error))
                failure = OperationError(
                    "internal_error",
                    f"Unexpected update engine error: {error}",
                    "Inspect the operation events and the nodes, then load the "
                    "previous profile if it is not serving.",
                )
        return self.journal.finish_with_error(
            operation_id,
            failure,
            needs_attention=update.mutated,
            result=_result(update) if update.mutated else None,
        )

    def _update(self, update: _Update) -> OperationRecord:
        self._require_updatable(update)
        with self.relay.serving(
            self._settings().relay_source(), relay_hosts(update.before.values())
        ) as relay:
            try:
                with relay_tunnels(self.node_ops, update.node_ids, relay):
                    pending = self._find_updates(update)
                    if pending:
                        self._run_on_nodes(update, "download")
                        self._stop_serving(update)
                        self.journal.advance(
                            update.operation_id,
                            phase=OperationPhase.UPDATING,
                            code="update_install_started",
                            message="Installing package and firmware updates on "
                            "every node.",
                        )
                        update.installed = self._run_on_nodes(update, "apply")
            finally:
                update.relay = relay.stats.snapshot()
        # Once the operation has ended, a check may need the nodes' relay port.
        if not pending:
            return self._finish_up_to_date(update)
        refused = self._reboot(update)
        restore_error = self._restore(update)
        _require_updated(update, refused, restore_error)
        message = "Every node is updated and the previous deployments are ready."
        self.journal.advance(
            update.operation_id,
            phase=OperationPhase.COMMITTING,
            code="committing_update",
            message=message,
        )
        return self.journal.finish(
            update.operation_id,
            state=OperationState.SUCCEEDED,
            code="operation_succeeded",
            message=message,
            result=_result(update),
        )

    def _require_updatable(self, update: _Update) -> None:
        """Prove that every node can be updated and every deployment restored."""
        self.journal.advance(
            update.operation_id,
            phase=OperationPhase.REFRESHING,
            code="refreshing_nodes",
            message="Refreshing every node before the update.",
        )
        if self._live_recipe_operations():
            raise OperationError(
                "update_blocked",
                "A recipe prepare or delete is running on the nodes.",
                "Wait for the recipe operation to finish, then update again.",
            )
        serving = self._serving_deployments(update.node_ids)
        self.journal.advance(
            update.operation_id,
            phase=OperationPhase.PREFLIGHTING,
            code="update_preflight_started",
            message="Checking the update helper on every node and the serving "
            "deployments' restore preflight.",
        )
        update.before = {
            node_id: self.node_ops.facts(node_id) for node_id in update.node_ids
        }
        unreadable = [
            unread_node_message(node_id, facts.message)
            for node_id, facts in update.before.items()
            if not facts.reachable
        ]
        if unreadable:
            raise OperationError(
                "node_unreachable",
                " ".join(unreadable),
                "Check that an SSH login to the node works without errors, then "
                "update again.",
            )
        not_ready = [
            f"{node_id} ({facts.helper})"
            for node_id, facts in update.before.items()
            if facts.helper != "ready"
        ]
        if not_ready:
            raise OperationError(
                "update_helper_not_ready",
                f"The update helper is not ready on {', '.join(not_ready)}.",
                "Install the update helper from the Updates page, then retry.",
            )
        self.orchestrator.require_preflight(
            [DeploymentSpec.from_dict(record.spec) for record in serving]
        )

    def _stop_serving(self, update: _Update) -> None:
        """Record what is serving, then stop it and prove its release."""
        # The download can take hours; refuse a workload that appeared
        # meanwhile before anything stops or reboots.
        serving = self._serving_deployments(update.node_ids)
        self.journal.advance(
            update.operation_id,
            phase=OperationPhase.SNAPSHOTTING,
            code="snapshotting_prior_placement",
            message="Recording the deployments to restore after the update.",
        )
        self.journal.record_previous_placement(
            update.operation_id,
            {
                "deployments": [record.to_dict() for record in serving],
                "observed_node_ids": list(update.node_ids),
            },
        )
        update.mutated = True
        try:
            self.orchestrator.stop_for_maintenance(update.operation_id, serving)
        except MaintenanceStopUndone:
            update.mutated = False
            raise
        update.stopped = serving

    def _serving_deployments(self, node_ids: Sequence[str]) -> list[DeploymentRecord]:
        """Ready managed deployments on the nodes; refuse anything else running."""
        observations: dict[str, NodeObservation] = {}
        for node_id in node_ids:
            observation = self.transport.observe(node_id)
            if not observation.reachable:
                raise OperationError(
                    "node_unreachable",
                    unread_node_message(node_id, observation.message),
                    "Restore what the message names, such as the connection, before "
                    "updating the cluster.",
                )
            observations[node_id] = observation
        records: dict[str, DeploymentRecord] = {}
        for node_id, observation in observations.items():
            if not observation.shows_workload:
                continue
            record = (
                self.journal.get_deployment(observation.deployment_id)
                if observation.managed and observation.deployment_id
                else None
            )
            if record is None:
                raise OperationError(
                    "unmanaged_conflict",
                    f"Node {node_id} runs a workload the controller does not manage.",
                    "Stop it with the tool that started it. An update reboots the "
                    "node.",
                )
            records[record.id] = record
        for record in records.values():
            spec = DeploymentSpec.from_dict(record.spec)
            if not all(
                assignment.node_id in observations
                and observations[assignment.node_id].ready_for_assignment(
                    assignment, spec
                )
                for assignment in spec.assignments
            ):
                raise OperationError(
                    "deployment_not_ready",
                    f"Deployment {record.id} is not ready on all of its nodes.",
                    "Load or unload it until it is ready or stopped, then update.",
                )
        return list(records.values())

    def _find_updates(self, update: _Update) -> bool:
        """Check every node; return whether one needs an update or a reboot."""
        checks: dict[str, UpdateCheck] = {}
        for node_id in update.node_ids:
            try:
                checks[node_id] = self.node_ops.check(node_id)
            except UpdateNodeError as error:
                raise OperationError(
                    error.code,
                    f"Checking for updates failed on {node_id}: {error.message}",
                    _CHECK_ADVICE.get(
                        error.code, "Check the update source on the Updates page."
                    ),
                ) from None
        found = ", ".join(
            f"{node_id} {check.packages} packages and {check.firmware} firmware"
            for node_id, check in checks.items()
        )
        self.journal.advance(
            update.operation_id, code="updates_found", message=f"{found}."
        )
        return any(check.pending or check.reboot_required for check in checks.values())

    def _run_on_nodes(self, update: _Update, mode: str) -> dict[str, RunStatus]:
        """Run the helper's ``mode`` on every node at once and wait for all."""
        statuses = {
            node_id: self._start_run(update, node_id, mode)
            for node_id in update.node_ids
        }
        self._await_runs(update, mode, statuses)
        failed = {
            node_id: status
            for node_id, status in statuses.items()
            if status.state != "succeeded"
        }
        for node_id, status in failed.items():
            if status.log_tail:
                self.journal.advance(
                    update.operation_id,
                    code=f"update_{mode}_failed",
                    message=_failure_note(mode, node_id, status),
                    details={"log_tail": list(status.log_tail)},
                )
        if mode == "download" and failed:
            raise OperationError(
                "update_download_failed",
                f"Downloading updates failed on {', '.join(failed)}. The "
                "deployments kept serving.",
                "Check the update source. The relay may lack files a node needs.",
            )
        return statuses

    def _start_run(self, update: _Update, node_id: str, mode: str) -> RunStatus:
        try:
            status = self.node_ops.start_run(node_id, mode)
        except UpdateNodeError as error:
            status = self._adopt_lost_start(node_id, mode, error)
            if status.state == "failed":
                self.journal.advance(
                    update.operation_id,
                    code=f"update_{mode}_failed",
                    message=f"{_RUN_LABELS[mode]} could not start on {node_id}: "
                    f"{error.message}",
                )
        if status.mode != mode:
            # An earlier run still holds the node's helper unit.
            return RunStatus(state="failed", mode=mode, failed_step="conflict")
        return status

    def _adopt_lost_start(
        self, node_id: str, mode: str, start_error: UpdateNodeError
    ) -> RunStatus:
        """The run behind a start call that failed or whose answer was lost.

        A download is never adopted: it changes nothing a retry would not redo.
        """
        if mode != "apply":
            return _not_started(mode)
        try:
            return self._read_run(node_id, mode)
        except UpdateNodeError:
            if start_error.code != "node_unreachable":
                return _not_started(mode)
            # The install may be running, so it is polled like one that went silent.
            return RunStatus(state="unknown", mode=mode, step="starting")

    def _read_run(self, node_id: str, mode: str) -> RunStatus:
        """The node's ``mode`` run, failed if the helper finished another run last.

        The download that precedes an apply rewrote the helper's state, so an
        apply in that state is this operation's own.
        """
        status = self.node_ops.run_status(node_id)
        if status.mode != mode or status.state == "interrupted":
            # The helper may still be about to save its state or start its unit.
            self._sleep(self._poll)
            status = self.node_ops.run_status(node_id)
        if status.finished and status.mode != mode:
            return _not_started(mode)
        return status

    def _await_runs(
        self, update: _Update, mode: str, statuses: dict[str, RunStatus]
    ) -> None:
        """Refresh ``statuses`` until every run finished; journal each change."""
        deadline = self._monotonic() + self._timeouts[mode]
        reported: dict[str, tuple[str, str]] = {}
        while True:
            for node_id, status in statuses.items():
                if not status.finished:
                    with contextlib.suppress(UpdateNodeError):
                        statuses[node_id] = self._read_run(node_id, mode)
            current = {
                node_id: (status.state, status.step)
                for node_id, status in statuses.items()
            }
            if current != reported:
                reported = current
                self._note_run_progress(update, mode, statuses)
            if all(status.finished for status in statuses.values()):
                return
            if self._monotonic() >= deadline:
                raise OperationError(
                    "update_timeout",
                    f"{_RUN_LABELS[mode]} updates did not finish in time.",
                    "The helper keeps running on the nodes. Inspect its log there.",
                )
            self.orchestrator.heartbeat(update.operation_id)
            self._sleep(self._poll)

    def _note_run_progress(
        self, update: _Update, mode: str, statuses: Mapping[str, RunStatus]
    ) -> None:
        self.journal.advance(
            update.operation_id,
            code="update_progress",
            message=f"{_RUN_LABELS[mode]} updates.",
            details={
                "progress_by_node": {
                    node_id: {
                        "state": status.state
                        if status.state in {"running", "succeeded", "failed"}
                        else "unknown",
                        "step": status.step or status.state,
                    }
                    for node_id, status in statuses.items()
                }
            },
        )

    def _reboot(self, update: _Update) -> list[str]:
        """Reboot nodes that installed something; return those that refused."""
        targets = [
            node_id
            for node_id in update.node_ids
            if (status := update.installed[node_id]).state == "succeeded"
            and status.installed
        ]
        if not targets:
            return []
        self.journal.advance(
            update.operation_id,
            phase=OperationPhase.REBOOTING,
            code="rebooting_nodes",
            message=f"Rebooting {', '.join(targets)}.",
        )
        return self._reboot_until_back(update, targets)

    def _reboot_until_back(self, update: _Update, targets: Sequence[str]) -> list[str]:
        """Wait until every node is back with a new boot id and can host a model.

        A request whose answer was lost may have been accepted, so it is repeated
        and nothing is restored before the node is back or refuses. Returns the
        nodes that refused.
        """
        old_boots = {
            node_id: update.installed[node_id].boot_id or update.before[node_id].boot_id
            for node_id in targets
        }
        # Counts again from the answer, so a node that never confirms ends first.
        deadlines = dict.fromkeys(targets, self._monotonic() + self._reboot_timeout)
        unanswered: set[str] = set()
        refused: list[str] = []
        while True:
            for node_id in [node for node in deadlines if node not in update.rebooted]:
                try:
                    self.node_ops.reboot(node_id, old_boots[node_id])
                except UpdateNodeError as error:
                    if error.code != "node_unreachable":
                        del deadlines[node_id]
                        refused.append(node_id)
                        self.journal.advance(
                            update.operation_id,
                            code="node_reboot_refused",
                            message=f"{node_id} did not accept the reboot: "
                            f"{error.message}",
                        )
                    elif node_id not in unanswered:
                        unanswered.add(node_id)
                        self.journal.advance(
                            update.operation_id,
                            code="reboot_answer_lost",
                            message=f"{node_id} did not confirm its reboot request, so "
                            f"it may still reboot. The request is repeated: "
                            f"{error.message}",
                        )
                else:
                    update.rebooted.add(node_id)
                    deadlines[node_id] = self._monotonic() + self._reboot_timeout
            for node_id in [node for node in deadlines if node in update.rebooted]:
                facts = self.node_ops.facts(node_id)
                if facts.booted and facts.boot_id != old_boots[node_id]:
                    del deadlines[node_id]
                    update.after[node_id] = facts
                    self.journal.advance(
                        update.operation_id,
                        code="node_back_online",
                        message=f"{node_id} is back on kernel "
                        f"{facts.kernel or 'unknown'}, driver "
                        f"{facts.driver or 'unknown'}.",
                    )
            if not deadlines:
                return refused
            if self._monotonic() >= max(deadlines.values()):
                raise _reboot_timeout(deadlines, update.rebooted)
            self.orchestrator.heartbeat(update.operation_id)
            self._sleep(self._poll)

    def _restore(self, update: _Update) -> str:
        """Restore the stopped deployments; return a failure message, if any."""
        if not update.stopped:
            return ""
        specs = [DeploymentSpec.from_dict(record.spec) for record in update.stopped]
        try:
            canaries = self.orchestrator.restore_after_maintenance(
                update.operation_id, specs
            )
        except OperationError as error:
            restored = ", ".join(spec.deployment_id for spec in specs)
            return f"Restoring {restored} failed: {error.message}"
        update.restored = [spec.deployment_id for spec in specs]
        update.canary = canaries[0] if canaries else None
        return ""

    def _finish_up_to_date(self, update: _Update) -> OperationRecord:
        message = "Every node is up to date. The deployments were not touched."
        self.journal.advance(
            update.operation_id,
            phase=OperationPhase.COMMITTING,
            code="cluster_up_to_date",
            message=message,
        )
        update.installed = {
            node_id: RunStatus(state="succeeded", packages=0, firmware=0)
            for node_id in update.before
        }
        return self.journal.finish(
            update.operation_id,
            state=OperationState.SUCCEEDED,
            code="cluster_up_to_date",
            message=message,
            result={**_result(update), "up_to_date": True},
        )


def _not_started(mode: str) -> RunStatus:
    return RunStatus(state="failed", mode=mode, step="starting", failed_step="starting")


def _result(update: _Update) -> dict[str, Any]:
    result: dict[str, Any] = {
        "up_to_date": False,
        "restored_deployments": update.restored,
        "nodes": [_node_result(node_id, update) for node_id in update.before],
        "relay": update.relay,
    }
    if update.canary is not None:
        result["completion_canary"] = update.canary
    return result


def _node_result(node_id: str, update: _Update) -> dict[str, Any]:
    before = update.before[node_id]
    after = update.after.get(node_id, before)
    status = update.installed.get(node_id)
    return {
        "node_id": node_id,
        "packages": status.packages if status else None,
        "firmware": status.firmware if status else None,
        "rebooted": node_id in update.rebooted,
        "kernel_before": before.kernel,
        "kernel_after": after.kernel,
        "driver_before": before.driver,
        "driver_after": after.driver,
    }


def _reboot_timeout(
    pending: Collection[str], accepted: Collection[str]
) -> OperationError:
    """Tell nodes that did not come back from those that never confirmed."""
    away = ", ".join(sorted(node for node in pending if node in accepted))
    unconfirmed = ", ".join(sorted(node for node in pending if node not in accepted))
    problems: list[str] = []
    advice: list[str] = []
    if away:
        problems.append(
            f"{away} did not come back after the reboot with a finished boot, "
            "Docker, the GPU and its cluster links."
        )
        advice.append("Inspect the node's console. Firmware updates can take long.")
    if unconfirmed:
        problems.append(
            f"{unconfirmed} did not confirm its reboot request, so it may still be "
            "on its old boot."
        )
        advice.append(
            f"Check the connection to {unconfirmed} and its console, and reboot it "
            "by hand if it has not rebooted."
        )
    advice.append("Load the previous profile once every node is back.")
    return OperationError("node_reboot_timeout", " ".join(problems), " ".join(advice))


def _require_updated(
    update: _Update, refused: Sequence[str], restore_error: str
) -> None:
    """Raise the first problem the finished run left for the operator."""
    failed = [
        node_id
        for node_id, status in update.installed.items()
        if status.state != "succeeded"
    ]
    restored = restore_error or (
        "The previous deployments were restored."
        if update.stopped
        else "No deployment was serving."
    )
    unreported = [
        node_id
        for node_id, status in update.installed.items()
        if status.state == "succeeded" and status.installed is None
    ]
    problems: list[str] = []
    advice: list[str] = []
    if failed:
        problems.append(f"Installing updates failed on {', '.join(failed)}.")
        advice.append(
            "Read the helper log tail in the operation events and fix the "
            "node's package state before the next update."
        )
    if unreported:
        nodes = ", ".join(unreported)
        problems.append(f"The install ended without a readable result on {nodes}.")
        advice.append(
            f"Read the update helper's log on {nodes}. If it installed something, "
            "reboot by hand in a maintenance window before the next update."
        )
    if problems:
        raise OperationError(
            "update_install_failed",
            f"{' '.join(problems)} Those nodes were not rebooted. {restored}",
            " ".join(advice),
        )
    if refused:
        raise OperationError(
            "node_reboot_refused",
            f"{', '.join(refused)} did not accept the reboot. {restored}",
            "Reboot those nodes by hand in a maintenance window.",
        )
    if restore_error:
        raise OperationError(
            "update_restore_failed",
            restore_error,
            "The nodes are updated. Load the previous profile again, or "
            "inspect the runtime against the updated driver and kernel.",
        )


def _failure_note(mode: str, node_id: str, status: RunStatus) -> str:
    """A failed run's last log lines, if the browser can show them.

    The journal keeps the raw tail in the event details.
    """
    summary = (
        f"{_RUN_LABELS[mode]} failed on {node_id} at "
        f"{status.failed_step or status.state}. "
    )
    lines = readable_lines(status.log_tail)
    note = summary + " | ".join(lines)
    if not lines or safe_text(note) != note:
        return summary + "See the helper log on the node."
    return note
