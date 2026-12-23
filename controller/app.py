# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""The application service behind the HTTP API.

It validates identifier-only requests, projects reviewed configuration into
journaled operations and runs them on one local worker. It neither parses HTTP
nor builds remote commands.
"""

from __future__ import annotations

import re
import threading
import uuid
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from controller.crash_report import (
    WATCHDOG,
    CrashReporter,
    crash_proven,
    only_own_workload,
    watchdog_key,
)
from controller.domain import (
    DeploymentMode,
    ModelProfile,
    NodeConfig,
    profile_matches_node,
)
from controller.errors import ControllerError
from controller.operations import (
    RECIPE_ACTIONS,
    DeploymentRecord,
    DeploymentSpec,
    OperationAction,
    OperationPhase,
    OperationRecord,
    OperationState,
    utc_now,
)
from controller.orchestrator import OperationOrchestrator
from controller.persistence import OperationJournal
from controller.projection import ProjectionError, endpoint_url, project_deployment
from controller.reconcile import Reconciler
from controller.resources import (
    PUBLIC_ID_RE,
    deployment_resource,
    model_resource,
    node_resource,
    operation_deployment_id,
    operation_resource,
    profile_resource,
    safe_text,
)
from controller.telemetry import TelemetryCache
from controller.transport.base import (
    LogChunk,
    NodeObservation,
    NodeTransport,
    UnitState,
)
from controller.updates.engine import ClusterUpdateEngine
from controller.updates.nodeops import UpdateNodeOps
from controller.updates.relay import UpdateRelay
from controller.updates.settings import UpdateSettings

VERSION = "0.2.0"
SCHEMA_VERSION = 1
_IDEMPOTENCY_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,199}\Z")

# These operations change a node only after they journaled a later phase.
_NODE_CHANGING_ACTIONS = frozenset(
    {
        OperationAction.LOAD,
        OperationAction.UNLOAD,
        OperationAction.RECOVER,
        OperationAction.UPDATE,
    }
)
_PHASES_BEFORE_A_CHANGE = frozenset(
    {
        OperationPhase.VALIDATING,
        OperationPhase.LOCKING,
        OperationPhase.REFRESHING,
        OperationPhase.PREFLIGHTING,
        OperationPhase.SNAPSHOTTING,
        OperationPhase.DRAINING,
    }
)

OperationRunner = Callable[[str], object]


class ApplicationError(ControllerError, ValueError):
    """An API error with its HTTP status."""

    def __init__(
        self,
        code: str,
        message: str,
        remediation: str,
        *,
        status: int = 400,
        retryable: bool = False,
        operation_id: str | None = None,
    ) -> None:
        super().__init__(code, message, remediation)
        self.status = status
        self.retryable = retryable
        self.operation_id = operation_id

    def envelope(self) -> dict[str, Any]:
        error: dict[str, Any] = {
            "code": self.code,
            "message": safe_text(self.message),
            "retryable": self.retryable,
            "remediation": safe_text(self.remediation),
        }
        if self.operation_id:
            error["operation_id"] = self.operation_id
        return {"error": error}


@dataclass(frozen=True)
class CachedObservation:
    """An observation and when the controller recorded it."""

    observation: NodeObservation
    observed_at: str


def require_idempotency_key(value: str) -> None:
    """Reject a missing or unbounded ``Idempotency-Key`` header value."""
    if not isinstance(value, str) or not _IDEMPOTENCY_RE.fullmatch(value):
        raise ApplicationError(
            "invalid_idempotency_key",
            "A bounded Idempotency-Key header is required for this operation.",
            "Generate a new idempotency key and retry the same request.",
        )


class ControllerApplication:
    """Serves one node configuration; one worker runs its journaled operations."""

    def __init__(
        self,
        *,
        nodes: Sequence[NodeConfig],
        profiles: Sequence[ModelProfile],
        journal: OperationJournal,
        transport: NodeTransport,
        start_reconciliation: bool = True,
        live_operations: Callable[[], Collection[str]] = frozenset,
        owns_journal: bool = True,
        update_ops: UpdateNodeOps | None = None,
        update_relay: UpdateRelay | None = None,
        update_settings: Callable[[], UpdateSettings] = UpdateSettings,
        crash_reports_dir: Path | None = None,
    ) -> None:
        if not nodes:
            raise ValueError(
                "ControllerApplication requires at least one configured node"
            )
        # No profile is valid: a new cluster has none until a recipe is prepared.
        self.nodes = {node.node_id: node for node in nodes}
        self.profiles = {profile.profile_id: profile for profile in profiles}
        if len(self.nodes) != len(nodes) or len(self.profiles) != len(profiles):
            raise ValueError("configured node and profile identifiers must be unique")
        self.journal = journal
        self.transport = transport
        self.telemetry = TelemetryCache(tuple(self.nodes), transport.sample_telemetry)
        self.orchestrator = OperationOrchestrator(journal, transport)
        # It skips recipe operations itself, so it need not ask for the live ones:
        # the host may start it while a recipe request waits for the host.
        self.reconciler = Reconciler(journal, transport)
        self.update_engine = (
            ClusterUpdateEngine(
                journal,
                self.orchestrator,
                transport,
                update_ops,
                update_relay,
                update_settings,
                live_operations,
            )
            if update_ops is not None and update_relay is not None
            else None
        )
        self.crash_reporter = CrashReporter(
            journal,
            self.orchestrator,
            transport,
            self.nodes,
            self.profiles,
            crash_reports_dir,
        )
        self._owns_journal = owns_journal
        self._observations: dict[str, CachedObservation] = {}
        self._warnings: list[str] = []
        self._mutex = threading.RLock()
        self._closed = False
        self._scheduled_runs = 0
        self._workers = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="dgx-controller-operation"
        )
        if start_reconciliation:
            self._startup_reconcile()

    def close(self) -> None:
        """Wait for the running operation and cancel what has not started.

        A remote model is never unloaded.
        """
        with self._mutex:
            if self._closed:
                return
            self._closed = True
        self._workers.shutdown(wait=True)
        self._cancel_waiting("The controller was shutting down, so nothing started.")
        if self._owns_journal:
            self.journal.close()

    def close_if_idle(self) -> bool:
        """Close unless lifecycle work is queued or running; say whether it did."""
        # One step for ``_schedule``: work it accepts is seen here, or refused there.
        with self._mutex:
            if self.has_active_lifecycle_operation():
                return False
            self.close()
            return True

    def has_active_lifecycle_operation(self) -> bool:
        """Whether an operation other than a recipe's is queued or running.

        The worker counts as busy until a run has refreshed the nodes, also
        between its operations, such as a watchdog recovery and the load that
        follows it.
        """
        with self._mutex:
            if self._scheduled_runs:
                return True
        return any(
            record.action not in RECIPE_ACTIONS
            for record in self.journal.list_operations(
                states=[OperationState.QUEUED, OperationState.RUNNING]
            )
        )

    def lifecycle_idle(self) -> bool:
        """Whether no lifecycle work is queued or running and no lease is held."""
        return not (
            self.has_active_lifecycle_operation() or self.journal.active_locks()
        )

    def bootstrap(self) -> dict[str, Any]:
        return {
            "nodes": self.list_nodes(),
            "models": self.list_models(),
            "profiles": self.list_profiles(),
            "deployments": self.list_deployments(),
            "operations": self.list_operations(limit=50),
            "warnings": self.warnings(),
        }

    def warnings(self) -> list[str]:
        with self._mutex:
            return list(self._warnings)

    def list_nodes(self) -> list[dict[str, Any]]:
        return [self._node_resource(node) for node in self.nodes.values()]

    def list_telemetry(self) -> dict[str, Any]:
        return self.telemetry.snapshot()

    def get_node(self, node_id: str) -> dict[str, Any]:
        return self._node_resource(self._node(node_id))

    def refresh_node(self, node_id: str) -> dict[str, Any]:
        self.refresh_observations((node_id,))
        return self.get_node(node_id)

    def refresh_observations(
        self, node_ids: Iterable[str] | None = None
    ) -> dict[str, NodeObservation]:
        """Observe nodes and cache the result; a failure counts as offline."""
        selected = tuple(node_ids or self.nodes)
        observations: dict[str, NodeObservation] = {}
        for node_id in selected:
            self._node(node_id)
            try:
                observation = self.transport.observe(node_id)
            except Exception as error:
                observation = NodeObservation(
                    node_id=node_id,
                    reachable=False,
                    free_memory_bytes=0,
                    unit_state=UnitState.UNKNOWN,
                    message=safe_text(error, fallback="Node observation failed."),
                )
            with self._mutex:
                self._observations[node_id] = CachedObservation(observation, utc_now())
            observations[node_id] = observation
        return observations

    def list_models(self) -> list[dict[str, Any]]:
        return [
            model_resource(
                profile,
                [
                    node_id
                    for node_id, node in self.nodes.items()
                    if profile_matches_node(profile, node)
                ],
            )
            for profile in self.profiles.values()
        ]

    def list_profiles(self) -> list[dict[str, Any]]:
        return [profile_resource(profile) for profile in self.profiles.values()]

    def list_deployments(self) -> list[dict[str, Any]]:
        return [
            deployment_resource(record) for record in self.journal.list_deployments()
        ]

    def list_operations(self, *, limit: int = 50) -> list[dict[str, Any]]:
        return [
            self._operation_resource(record)
            for record in self.journal.list_operations()[:limit]
        ]

    def get_operation(self, operation_id: str) -> dict[str, Any]:
        return self._operation_resource(self._operation(operation_id))

    def get_logs(
        self,
        operation_id: str,
        *,
        node_id: str | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        self._require_public_id(operation_id, "operation")
        record = self._operation(operation_id)
        selected_node = node_id or (
            record.node_ids[0] if len(record.node_ids) == 1 else None
        )
        if not selected_node or selected_node not in record.node_ids:
            raise ApplicationError(
                "node_not_in_operation",
                "Select a node that belongs to the requested operation.",
                "Refresh the operation and select one of its assigned nodes.",
            )
        if cursor is not None and (not cursor.isdecimal() or len(cursor) > 10):
            raise ApplicationError(
                "invalid_log_cursor",
                "The log cursor is invalid.",
                "Refresh the operation log from its current cursor.",
            )
        deployment_id = operation_deployment_id(record)
        chunk = LogChunk((), None)
        if deployment_id:
            try:
                chunk = self.transport.logs(
                    selected_node, deployment_id, cursor=cursor, limit=100
                )
            except Exception:
                chunk = LogChunk(("Log retrieval is currently unavailable.",), None)
        return {
            "operation_id": record.id,
            "node_id": selected_node,
            "cursor": cursor or "0",
            "next_cursor": chunk.next_cursor,
            "logs": [
                {"timestamp": utc_now(), "level": "info", "message": safe_text(line)}
                for line in chunk.lines
            ],
        }

    def submit_load(
        self, body: Mapping[str, Any], *, idempotency_key: str
    ) -> dict[str, Any]:
        require_idempotency_key(idempotency_key)
        self._require_body_keys(body, {"profile_id", "node_ids", "confirmation"})
        profile_id = body.get("profile_id")
        node_ids = body.get("node_ids")
        if not isinstance(profile_id, str) or not profile_id:
            raise ApplicationError(
                "invalid_request",
                "A reviewed profile_id is required.",
                "Choose a profile from the controller catalog.",
            )
        if (
            not isinstance(node_ids, list)
            or not node_ids
            or not all(isinstance(item, str) and item for item in node_ids)
        ):
            raise ApplicationError(
                "invalid_request",
                "A non-empty node_ids array is required.",
                "Choose one or more configured nodes for the reviewed profile.",
            )
        if len(node_ids) > len(self.nodes):
            raise ApplicationError(
                "invalid_request",
                "The requested placement contains too many nodes.",
                "Choose only configured nodes.",
            )
        profile = self._profile(profile_id, "The requested profile is not registered.")
        spec = self._project(
            profile, tuple(self._node(node_id) for node_id in node_ids)
        )
        return self._submit(
            lambda: self.orchestrator.submit_load(
                spec, idempotency_key=idempotency_key
            ),
            self.orchestrator.run,
        )

    def submit_unload(
        self, deployment_id: str, *, idempotency_key: str
    ) -> dict[str, Any]:
        require_idempotency_key(idempotency_key)
        self._require_public_id(deployment_id, "deployment")
        # The orchestrator refuses this with a KeyError, which ``_submit`` does
        # not translate.
        if self.journal.get_deployment(deployment_id) is None:
            raise ApplicationError(
                "deployment_not_found",
                "The requested deployment does not exist.",
                "Refresh deployments and choose an existing deployment.",
                status=404,
            )
        return self._submit(
            lambda: self.orchestrator.submit_unload(
                deployment_id, idempotency_key=idempotency_key
            ),
            self.orchestrator.run,
        )

    def submit_recover(
        self, body: Mapping[str, Any], *, idempotency_key: str
    ) -> dict[str, Any]:
        """Queue the baseline recovery of a shared-vLLM profile's placement."""
        require_idempotency_key(idempotency_key)
        self._require_body_keys(body, {"profile_id", "confirmation"})
        profile_id = body.get("profile_id")
        if not isinstance(profile_id, str) or not profile_id:
            raise ApplicationError(
                "invalid_request",
                "A reviewed profile_id is required for recovery.",
                "Choose the reviewed profile whose placement should be reset.",
            )
        profile = self._profile(
            profile_id, "The requested recovery profile is not registered."
        )
        if profile.deployment_mode is not DeploymentMode.SHARED_VLLM:
            raise ApplicationError(
                "recovery_not_supported",
                "Baseline recovery is currently available only for reviewed "
                "shared-vLLM placements.",
                "Use ordinary unload for a managed single-node deployment.",
                status=409,
            )
        allowed = profile.node_selector.allowed_node_ids
        spec = self._project(
            profile,
            tuple(
                node
                for node in self.nodes.values()
                if not allowed or node.node_id in allowed
            ),
        )
        return self._submit(
            lambda: self.orchestrator.submit_recover(
                spec, idempotency_key=idempotency_key
            ),
            self.orchestrator.run,
        )

    def submit_reconcile(self, *, idempotency_key: str) -> dict[str, Any]:
        """Queue a read-only reconciliation of every configured node."""
        require_idempotency_key(idempotency_key)
        return self._submit(
            lambda: self.journal.create_or_get_operation(
                action=OperationAction.RECONCILE,
                idempotency_key=idempotency_key,
                request={},
                node_ids=tuple(self.nodes),
            ),
            self._run_reconcile,
        )

    def submit_update(
        self,
        body: Mapping[str, Any],
        *,
        idempotency_key: str,
        requester: str | None = None,
    ) -> dict[str, Any]:
        """Queue a system update of every configured node."""
        require_idempotency_key(idempotency_key)
        self._require_body_keys(body, {"confirmation"})
        if self.update_engine is None:
            raise ApplicationError(
                "updates_unavailable",
                "System updates are not available in this controller mode.",
                "Run the controller in live or fake mode with configured nodes.",
                status=409,
            )
        for record in self.journal.list_operations(
            states=[OperationState.QUEUED, OperationState.RUNNING]
        ):
            if (
                record.action is OperationAction.UPDATE
                and record.idempotency_key != idempotency_key
            ):
                raise ApplicationError(
                    "update_in_progress",
                    "A cluster update is already queued or running.",
                    "Wait for it to finish.",
                    status=409,
                    operation_id=record.id,
                )
        with self._mutex:
            # Refuse before journaling: a cancelled record would use up the key
            # of a scheduled slot.
            if self._closed:
                raise ApplicationError(
                    "controller_shutting_down",
                    "The local controller is shutting down.",
                    "Retry after it restarts.",
                    status=503,
                    retryable=True,
                )
        return self._submit(
            lambda: self.journal.create_or_get_operation(
                action=OperationAction.UPDATE,
                idempotency_key=idempotency_key,
                request={"node_ids": list(self.nodes)},
                node_ids=tuple(self.nodes),
                requester=requester,
            ),
            self.update_engine.run,
        )

    def submit_report(
        self,
        action: OperationAction,
        deployment_id: str,
        after_operation_id: str,
        evidence: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Queue the watchdog's crash or quality report on a deployment.

        ``after_operation_id`` last left the deployment in its current state;
        the idempotency key counts the earlier reports after it.
        """
        record = self.journal.get_deployment(deployment_id)
        assert record is not None
        earlier = sum(
            1
            for other in self.journal.list_operations()
            if other.action is action
            and other.request.get("after_operation_id") == after_operation_id
        )
        return self._submit(
            lambda: self.journal.create_or_get_operation(
                action=action,
                idempotency_key=watchdog_key(
                    after_operation_id, f"{action.value}:{earlier + 1}"
                ),
                request={
                    "deployment_id": deployment_id,
                    "after_operation_id": after_operation_id,
                    **evidence,
                },
                node_ids=record.node_ids,
                requester=WATCHDOG,
            ),
            self.crash_reporter.run,
        )

    def submit_recovery(
        self, report_id: str, proceed: Callable[[], bool]
    ) -> dict[str, Any]:
        """Queue the recovery attempt a crash or quality report scheduled.

        One worker run recovers the baseline, unless the recovery is refused by
        then. Only if that succeeds and ``proceed()`` still holds, it loads the
        same profile on the same nodes.
        """
        report = self._operation(report_id)
        record = self.journal.get_deployment(str(report.request["deployment_id"]))
        assert record is not None
        spec = self._project(
            self.profiles[record.profile_id],
            tuple(self.nodes[node_id] for node_id in record.node_ids),
        )
        return self._submit(
            lambda: self.orchestrator.submit_recover(
                spec,
                idempotency_key=watchdog_key(report_id, "recover"),
                requester=WATCHDOG,
            ),
            lambda recover_id: self._run_recovery(recover_id, spec, report, proceed),
        )

    def _run_recovery(
        self,
        recover_id: str,
        spec: DeploymentSpec,
        report: OperationRecord,
        proceed: Callable[[], bool],
    ) -> None:
        if refusal := self._recovery_refusal(spec, report, proceed):
            self._finish_cancelled(
                recover_id, "recovery_not_started", f"{refusal} Nothing was stopped."
            )
            return
        recovered = self.orchestrator.run(recover_id)
        if (
            recovered.state is not OperationState.SUCCEEDED
            or self._closed
            or not proceed()
        ):
            return
        load, created = self.orchestrator.submit_load(
            spec, idempotency_key=watchdog_key(report.id, "load"), requester=WATCHDOG
        )
        if created:
            self._run_to_an_end(load.id, self.orchestrator.run)

    def _recovery_refusal(
        self,
        spec: DeploymentSpec,
        report: OperationRecord,
        proceed: Callable[[], bool],
    ) -> str | None:
        """Observe the nodes again and say why the recovery must not start, if so."""
        record = self.journal.get_deployment(spec.deployment_id)
        assert record is not None
        observations = self.refresh_observations(spec.node_ids)
        if record.owning_operation_id != report.id:
            return "Another operation changed the deployment after its report."
        if self._closed:
            return "The controller is shutting down."
        if not proceed():
            return "The watchdog is paused."
        if report.action is OperationAction.CRASH_REPORT and not crash_proven(
            spec.deployment_id, observations
        ):
            return "The nodes no longer show a crash the watchdog may recover."
        if report.action is OperationAction.QUALITY_REPORT and not only_own_workload(
            spec.deployment_id, observations
        ):
            return (
                "A node is unreachable or runs a workload the controller cannot "
                "prove is this deployment's."
            )
        return None

    def cancel_operation(
        self, operation_id: str, *, idempotency_key: str
    ) -> dict[str, Any]:
        require_idempotency_key(idempotency_key)
        self._require_public_id(operation_id, "operation")
        self._operation(operation_id)
        record = self._finish_cancelled(
            operation_id,
            "operation_cancelled",
            "Operation cancelled before any remote lifecycle work started.",
        )
        if not record.state.terminal:
            raise ApplicationError(
                "operation_not_cancellable",
                "This operation has already started and cannot be safely cancelled.",
                "Wait for it to finish, then inspect its journal events or reconcile "
                "the affected nodes.",
                status=409,
                operation_id=record.id,
            )
        return self._operation_resource(record)

    def _profile(self, profile_id: str, missing_message: str) -> ModelProfile:
        try:
            return self.profiles[profile_id]
        except KeyError as error:
            raise ApplicationError(
                "profile_not_found",
                missing_message,
                "Refresh profiles and choose a reviewed entry.",
                status=404,
            ) from error

    def _project(
        self, profile: ModelProfile, nodes: Sequence[NodeConfig]
    ) -> DeploymentSpec:
        if profile.deployment_mode is DeploymentMode.SHARED_VLLM:
            deployment_id = "dep-" + profile.profile_id
        else:
            deployment_id = "dep-" + uuid.uuid4().hex
        try:
            return project_deployment(profile, nodes, deployment_id=deployment_id)
        except ProjectionError as error:
            raise ApplicationError(
                error.code, error.message, error.remediation
            ) from error

    def _submit(
        self,
        create: Callable[[], tuple[OperationRecord, bool]],
        runner: OperationRunner,
    ) -> dict[str, Any]:
        """Journal an operation with ``create`` and queue ``runner`` for it.

        A replay of a known idempotency key only reports the operation's state.
        """
        try:
            operation, created = create()
        except ValueError as error:
            raise ApplicationError(
                "idempotency_conflict",
                "This idempotency key was already used for a different operation.",
                "Retry the original request with the existing key, or use a new key "
                "for a new action.",
                status=409,
            ) from error
        if created and not self._schedule(operation.id, runner):
            # Never leave work queued that no worker will run.
            self._finish_cancelled(
                operation.id,
                "queued_operation_interrupted",
                "The controller was shutting down, so nothing started.",
            )
            raise ApplicationError(
                "controller_shutting_down",
                "The local controller is shutting down and cannot accept a new "
                "operation.",
                "Wait for the controller to restart, then retry with a new "
                "idempotency key.",
                status=503,
                retryable=True,
                operation_id=operation.id,
            )
        return self.get_operation(operation.id)

    def _schedule(self, operation_id: str, runner: OperationRunner) -> bool:
        """Hand an operation to the worker, unless the application is closed."""
        with self._mutex:
            if self._closed:
                return False
            self._workers.submit(self._run_scheduled, operation_id, runner)
            self._scheduled_runs += 1
            return True

    def _run_scheduled(self, operation_id: str, runner: OperationRunner) -> None:
        if self._closed:
            # Still queued; ``close`` cancels it.
            return
        try:
            self._run_to_an_end(operation_id, runner)
        finally:
            try:
                record = self.journal.get_operation(operation_id)
                if record is not None:
                    self.refresh_observations(self._affected_node_ids(record))
            finally:
                with self._mutex:
                    self._scheduled_runs -= 1

    def _run_to_an_end(self, operation_id: str, runner: OperationRunner) -> None:
        """Run an operation, and end it here if its runner breaks off."""
        try:
            runner(operation_id)
        except Exception:
            # The worker's future is discarded, so only the journal can tell.
            self._fail_unfinished(
                operation_id,
                "application_worker_failed",
                "The local operation worker stopped unexpectedly.",
                "Inspect the operation journal and run reconciliation before another "
                "mutation.",
            )

    def _finish_cancelled(
        self, operation_id: str, code: str, message: str
    ) -> OperationRecord:
        """Cancel an operation that no worker has claimed; return any other as it is."""
        return self.journal.cancel_queued(operation_id, code=code, message=message)

    def _cancel_waiting(self, message: str) -> None:
        """Cancel the queued operations that no worker will run any more."""
        for queued in self.journal.list_operations(states=[OperationState.QUEUED]):
            if queued.action not in RECIPE_ACTIONS:
                self._finish_cancelled(
                    queued.id, "queued_operation_interrupted", message
                )

    def _fail_unfinished(
        self, operation_id: str, code: str, message: str, remediation: str
    ) -> None:
        """End an operation whose runner broke off, unless it has already ended.

        It needs attention if it may have changed a node.
        """
        record = self.journal.get_operation(operation_id)
        if record is not None and record.state is OperationState.QUEUED:
            # Only a running operation may fail.
            record, _ = self.journal.claim_operation(operation_id)
        if record is None or record.state.terminal:
            return
        may_have_changed_nodes = (
            record.action in _NODE_CHANGING_ACTIONS
            and record.phase not in _PHASES_BEFORE_A_CHANGE
        )
        self.journal.finish(
            operation_id,
            state=OperationState.NEEDS_ATTENTION
            if may_have_changed_nodes
            else OperationState.FAILED,
            code=code,
            message=message,
            error_code=code,
            remediation=remediation,
        )

    def _affected_node_ids(self, record: OperationRecord) -> tuple[str, ...]:
        """Requested nodes plus configured nodes a switch stopped outside them."""
        node_ids = list(record.node_ids)
        placement = record.previous_placement or {}
        observed = placement.get("observed_node_ids")
        if isinstance(observed, list):
            node_ids.extend(
                node_id
                for node_id in observed
                if isinstance(node_id, str)
                and node_id in self.nodes
                and node_id not in node_ids
            )
        return tuple(node_ids)

    def _run_reconcile(self, operation_id: str) -> None:
        operation, claimed = self.journal.claim_operation(operation_id)
        if not claimed:
            return
        try:
            self.journal.advance(
                operation_id,
                phase=OperationPhase.LOCKING,
                code="reconcile_preparing",
                message="Preparing a read-only observation pass.",
            )
            self.journal.advance(
                operation_id,
                phase=OperationPhase.REFRESHING,
                code="reconcile_refreshing",
                message="Refreshing configured node observations.",
            )
            self.refresh_observations(operation.node_ids)
            self.journal.advance(
                operation_id,
                phase=OperationPhase.RECONCILING,
                code="reconcile_started",
                message="Reconciling persisted deployments against fresh observations.",
            )
            report = self.reconciler.reconcile(
                operation.node_ids, own_operation_id=operation_id
            )
            self.journal.finish(
                operation_id,
                state=OperationState.SUCCEEDED,
                code="reconcile_succeeded",
                message="Observation reconciliation completed.",
                result={
                    "ready_deployments": list(report.ready_deployments),
                    "stopped_deployments": list(report.stopped_deployments),
                    "uncertain_deployments": list(report.uncertain_deployments),
                    "unmanaged_nodes": list(report.unmanaged_nodes),
                },
            )
        except Exception:
            self._fail_unfinished(
                operation_id,
                "reconcile_failed",
                "Reconciliation could not complete.",
                "Inspect node observations and retry the read-only refresh.",
            )

    def _startup_reconcile(self) -> None:
        try:
            self.reconciler.reconcile(tuple(self.nodes))
            self._cancel_waiting(
                "Controller restart cancelled work that had not started."
            )
            self.refresh_observations()
        except Exception:
            with self._mutex:
                self._warnings.append(
                    "Startup reconciliation could not complete. Refresh node "
                    "observations before a mutation."
                )

    def _node_resource(self, node: NodeConfig) -> dict[str, Any]:
        with self._mutex:
            cached = self._observations.get(node.node_id)
        observation = (
            cached.observation
            if cached
            else NodeObservation(node.node_id, False, 0, message="Not observed yet.")
        )
        deployment = self._deployment_for_node(node.node_id, observation.deployment_id)
        return node_resource(
            node,
            observation,
            observed_at=cached.observed_at if cached else None,
            deployment=deployment,
            endpoint=(
                deployment.endpoint if deployment else self._configured_endpoint(node)
            ),
            active_profile=self._active_profile(deployment, observation.active_alias),
        )

    def _operation_resource(self, record: OperationRecord) -> dict[str, Any]:
        return operation_resource(record, self.journal.events(record.id))

    def _operation(self, operation_id: str) -> OperationRecord:
        record = self.journal.get_operation(operation_id)
        if record is None:
            raise ApplicationError(
                "operation_not_found",
                "The requested operation does not exist.",
                "Refresh operation history and choose an existing operation.",
                status=404,
            )
        return record

    def _node(self, node_id: str) -> NodeConfig:
        self._require_public_id(node_id, "node")
        try:
            return self.nodes[node_id]
        except KeyError as error:
            raise ApplicationError(
                "node_not_found",
                "The requested node is not configured.",
                "Refresh nodes and choose a configured node.",
                status=404,
            ) from error

    def _deployment_for_node(
        self, node_id: str, deployment_id: str | None
    ) -> DeploymentRecord | None:
        if deployment_id:
            record = self.journal.get_deployment(deployment_id)
            if (
                record is not None
                and node_id in record.node_ids
                and record.observed_state != "stopped"
            ):
                return record
        return None

    def _active_profile(
        self, deployment: DeploymentRecord | None, active_alias: str | None
    ) -> ModelProfile | None:
        """The deployment's profile, else the one profile serving ``active_alias``."""
        profile = self.profiles.get(deployment.profile_id) if deployment else None
        if profile is None and active_alias:
            matches = [
                candidate
                for candidate in self.profiles.values()
                if candidate.api_alias == active_alias
            ]
            profile = matches[0] if len(matches) == 1 else None
        return profile

    def _configured_endpoint(self, node: NodeConfig) -> str | None:
        """The endpoint of the first profile that admits the node, independent first."""
        profiles = sorted(
            self.profiles.values(),
            key=lambda item: item.deployment_mode is not DeploymentMode.INDEPENDENT,
        )
        for profile in profiles:
            if profile_matches_node(profile, node):
                return endpoint_url(profile, node)
        return None

    @staticmethod
    def _require_body_keys(body: Mapping[str, Any], allowed: set[str]) -> None:
        if set(body) - allowed:
            raise ApplicationError(
                "invalid_request",
                "The request contains unsupported fields.",
                "Submit only reviewed profile and configured node identifiers.",
            )

    @staticmethod
    def _require_public_id(value: str, kind: str) -> None:
        if not PUBLIC_ID_RE.fullmatch(value):
            raise ApplicationError(
                f"invalid_{kind}_id",
                f"The {kind} identifier is invalid.",
                f"Choose a {kind} from the controller resources.",
            )
