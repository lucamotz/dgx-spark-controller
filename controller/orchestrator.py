# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Load, unload, recover and maintenance restarts as journaled transactions.

The orchestrator has no SSH, shell or HTTP knowledge. It drives a
``NodeTransport`` in a fixed order: preflight every node, stop the conflicting
deployments and prove their release on every node they use, start workers before
the head, prove readiness, then run the optional completion canary. Until then a
failure after a change stops the partial new deployment and restores the previous
one.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, suppress
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

from controller.leases import OperationLeases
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
from controller.persistence import OperationJournal
from controller.resources import redacted_traceback, unread_node_message
from controller.transport.base import CommandResult, NodeObservation, NodeTransport
from controller.verification import (
    CompletionCanaryFailed,
    PlacementVerifier,
    PreflightFailed,
    VerificationFailed,
    require_canary_request,
)

logger = logging.getLogger(__name__)

# The code and message of a journal event.
_Event = tuple[str, str]


class OwnershipConflict(OperationError):
    """A process whose controller ownership is uncertain is never stopped."""


class _Rank(NamedTuple):
    """One node's part of a deployment."""

    spec: DeploymentSpec
    assignment: NodeAssignment


class MaintenanceStopUndone(OperationError):
    """A maintenance stop failed, and every deployment serves again."""


@dataclass
class _Progress:
    """Remote changes an operation has made, which decide its failure handling."""

    mutated: bool = False
    # The new deployment is ready, so only its record can still fail.
    proven: bool = False
    started: list[_Rank] = field(default_factory=list)
    replaced: list[DeploymentSpec] = field(default_factory=list)
    # Ranks of the replaced deployments that no answer confirmed as stopped.
    unstopped: list[_Rank] = field(default_factory=list)
    # The one of them whose stop was tried, so it may still take effect.
    failed_stop: _Rank | None = None


class OperationOrchestrator:
    """Run durable deployment operations against a transport.

    ``submit_*`` only journals work; ``run`` claims and executes it exactly once,
    synchronously, on the caller's thread.
    """

    def __init__(
        self,
        journal: OperationJournal,
        transport: NodeTransport,
        *,
        poll_interval_seconds: float = 0.05,
        sleeper: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.journal = journal
        self.transport = transport
        self._leases = OperationLeases(journal)
        self._verifier = PlacementVerifier(
            journal,
            transport,
            self._leases,
            poll_interval_seconds=poll_interval_seconds,
            sleeper=sleeper,
            monotonic=monotonic,
        )

    def submit_load(
        self,
        spec: DeploymentSpec,
        *,
        idempotency_key: str,
        requester: str | None = None,
    ) -> tuple[OperationRecord, bool]:
        """Journal a load or switch request."""
        return self.journal.create_or_get_operation(
            action=OperationAction.LOAD,
            idempotency_key=idempotency_key,
            request={"deployment": spec.to_dict()},
            node_ids=spec.node_ids,
            requester=requester,
        )

    def submit_unload(
        self, deployment_id: str, *, idempotency_key: str, requester: str | None = None
    ) -> tuple[OperationRecord, bool]:
        """Journal a request to unload one known deployment."""
        deployment = self.journal.get_deployment(deployment_id)
        if deployment is None:
            raise KeyError(f"unknown deployment {deployment_id}")
        return self.journal.create_or_get_operation(
            action=OperationAction.UNLOAD,
            idempotency_key=idempotency_key,
            request={"deployment_id": deployment_id},
            node_ids=deployment.node_ids,
            requester=requester,
        )

    def submit_recover(
        self,
        spec: DeploymentSpec,
        *,
        idempotency_key: str,
        requester: str | None = None,
    ) -> tuple[OperationRecord, bool]:
        """Journal a request to reset a reviewed placement to its idle baseline."""
        return self.journal.create_or_get_operation(
            action=OperationAction.RECOVER,
            idempotency_key=idempotency_key,
            request={"deployment": spec.to_dict()},
            node_ids=spec.node_ids,
            requester=requester,
        )

    def run(self, operation_id: str) -> OperationRecord:
        """Execute a queued operation; return any other one unchanged."""
        operation, claimed = self.journal.claim_operation(operation_id)
        if not claimed:
            return operation
        progress = _Progress()
        try:
            if operation.action == OperationAction.LOAD:
                return self._run_load(
                    operation.id,
                    DeploymentSpec.from_dict(operation.request["deployment"]),
                    progress,
                )
            if operation.action == OperationAction.UNLOAD:
                return self._run_unload(
                    operation.id, str(operation.request["deployment_id"]), progress
                )
            if operation.action == OperationAction.RECOVER:
                return self._run_recover(
                    operation.id,
                    DeploymentSpec.from_dict(operation.request["deployment"]),
                    progress,
                )
            raise OperationError(
                "unsupported_action", f"Cannot execute action {operation.action.value}."
            )
        except Exception as error:
            # Last resort: a claimed operation must never stay running or hide a
            # change whose cleanup could not be journaled.
            return self.journal.finish_with_error(
                operation.id,
                _as_operation_error(error),
                needs_attention=progress.mutated,
            )

    def preflight(self, spec: DeploymentSpec) -> list[Mapping[str, str]]:
        """Every failed read-only preflight check of a placement."""
        return self._verifier.preflight(spec)

    def maintenance_leases(
        self, operation_id: str, node_ids: Sequence[str], message: str
    ) -> AbstractContextManager[None]:
        """Hold the cluster lease and the given nodes' leases for maintenance.

        No load, unload or recovery can interleave until the context ends.
        """
        return self._leases.hold(operation_id, node_ids, message)

    def heartbeat(self, operation_id: str) -> None:
        """Renew the operation's leases during a long step."""
        self._leases.renew(operation_id)

    def note(
        self,
        operation_id: str,
        code: str,
        message: str,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        """Journal an event at the operation's current phase."""
        self.journal.advance(operation_id, code=code, message=message, details=details)

    def stop_for_maintenance(
        self, operation_id: str, records: Sequence[DeploymentRecord]
    ) -> None:
        """Drain and stop deployments, then prove their release on every node.

        They stay desired ``ready``, so an interruption before their restore
        leaves the drift visible. If a stop fails, all of them are restored.
        ``MaintenanceStopUndone`` says that they serve as before.
        """
        specs = [DeploymentSpec.from_dict(record.spec) for record in records]
        progress = _Progress(replaced=specs)
        ranks = _ranks_of(specs)
        if not ranks:
            return
        try:
            self.journal.advance(
                operation_id,
                phase=OperationPhase.DRAINING,
                code="draining_for_maintenance",
                message="Draining the serving deployments before maintenance.",
            )
            self._drain_ranks(ranks, "Resolve the drain failure before maintenance.")
            self.journal.advance(
                operation_id,
                phase=OperationPhase.STOPPING_CONFLICTS,
                code="stopping_for_maintenance",
                message="Stopping serving roles before worker roles.",
            )
            self._stop_ranks(operation_id, ranks, progress)
            self.journal.advance(
                operation_id,
                phase=OperationPhase.VERIFYING_STOPPED,
                code="verifying_maintenance_stop",
                message="Verifying endpoint closure, alias removal, and memory "
                "recovery.",
            )
            for spec in specs:
                self._verifier.wait_released(operation_id, spec)
            for spec in specs:
                self._save_deployment(
                    operation_id, spec, desired="ready", observed="stopped"
                )
        except Exception as error:
            failure = _as_operation_error(error)
            if not progress.mutated:
                raise MaintenanceStopUndone(
                    failure.code,
                    f"{_sentences([failure.message])} Nothing was stopped.",
                    failure.remediation,
                ) from None
            problems, _ = self._roll_back(
                operation_id, progress, "Restoring the deployments after a failed stop."
            )
            if problems:
                raise OperationError(
                    failure.code,
                    f"{_sentences([failure.message])} The deployments could not be "
                    f"restored: {_sentences(problems)}",
                    failure.remediation,
                ) from None
            raise MaintenanceStopUndone(
                failure.code,
                f"{_sentences([failure.message])} The deployments serve again.",
                failure.remediation,
            ) from None

    def restore_after_maintenance(
        self, operation_id: str, specs: Sequence[DeploymentSpec]
    ) -> list[dict[str, Any]]:
        """Preflight, start and prove the deployments a maintenance stopped.

        A deployment that fails is stopped on every started rank before the error
        is raised. An unexpected error, such as a failed journal write, says
        nothing about the model: the ranks keep running and are recorded
        ``unknown``. Either way the deployments stay desired ``ready``.

        Returns the evidence of each completion canary that ran.
        """
        if not specs:
            return []
        self.note(
            operation_id,
            "restore_preflight_started",
            "Running the restored profiles' preflight checks.",
        )
        try:
            self._require_preflight(specs)
        except PreflightFailed:
            # One lost SSH answer must not leave the deployments down.
            self._require_preflight(specs)
        placements = [(spec, require_canary_request(spec)) for spec in specs]
        started: list[_Rank] = []
        try:
            for spec in specs:
                self._save_deployment(
                    operation_id, spec, desired="ready", observed="starting"
                )
            self._start_ranks(
                operation_id,
                _ranks_of(specs),
                started,
                worker_event=("restoring_workers", "Restoring worker roles."),
                serving_event=(
                    "restoring_serving_roles",
                    "Restoring serving head/single roles.",
                ),
                remediation="Inspect the runtime recipe and node logs. The node "
                "update may have changed the runtime.",
                again=True,
            )
            evidence = self._verifier.prove_ready(operation_id, placements)
            for spec in specs:
                self._save_deployment(
                    operation_id, spec, desired="ready", observed="ready"
                )
        except OperationError as error:
            raise self._undo_restore(operation_id, specs, started, error) from None
        except Exception:
            for spec in specs:
                self._save_deployment(
                    operation_id, spec, desired="ready", observed="unknown"
                )
            raise
        return [
            {"deployment_id": deployment_id, **canary}
            for deployment_id, canary in evidence.items()
        ]

    def _undo_restore(
        self,
        operation_id: str,
        specs: Sequence[DeploymentSpec],
        started: Sequence[_Rank],
        error: OperationError,
    ) -> OperationError:
        """Stop every rank a failed restore started; describe what is left."""
        problems: list[str] = []
        if started:
            self.journal.advance(
                operation_id,
                phase=OperationPhase.ROLLING_BACK,
                code="restore_cleanup_started",
                message="Stopping the ranks the failed restore started.",
            )
        self._stop_started_ranks(operation_id, started, problems)
        for spec in specs:
            self._save_deployment(
                operation_id,
                spec,
                desired="ready",
                observed="unknown" if problems else "stopped",
            )
        if not problems:
            return error
        return OperationError(
            error.code,
            f"{error.message} Cleanup could not be proven: {_sentences(problems)}",
            error.remediation,
        )

    def _run_load(
        self, operation_id: str, spec: DeploymentSpec, progress: _Progress
    ) -> OperationRecord:
        with self._leases.hold(
            operation_id, spec.node_ids, "Acquiring placement leases."
        ):
            try:
                return self._load(operation_id, spec, progress)
            except Exception as error:
                failure = _as_operation_error(error)
                if progress.proven:
                    self._save_deployment(
                        operation_id, spec, desired="ready", observed="ready"
                    )
                    return self.journal.finish_with_error(
                        operation_id, failure, needs_attention=True
                    )
                if progress.mutated:
                    return self._rollback_load(operation_id, spec, progress, failure)
                return self.journal.finish_with_error(operation_id, failure)

    def _load(
        self, operation_id: str, spec: DeploymentSpec, progress: _Progress
    ) -> OperationRecord:
        observations = self._observe_load_scope(operation_id, spec)
        self.journal.advance(
            operation_id,
            phase=OperationPhase.PREFLIGHTING,
            code="preflight_started",
            message="Running all read-only preflight checks.",
        )
        self._require_preflight([spec])
        canary = require_canary_request(spec)

        if all(
            observations[assignment.node_id].ready_for_assignment(assignment, spec)
            for assignment in spec.assignments
        ):
            self.journal.advance(
                operation_id,
                phase=OperationPhase.COMMITTING,
                code="placement_already_ready",
                message="Requested deployment is already ready.",
            )
            return self._commit_proven_state(
                operation_id,
                spec,
                "ready",
                message="Load request is already satisfied by observed state.",
                result={"already_ready": True},
            )

        conflicts = self._find_conflicts(spec, observations)
        self._journal_rollback_snapshot(operation_id, spec, observations, conflicts)
        progress.replaced = [
            DeploymentSpec.from_dict(record.spec) for record in conflicts
        ]
        self._stop_replaced(operation_id, progress)
        self._verify_released_before_start(operation_id, spec, progress.replaced)
        self._record_handover(operation_id, spec, progress.replaced)
        progress.mutated = True
        self._start_ranks(
            operation_id,
            _ranks_of([spec]),
            progress.started,
            worker_event=("starting_workers", "Starting worker roles."),
            serving_event=(
                "starting_serving_roles",
                "Starting serving head/single roles.",
            ),
            remediation="Inspect the allowlisted runtime recipe and node logs before "
            "retrying.",
        )
        evidence = self._verifier.prove_ready(operation_id, [(spec, canary)])
        progress.proven = True
        result: dict[str, Any] = {"expected_alias": spec.expected_alias}
        if spec.deployment_id in evidence:
            result["completion_canary"] = evidence[spec.deployment_id]
        try:
            return self._commit_load(operation_id, spec, result)
        except Exception as error:
            logger.warning(
                "commit of a load failed, trying once more:\n%s",
                redacted_traceback(error),
            )
            return self._commit_load(operation_id, spec, result)

    def _commit_load(
        self, operation_id: str, spec: DeploymentSpec, result: Mapping[str, Any]
    ) -> OperationRecord:
        self.journal.advance(
            operation_id,
            phase=OperationPhase.COMMITTING,
            code="committing_deployment",
            message="Persisting ready deployment state.",
        )
        return self._commit_proven_state(
            operation_id,
            spec,
            "ready",
            message="Deployment is ready with the expected model alias.",
            result=result,
        )

    def _observe_load_scope(
        self, operation_id: str, spec: DeploymentSpec
    ) -> dict[str, NodeObservation]:
        """Observe the placement plus every node a replaced deployment uses."""
        self.journal.advance(
            operation_id,
            phase=OperationPhase.REFRESHING,
            code="refreshing_nodes",
            message="Refreshing selected node facts.",
        )
        observations = self._observe_reachable(spec.node_ids)
        # A deployment cannot keep running on part of its placement, so a switch
        # replaces it on every node it uses. Lease and observe those nodes
        # before deciding.
        extra_node_ids = self._replaced_nodes_outside(spec, observations)
        if extra_node_ids:
            self.journal.advance(
                operation_id,
                phase=OperationPhase.REFRESHING,
                code="extending_switch_scope",
                message="The replaced deployment also uses "
                f"{', '.join(extra_node_ids)}. Acquiring leases on those "
                "nodes and refreshing them.",
            )
            self._leases.extend(operation_id, extra_node_ids)
            observations.update(self._observe_nodes_outside(extra_node_ids))
            _require_reachable(observations)
        return observations

    def _replaced_nodes_outside(
        self, spec: DeploymentSpec, observations: Mapping[str, NodeObservation]
    ) -> tuple[str, ...]:
        """Nodes outside the placement used by a deployment the load may replace."""
        used: set[str] = set()
        for observation in observations.values():
            if not (observation.managed and observation.deployment_id):
                continue
            record = self.journal.get_deployment(observation.deployment_id)
            if record is not None:
                used.update(record.node_ids)
        return tuple(sorted(used.difference(spec.node_ids)))

    def _observe_nodes_outside(
        self, node_ids: Sequence[str]
    ) -> dict[str, NodeObservation]:
        observations: dict[str, NodeObservation] = {}
        for node_id in node_ids:
            try:
                observations[node_id] = self.transport.observe(node_id)
            except KeyError as error:
                raise OwnershipConflict(
                    "partial_cluster_conflict",
                    f"The replaced deployment also uses node {node_id}, which is "
                    "not configured, so it cannot be stopped on every node.",
                    "Restore the node configuration, or recover the deployment "
                    "deliberately, before switching.",
                ) from error
        return observations

    def _journal_rollback_snapshot(
        self,
        operation_id: str,
        spec: DeploymentSpec,
        observations: Mapping[str, NodeObservation],
        conflicts: Sequence[DeploymentRecord],
    ) -> None:
        self.journal.advance(
            operation_id,
            phase=OperationPhase.SNAPSHOTTING,
            code="snapshotting_prior_placement",
            message="Recording prior placement for rollback.",
        )
        self.journal.record_previous_placement(
            operation_id,
            {
                "deployments": [record.to_dict() for record in conflicts],
                "observed_node_ids": list(observations),
                "extra_node_ids": [
                    node_id for node_id in observations if node_id not in spec.node_ids
                ],
            },
        )

    def _find_conflicts(
        self, spec: DeploymentSpec, observations: Mapping[str, NodeObservation]
    ) -> list[DeploymentRecord]:
        """The managed deployments a load replaces.

        An unmanaged or unknown process refuses the switch. So does another
        deployment on a node outside the placement.
        """
        replaced: dict[str, DeploymentRecord] = {}
        for node_id in spec.node_ids:
            record = self._managed_owner(node_id, observations[node_id])
            if record is not None:
                replaced[record.id] = record
        for node_id, observation in observations.items():
            if node_id in spec.node_ids:
                continue
            record = self._managed_owner(node_id, observation)
            if record is not None and record.id not in replaced:
                raise OwnershipConflict(
                    "partial_cluster_conflict",
                    f"Node {node_id} is outside the requested placement and is "
                    f"owned by deployment {record.id!r}, not by a deployment this "
                    "switch replaces.",
                    "Reconcile the controller journal, then unload that deployment "
                    "before retrying.",
                )
        return list(replaced.values())

    def _managed_owner(
        self, node_id: str, observation: NodeObservation
    ) -> DeploymentRecord | None:
        """The known managed deployment on a node; anything else is refused."""
        if not observation.shows_workload:
            return None
        deployment_id = observation.deployment_id
        if not deployment_id or not observation.managed:
            raise OwnershipConflict(
                "unmanaged_conflict",
                f"Node {node_id} has a process or endpoint that is not proven "
                "controller-managed.",
                "Do not stop it automatically. Reconcile or use the documented "
                "migration procedure.",
            )
        record = self.journal.get_deployment(deployment_id)
        if record is None:
            raise OwnershipConflict(
                "unknown_managed_conflict",
                f"Node {node_id} reports unknown managed deployment {deployment_id!r}.",
                "Reconcile the controller journal before attempting a switch.",
            )
        return record

    def _stop_replaced(self, operation_id: str, progress: _Progress) -> None:
        """Drain, then stop every rank of each replaced deployment."""
        ranks = _ranks_of(progress.replaced)
        if not ranks:
            return
        self.journal.advance(
            operation_id,
            phase=OperationPhase.DRAINING,
            code="draining_conflicts",
            message="Draining conflicting managed deployments.",
        )
        self._drain_ranks(
            ranks, "Resolve drain failure before stopping the deployment."
        )
        node_ids = sorted({assignment.node_id for _, assignment in ranks})
        self.journal.advance(
            operation_id,
            phase=OperationPhase.STOPPING_CONFLICTS,
            code="stopping_conflicts",
            message="Stopping conflicting managed deployments on "
            f"{', '.join(node_ids)}.",
        )
        self._stop_ranks(
            operation_id,
            ranks,
            progress,
            force=False,
            remediation="Verify the named unit and stop it safely before starting "
            "another model.",
        )

    def _verify_released_before_start(
        self,
        operation_id: str,
        spec: DeploymentSpec,
        replaced: Sequence[DeploymentSpec],
    ) -> None:
        self.journal.advance(
            operation_id,
            phase=OperationPhase.VERIFYING_STOPPED,
            code="verifying_memory_release",
            message="Verifying processes, endpoints, aliases, and memory are released "
            "before start.",
        )
        self._verifier.wait_released(operation_id, spec)
        # Outside the new placement only the replaced deployment must be gone,
        # proven with the release checks its own unload would use.
        for previous in replaced:
            self._verifier.wait_released(
                operation_id,
                previous,
                [
                    node_id
                    for node_id in previous.node_ids
                    if node_id not in spec.node_ids
                ],
            )

    def _record_handover(
        self,
        operation_id: str,
        spec: DeploymentSpec,
        replaced: Sequence[DeploymentSpec],
    ) -> None:
        """Record the proven stops before the start.

        The journal then never shows two ready owners of one node. A rollback
        restores the replaced deployments to ready.
        """
        for previous in replaced:
            if previous.deployment_id != spec.deployment_id:
                self._save_deployment(
                    operation_id, previous, desired="stopped", observed="stopped"
                )
        self._save_deployment(operation_id, spec, desired="ready", observed="starting")

    def _rollback_load(
        self,
        operation_id: str,
        spec: DeploymentSpec,
        progress: _Progress,
        original_error: OperationError,
    ) -> OperationRecord:
        """Stop the partial new deployment and restore the replaced ones."""
        problems, stopped = self._roll_back(
            operation_id,
            progress,
            "Cleaning up partial deployment and restoring prior placement.",
        )
        # A load can restart its own deployment, whose record is settled above.
        if spec.deployment_id not in {item.deployment_id for item in progress.replaced}:
            self._save_deployment(
                operation_id,
                spec,
                desired="stopped",
                observed="failed" if stopped else "unknown",
            )
        evidence: dict[str, Any] = {}
        if isinstance(original_error, CompletionCanaryFailed):
            evidence["completion_canary"] = original_error.evidence
        if problems:
            return self.journal.finish_with_error(
                operation_id,
                OperationError(
                    "rollback_incomplete",
                    f"{original_error.message} Rollback could not be proven: "
                    f"{_sentences(problems)}",
                    "Do not start another deployment. Inspect every affected node and "
                    "run reconciliation.",
                ),
                needs_attention=True,
                result=evidence or None,
            )
        return self.journal.finish_with_error(
            operation_id,
            original_error,
            result={
                "deployment_id": spec.deployment_id,
                "rollback": "restored",
                **evidence,
            },
        )

    def _roll_back(
        self, operation_id: str, progress: _Progress, message: str
    ) -> tuple[list[str], bool]:
        """Stop the started ranks, then restore the replaced deployments.

        Returns every problem, and whether the started ranks are proven stopped.
        """
        problems: list[str] = []
        stopped = not progress.started
        unrestored = list(progress.replaced)
        try:
            self.journal.advance(
                operation_id,
                phase=OperationPhase.ROLLING_BACK,
                code="rollback_started",
                message=message,
            )
            self._stop_started_ranks(operation_id, progress.started, problems)
            stopped = not problems
            if progress.failed_stop is not None:
                self._await_failed_stop(operation_id, progress.failed_stop)
            for previous in progress.replaced:
                try:
                    self._restore_previous(operation_id, previous, progress.unstopped)
                except OperationError as error:
                    problems.append(error.message)
                else:
                    unrestored.remove(previous)
        except Exception as error:
            # Rollback must report any uncertainty, never hide it.
            problems.append(_as_operation_error(error).message)

        for previous in unrestored:
            self._save_deployment(
                operation_id, previous, desired="ready", observed="unknown"
            )
        return problems, stopped

    def _await_failed_stop(self, operation_id: str, rank: _Rank) -> None:
        """Give a stop whose answer was lost its own timeout to take effect.

        Until then the rank can look ready and go down a moment later.
        """
        with suppress(VerificationFailed):
            self._verifier.wait_released(
                operation_id, rank.spec, [rank.assignment.node_id]
            )

    def _restore_previous(
        self, operation_id: str, spec: DeploymentSpec, unstopped: Sequence[_Rank]
    ) -> None:
        """Start a replaced deployment again, workers first, and prove it ready.

        One that is still ready, because its stop had no effect, is left alone.
        """
        unstopped = [rank for rank in unstopped if rank.spec == spec]
        if not unstopped or not self._is_ready(spec):
            for rank in unstopped:
                # A start refuses a container that still exists. Readiness, not
                # this answer, decides whether the restart worked.
                node_id = rank.assignment.node_id
                self._stop_gracefully(spec, node_id)
                # A rank that may still run must keep the ranks it needs.
                self._verifier.wait_idle(operation_id, spec, [node_id])
            self._verifier.wait_idle(operation_id, spec, spec.node_ids)
            self._save_deployment(
                operation_id, spec, desired="ready", observed="starting"
            )
            for assignment in sorted(
                spec.assignments, key=lambda item: (not item.is_worker, item.node_id)
            ):
                _require_ok(
                    self._start(operation_id, _Rank(spec, assignment), again=True),
                    "Prior placement restoration failed. Inspect the node before "
                    "another mutation.",
                )
            self._verifier.wait_ready(operation_id, spec)
        self._save_deployment(operation_id, spec, desired="ready", observed="ready")

    def _run_unload(
        self, operation_id: str, deployment_id: str, progress: _Progress
    ) -> OperationRecord:
        deployment = self.journal.get_deployment(deployment_id)
        if deployment is None:
            raise OperationError(
                "unknown_deployment",
                f"Deployment {deployment_id!r} does not exist.",
                "Refresh deployments and retry.",
            )
        spec = DeploymentSpec.from_dict(deployment.spec)
        with self._leases.hold(
            operation_id, spec.node_ids, "Acquiring deployment leases."
        ):
            try:
                return self._unload(operation_id, spec, progress)
            except Exception as error:
                return self._finish_failed_stop(
                    operation_id, spec, progress, _as_operation_error(error)
                )

    def _unload(
        self, operation_id: str, spec: DeploymentSpec, progress: _Progress
    ) -> OperationRecord:
        self.journal.advance(
            operation_id,
            phase=OperationPhase.REFRESHING,
            code="refreshing_nodes",
            message="Refreshing deployment ownership.",
        )
        observations = self._observe_reachable(spec.node_ids)
        _require_unload_ownership(spec.deployment_id, observations)
        if all(
            observation.deployment_id is None for observation in observations.values()
        ):
            # Missing ownership is not stop evidence. Even a genuinely absent
            # runtime must pass the same release checks as a completed stop.
            self._verifier.wait_released(operation_id, spec)
            return self._commit_proven_state(
                operation_id,
                spec,
                "stopped",
                code="already_stopped",
                message="Deployment was already absent from every selected node.",
                result={"already_stopped": True},
            )

        self.journal.advance(
            operation_id,
            phase=OperationPhase.DRAINING,
            code="draining_deployment",
            message="Draining deployment before unload.",
        )
        # Every rank, owned or not: a head-script recipe stops its workers from
        # the head, also after the head container has exited.
        ranks = _ranks_of([spec])
        self._drain_ranks(ranks, "Resolve drain failure before retrying unload.")
        self.journal.advance(
            operation_id,
            phase=OperationPhase.STOPPING_CONFLICTS,
            code="stopping_deployment",
            message="Stopping serving roles before worker roles.",
        )
        self._stop_ranks(operation_id, ranks, progress)
        self.journal.advance(
            operation_id,
            phase=OperationPhase.VERIFYING_STOPPED,
            code="verifying_unload",
            message="Verifying endpoint closure, alias removal, and memory recovery.",
        )
        self._verifier.wait_released(operation_id, spec)
        self.journal.advance(
            operation_id,
            phase=OperationPhase.COMMITTING,
            code="committing_unload",
            message="Persisting stopped deployment state.",
        )
        return self._commit_proven_state(
            operation_id,
            spec,
            "stopped",
            message="Deployment is stopped and memory release is verified.",
        )

    def _run_recover(
        self, operation_id: str, spec: DeploymentSpec, progress: _Progress
    ) -> OperationRecord:
        with self._leases.hold(
            operation_id, spec.node_ids, "Acquiring recovery leases."
        ):
            try:
                return self._recover(operation_id, spec, progress)
            except Exception as error:
                return self._finish_failed_stop(
                    operation_id, spec, progress, _as_operation_error(error)
                )

    def _recover(
        self, operation_id: str, spec: DeploymentSpec, progress: _Progress
    ) -> OperationRecord:
        """Reset an exactly recognized reviewed placement to its idle baseline."""
        self.journal.advance(
            operation_id,
            phase=OperationPhase.REFRESHING,
            code="refreshing_nodes",
            message="Refreshing recovery targets.",
        )
        self._observe_reachable(spec.node_ids)
        self.journal.advance(
            operation_id,
            phase=OperationPhase.PREFLIGHTING,
            code="recovery_identity_check",
            message="Proving reviewed runtime identity on every target.",
        )
        self.journal.advance(
            operation_id,
            phase=OperationPhase.SNAPSHOTTING,
            code="recovery_scope_recorded",
            message="Recording the reviewed recovery scope.",
        )
        self.journal.record_previous_placement(
            operation_id,
            {
                "recovery_profile_id": spec.profile_id,
                "observed_node_ids": list(spec.node_ids),
            },
        )
        self.journal.advance(
            operation_id,
            phase=OperationPhase.STOPPING_CONFLICTS,
            code="recovering_baseline",
            message="Stopping only the reviewed deployment recipe.",
        )
        progress.mutated = True
        _require_ok(
            self.transport.recover(spec),
            "Inspect the reviewed recipe identity. Recovery will not stop unknown "
            "processes.",
        )
        self.journal.advance(
            operation_id,
            phase=OperationPhase.VERIFYING_STOPPED,
            code="verifying_recovery",
            message="Verifying process, endpoint, alias, memory, and swap baseline.",
        )
        self._verifier.wait_released(operation_id, spec)
        return self._commit_proven_state(
            operation_id,
            spec,
            "stopped",
            code="recovery_succeeded",
            message="Reviewed placement is stopped and the node baseline is verified.",
            result={"recovered": True},
        )

    def _require_preflight(self, specs: Sequence[DeploymentSpec]) -> None:
        failures = [failure for spec in specs for failure in self.preflight(spec)]
        if failures:
            raise PreflightFailed(failures)

    def _observe_reachable(self, node_ids: Sequence[str]) -> dict[str, NodeObservation]:
        observations: dict[str, NodeObservation] = {}
        for node_id in node_ids:
            try:
                observations[node_id] = self.transport.observe(node_id)
            except KeyError as error:
                raise OperationError(
                    "node_not_configured",
                    f"Node {node_id} is no longer configured, so nothing can be "
                    "proven about it.",
                    "Add the node to the configuration again, then retry.",
                ) from error
        _require_reachable(observations)
        return observations

    def _is_ready(self, spec: DeploymentSpec) -> bool:
        return all(
            self.transport.observe(assignment.node_id).ready_for_assignment(
                assignment, spec
            )
            for assignment in spec.assignments
        )

    def _start_ranks(
        self,
        operation_id: str,
        ranks: Sequence[_Rank],
        started: list[_Rank],
        *,
        worker_event: _Event,
        serving_event: _Event,
        remediation: str,
        again: bool = False,
    ) -> None:
        """Start the workers, then the serving ranks; add each one to ``started``.

        ``again`` says that they served before; see ``_start``.
        """
        workers = [rank for rank in ranks if rank.assignment.is_worker]
        serving = [rank for rank in ranks if not rank.assignment.is_worker]
        for phase, (code, message), batch in (
            (OperationPhase.STARTING_WORKERS, worker_event, workers),
            (OperationPhase.STARTING_HEAD, serving_event, serving),
        ):
            if not batch:
                continue
            self.journal.advance(operation_id, phase=phase, code=code, message=message)
            for rank in batch:
                # Recorded before the call: a remote start can succeed and then
                # lose its SSH response.
                started.append(rank)
                _require_ok(self._start(operation_id, rank, again=again), remediation)
                self.heartbeat(operation_id)

    def _start(
        self, operation_id: str, rank: _Rank, *, again: bool = False
    ) -> CommandResult:
        """Start a rank. If the answer is lost, wait for the start to take effect.

        A rank that served before (``again``) then counts as started if it runs,
        and is started once more if not. Readiness decides later.
        """
        spec, assignment = rank
        result = self.transport.start(assignment.node_id, spec, assignment)
        if not result.answer_lost:
            return result
        runs = self._verifier.rank_appears(operation_id, spec, assignment.node_id)
        if not again:
            return result
        if runs or self._verifier.wait_idle_or_running(
            operation_id, spec, assignment.node_id
        ):
            return CommandResult(True, "the rank runs although the answer was lost")
        return self._start(operation_id, rank)

    def _drain_ranks(self, ranks: Iterable[_Rank], remediation: str) -> None:
        for spec, assignment in ranks:
            _require_ok(
                self.transport.drain(assignment.node_id, spec.deployment_id),
                remediation,
            )

    def _stop_ranks(
        self,
        operation_id: str,
        ranks: Iterable[_Rank],
        progress: _Progress,
        *,
        force: bool = True,
        remediation: str = "Inspect the named unit. Do not use broad process matching.",
    ) -> None:
        """Stop the serving ranks, then the workers; track them in ``progress``.

        With ``force``, a graceful stop that fails is followed by a forced one.
        """
        stop = self._stop_escalating if force else self._stop_gracefully
        progress.unstopped = sorted(ranks, key=_serving_first)
        # A stop can take effect and then lose its SSH response.
        progress.mutated = True
        for rank in list(progress.unstopped):
            progress.failed_stop = rank
            _require_ok(
                stop(rank.spec, rank.assignment.node_id),
                remediation,
            )
            progress.failed_stop = None
            progress.unstopped.remove(rank)
            self.heartbeat(operation_id)

    def _stop_started_ranks(
        self,
        operation_id: str,
        started: Sequence[_Rank],
        problems: list[str],
    ) -> None:
        """Stop ranks in reverse start order; add each failure to ``problems``."""
        # A node that was lost can answer again by the second attempt.
        for _attempt in range(2):
            failures: list[str] = []
            for spec, assignment in reversed(started):
                result = self._stop_escalating(spec, assignment.node_id)
                if not result.ok:
                    failures.append(
                        f"could not stop {spec.deployment_id} on "
                        f"{assignment.node_id}: {result.message}"
                    )
            for spec, assignment in started:
                try:
                    self._verifier.wait_released(
                        operation_id, spec, [assignment.node_id]
                    )
                except OperationError as error:
                    failures.append(error.message)
            if not failures:
                break
        problems.extend(failures)

    def _stop_gracefully(self, spec: DeploymentSpec, node_id: str) -> CommandResult:
        return self.transport.stop(
            node_id,
            spec.deployment_id,
            timeout_seconds=spec.stop_timeout_seconds,
            force=False,
        )

    def _stop_escalating(self, spec: DeploymentSpec, node_id: str) -> CommandResult:
        """Stop one rank gracefully, then by force; both stop only that deployment.

        Force follows at once: the graceful stop has already waited out its timeout.
        """
        result = self._stop_gracefully(spec, node_id)
        if not result.ok:
            result = self.transport.stop(
                node_id,
                spec.deployment_id,
                timeout_seconds=spec.stop_timeout_seconds,
                force=True,
            )
        return result

    def _commit_proven_state(
        self,
        operation_id: str,
        spec: DeploymentSpec,
        state: str,
        *,
        code: str = "operation_succeeded",
        message: str,
        result: Mapping[str, Any] | None = None,
    ) -> OperationRecord:
        """End an operation that proved the deployment ``ready`` or ``stopped``."""
        if state == "ready":
            self._settle_displaced(operation_id, spec)
        self._save_deployment(operation_id, spec, desired=state, observed=state)
        return self.journal.finish(
            operation_id,
            state=OperationState.SUCCEEDED,
            code=code,
            message=message,
            result={"deployment_id": spec.deployment_id, **(result or {})},
        )

    def _settle_displaced(self, operation_id: str, spec: DeploymentSpec) -> None:
        """Record deployments that lost a node to ``spec`` as no longer wanted.

        The load itself stops only what still runs, not a deployment that crashed.
        """
        nodes = set(spec.node_ids)
        for record in self.journal.list_deployments():
            if (
                record.id == spec.deployment_id
                or record.desired_state != "ready"
                or nodes.isdisjoint(record.node_ids)
            ):
                continue
            is_gone = nodes.issuperset(record.node_ids)
            self.journal.save_deployment(
                replace(
                    record,
                    desired_state="stopped",
                    observed_state="stopped" if is_gone else "unknown",
                    owning_operation_id=operation_id,
                    updated_at=utc_now(),
                )
            )

    def _finish_failed_stop(
        self,
        operation_id: str,
        spec: DeploymentSpec,
        progress: _Progress,
        error: OperationError,
    ) -> OperationRecord:
        """End a failed unload or recovery.

        Once a stop was tried, some ranks may be down, so the state is ``unknown``.
        """
        if progress.mutated:
            self._save_deployment(
                operation_id, spec, desired="stopped", observed="unknown"
            )
        return self.journal.finish_with_error(
            operation_id, error, needs_attention=progress.mutated
        )

    def _save_deployment(
        self, operation_id: str, spec: DeploymentSpec, *, desired: str, observed: str
    ) -> None:
        now = utc_now()
        self.journal.save_deployment(
            DeploymentRecord(
                id=spec.deployment_id,
                profile_id=spec.profile_id,
                expected_alias=spec.expected_alias,
                node_ids=spec.node_ids,
                desired_state=desired,
                observed_state=observed,
                spec=spec.to_dict(),
                endpoint=spec.endpoint,
                owning_operation_id=operation_id,
                created_at=now,
                updated_at=now,
            )
        )


def _as_operation_error(error: Exception) -> OperationError:
    """``error`` itself, or an ``internal_error`` once its traceback is logged."""
    if isinstance(error, OperationError):
        return error
    logger.error("operation engine failed:\n%s", redacted_traceback(error))
    return OperationError(
        "internal_error",
        f"Unexpected operation engine error: {error}",
        "Inspect the operation events and run reconciliation before another mutation.",
    )


def _ranks_of(specs: Iterable[DeploymentSpec]) -> list[_Rank]:
    return [
        _Rank(spec, assignment) for spec in specs for assignment in spec.assignments
    ]


def _serving_first(rank: _Rank) -> tuple[bool, str]:
    return (rank.assignment.is_worker, rank.assignment.node_id)


def _sentences(problems: Iterable[str]) -> str:
    return " ".join(problem.rstrip(".") + "." for problem in problems)


def _require_ok(result: CommandResult, remediation: str) -> None:
    if not result.ok:
        raise OperationError(
            result.code or "transport_failed",
            result.message or "Transport command failed.",
            remediation,
        )


def _require_reachable(observations: Mapping[str, NodeObservation]) -> None:
    unread = [
        unread_node_message(node_id, observation.message)
        for node_id, observation in observations.items()
        if not observation.reachable
    ]
    if unread:
        raise OperationError(
            "node_unreachable",
            " ".join(unread),
            "Restore what the message names, such as the connection, and refresh "
            "observations before retrying.",
        )


def _require_unload_ownership(
    deployment_id: str, observations: Mapping[str, NodeObservation]
) -> None:
    """Refuse an unload unless every observed workload is this deployment."""
    for node_id, observation in observations.items():
        if observation.deployment_id not in {None, deployment_id}:
            raise OwnershipConflict(
                "ownership_mismatch",
                f"Node {node_id} is now owned by "
                f"{observation.deployment_id!r}, not {deployment_id!r}.",
                "Do not stop it automatically. Reconcile the deployment and "
                "inspect the node.",
            )
        if observation.shows_workload and (
            not observation.managed or not observation.deployment_id
        ):
            raise OwnershipConflict(
                "unmanaged_deployment",
                f"Node {node_id} reports the deployment as unmanaged.",
                "Use the documented migration/maintenance procedure. Generic "
                "unload will not kill it.",
            )
