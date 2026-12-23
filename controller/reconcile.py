# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Settle journaled deployments and interrupted operations from fresh observations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from controller.operations import (
    RECIPE_ACTIONS,
    DeploymentRecord,
    DeploymentSpec,
    OperationAction,
    OperationRecord,
    OperationState,
    utc_now,
)
from controller.persistence import OperationJournal
from controller.transport.base import NodeObservation, NodeTransport


@dataclass(frozen=True)
class ReconciliationReport:
    """What one reconciliation proved, by deployment, node and operation ID."""

    ready_deployments: tuple[str, ...]
    stopped_deployments: tuple[str, ...]
    uncertain_deployments: tuple[str, ...]
    unmanaged_nodes: tuple[str, ...]
    completed_operations: tuple[str, ...]
    needs_attention_operations: tuple[str, ...]


class Reconciler:
    """Rebuild the journal's view of the nodes, for example after a restart.

    Only a deployment that matches a journaled specification is adopted. Any
    other process is reported as unmanaged and left alone.
    """

    def __init__(
        self,
        journal: OperationJournal,
        transport: NodeTransport,
    ) -> None:
        self.journal = journal
        self.transport = transport

    def reconcile(
        self, node_ids: Sequence[str], *, own_operation_id: str | None = None
    ) -> ReconciliationReport:
        """Observe the nodes, then settle deployments and interrupted operations.

        ``own_operation_id`` is the running operation this pass works for; it is
        not an interrupted one.
        """
        deployments = self.journal.list_deployments()
        interrupted = [
            operation
            for operation in self.journal.list_operations(
                states=[OperationState.RUNNING]
            )
            if operation.id != own_operation_id
            and operation.action not in RECIPE_ACTIONS
        ]
        observations = {
            node_id: self._observe_or_none(node_id) for node_id in set(node_ids)
        }
        # Complete before the loop over the deployments: an older stopped entry
        # must recognize a newer replacement, whatever the journal order.
        known_by_node = _known_deployments_by_node(deployments, interrupted)
        ready, stopped, uncertain = self._refresh_deployments(
            deployments, observations, known_by_node
        )
        unmanaged = _unmanaged_nodes(observations, known_by_node)
        completed, needs_attention = self._resolve_interrupted(
            interrupted, observations
        )
        return ReconciliationReport(
            ready_deployments=tuple(sorted(ready)),
            stopped_deployments=tuple(sorted(stopped)),
            uncertain_deployments=tuple(sorted(uncertain)),
            unmanaged_nodes=tuple(sorted(unmanaged)),
            completed_operations=tuple(sorted(completed)),
            needs_attention_operations=tuple(sorted(needs_attention)),
        )

    def _refresh_deployments(
        self,
        deployments: Sequence[DeploymentRecord],
        observations: Mapping[str, NodeObservation | None],
        known_by_node: Mapping[str, set[str]],
    ) -> tuple[list[str], list[str], list[str]]:
        """Persist each deployment's observed state; return ready/stopped/unknown."""
        ready: list[str] = []
        stopped: list[str] = []
        uncertain: list[str] = []
        for deployment in deployments:
            spec = DeploymentSpec.from_dict(deployment.spec)
            status = _observed_status(spec, observations)
            if status == "ready":
                self._save_observed(deployment, "ready", desired_state="ready")
                ready.append(deployment.id)
            elif _was_replaced(spec, observations, known_by_node):
                # A switch superseded it, so it is no longer wanted either.
                self._save_observed(deployment, "stopped", desired_state="stopped")
                stopped.append(deployment.id)
            elif status == "stopped" or _still_stopped(
                deployment, observations, known_by_node
            ):
                self._save_observed(deployment, "stopped")
                stopped.append(deployment.id)
            else:
                self._save_observed(deployment, "unknown")
                uncertain.append(deployment.id)
        return ready, stopped, uncertain

    def _save_observed(
        self,
        deployment: DeploymentRecord,
        observed_state: str,
        *,
        desired_state: str | None = None,
    ) -> None:
        self.journal.save_deployment(
            replace(
                deployment,
                desired_state=desired_state or deployment.desired_state,
                observed_state=observed_state,
                updated_at=utc_now(),
            )
        )

    def _resolve_interrupted(
        self,
        operations: Sequence[OperationRecord],
        observations: Mapping[str, NodeObservation | None],
    ) -> tuple[list[str], list[str]]:
        """Finish each interrupted operation; return succeeded/needs-attention ids."""
        completed: list[str] = []
        needs_attention: list[str] = []
        for operation in operations:
            if self._success_is_proven(operation, observations):
                self.journal.finish(
                    operation.id,
                    state=OperationState.SUCCEEDED,
                    code="interrupted_operation_proven_succeeded",
                    message=(
                        "Restart reconciliation proved the interrupted operation's "
                        "intended state."
                    ),
                    result={"reconciled": True},
                )
                completed.append(operation.id)
            else:
                self.journal.finish(
                    operation.id,
                    state=OperationState.NEEDS_ATTENTION,
                    code="operation_interrupted",
                    message=(
                        "Controller restart interrupted this operation before success "
                        "could be proven."
                    ),
                    error_code="operation_interrupted",
                    remediation=(
                        "Inspect affected nodes and operation events, then run a "
                        "deliberate recovery operation."
                    ),
                )
                needs_attention.append(operation.id)
            self.journal.release_locks(operation.id)
        return completed, needs_attention

    def _observe_or_none(self, node_id: str) -> NodeObservation | None:
        try:
            return self.transport.observe(node_id)
        except Exception:
            return None

    def _success_is_proven(
        self,
        operation: OperationRecord,
        observations: Mapping[str, NodeObservation | None],
    ) -> bool:
        if operation.action is OperationAction.RECONCILE:
            # This pass has just done the interrupted one's work.
            return True
        try:
            spec = self._target_spec(operation)
        except (KeyError, TypeError, ValueError):
            # Other tools and versions also write the journal, so a request may
            # lack the fields read here; such an operation is not proven.
            return False
        if spec is None:
            return False
        if operation.action is OperationAction.LOAD:
            return _observed_status(spec, observations) == "ready"
        for node_id in spec.node_ids:
            observation = observations.get(node_id)
            if observation is None or not observation.stopped_for(
                spec.deployment_id, spec.stopped_free_memory_bytes
            ):
                return False
        return True

    def _target_spec(self, operation: OperationRecord) -> DeploymentSpec | None:
        """The placement a load, unload or recovery works on."""
        if operation.action in {OperationAction.LOAD, OperationAction.RECOVER}:
            return DeploymentSpec.from_dict(operation.request["deployment"])
        if operation.action is OperationAction.UNLOAD:
            deployment = self.journal.get_deployment(
                str(operation.request["deployment_id"])
            )
            if deployment is not None:
                return DeploymentSpec.from_dict(deployment.spec)
        return None


def _observed_status(
    spec: DeploymentSpec, observations: Mapping[str, NodeObservation | None]
) -> str:
    """``ready`` or ``stopped`` when every rank proves it, else ``unknown``."""
    all_absent = True
    all_ready = True
    for assignment in spec.assignments:
        observation = observations.get(assignment.node_id)
        if observation is None or not observation.reachable:
            return "unknown"
        if observation.ready_for_assignment(assignment, spec):
            all_absent = False
            continue
        all_ready = False
        if observation.shows_workload:
            return "unknown"
    if all_ready:
        return "ready"
    return "stopped" if all_absent else "unknown"


def _was_replaced(
    spec: DeploymentSpec,
    observations: Mapping[str, NodeObservation | None],
    known_by_node: Mapping[str, set[str]],
) -> bool:
    """Whether only other known managed deployments still run on its nodes.

    A port or a process name never proves this: each workload must be managed and
    identified as another journaled deployment of that node.
    """
    replacement_seen = False
    for node_id in spec.node_ids:
        observation = observations.get(node_id)
        if observation is None or not observation.reachable:
            return False
        if not observation.shows_workload:
            continue
        if not _runs_another(spec.deployment_id, node_id, observation, known_by_node):
            return False
        replacement_seen = True
    return replacement_seen


def _still_stopped(
    deployment: DeploymentRecord,
    observations: Mapping[str, NodeObservation | None],
    known_by_node: Mapping[str, set[str]],
) -> bool:
    """Whether a deployment recorded ``stopped`` shows up on no observed node.

    A node that is switched off or no longer configured says nothing about it.
    """
    if deployment.observed_state != "stopped":
        return False
    for node_id in deployment.node_ids:
        observation = observations.get(node_id)
        if (
            observation is not None
            and observation.reachable
            and observation.shows_workload
            and not _runs_another(deployment.id, node_id, observation, known_by_node)
        ):
            return False
    return True


def _runs_another(
    deployment_id: str,
    node_id: str,
    observation: NodeObservation,
    known_by_node: Mapping[str, set[str]],
) -> bool:
    """Whether the workload on a node is proven to be another known deployment."""
    return (
        observation.managed
        and observation.deployment_id != deployment_id
        and observation.deployment_id in known_by_node.get(node_id, set())
    )


def _known_deployments_by_node(
    deployments: Sequence[DeploymentRecord], interrupted: Sequence[OperationRecord]
) -> dict[str, set[str]]:
    """Persisted deployments and interrupted loads, by node they may occupy."""
    known_by_node: dict[str, set[str]] = {}
    for deployment in deployments:
        for node_id in deployment.node_ids:
            known_by_node.setdefault(node_id, set()).add(deployment.id)
    for operation in interrupted:
        requested = operation.request.get("deployment")
        if not isinstance(requested, Mapping):
            continue
        deployment_id = requested.get("deployment_id")
        if isinstance(deployment_id, str):
            for node_id in operation.node_ids:
                known_by_node.setdefault(node_id, set()).add(deployment_id)
    return known_by_node


def _unmanaged_nodes(
    observations: Mapping[str, NodeObservation | None],
    known_by_node: Mapping[str, set[str]],
) -> list[str]:
    """Nodes running something that is not a known controller deployment."""
    return [
        node_id
        for node_id, observation in observations.items()
        if observation is not None
        and observation.shows_workload
        and (
            not observation.managed
            or not observation.deployment_id
            or observation.deployment_id not in known_by_node.get(node_id, set())
        )
    ]
