# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Deployment builders, fault transports and the test case of the lifecycle tests."""

from __future__ import annotations

import itertools
import sqlite3
import unittest
from contextlib import AbstractContextManager
from dataclasses import replace
from typing import Any
from unittest.mock import patch

from controller.operations import (
    DeploymentSpec,
    NodeAssignment,
    OperationRecord,
    OperationState,
)
from controller.orchestrator import OperationOrchestrator
from controller.persistence import OperationJournal
from controller.reconcile import Reconciler, ReconciliationReport
from controller.transport.base import CommandResult, NodeObservation, UnitState
from controller.transport.fake import FakeNode, FakeNodeTransport

HEAD_AND_WORKER = (NodeAssignment("node-a", "head"), NodeAssignment("node-b", "worker"))
CANARY = {
    "enabled": True,
    "timeout_s": 120,
    "max_tokens": 16,
    "prompt": "Reply with OK.",
    "completion_path": "/v1/chat/completions",
}


def fake_nodes(*node_ids: str) -> dict[str, FakeNode]:
    """Idle fake nodes with 32 bytes of memory each."""
    return {
        node_id: FakeNode(node_id, baseline_free_memory_bytes=32)
        for node_id in node_ids
    }


def spec(
    deployment_id: str,
    *assignments: NodeAssignment,
    required_memory: int = 8,
    minimum_free: int = 0,
    post_stop_free: int = 0,
    startup_timeout: float = 0,
    stop_timeout: float = 0,
    readiness_poll: float = 0,
    canary: dict[str, Any] | None = None,
) -> DeploymentSpec:
    """A deployment serving ``<deployment_id>-alias``, by default on node-a alone."""
    profile: dict[str, Any] = {"required_memory_bytes": required_memory}
    if canary is not None:
        profile["completion_canary"] = canary
    return DeploymentSpec(
        deployment_id=deployment_id,
        profile_id=f"profile-{deployment_id}",
        expected_alias=f"{deployment_id}-alias",
        assignments=assignments or (NodeAssignment("node-a"),),
        profile=profile,
        minimum_free_memory_bytes=minimum_free,
        post_stop_free_memory_bytes=post_stop_free,
        startup_timeout_seconds=startup_timeout,
        stop_timeout_seconds=stop_timeout,
        readiness_poll_seconds=readiness_poll,
    )


class FailingNewStart(FakeNodeTransport):
    """Refuses every start of deployment ``single``."""

    def start(self, node_id, spec, assignment):
        if spec.deployment_id == "single":
            self.calls.append(("start", node_id, spec.deployment_id))
            return CommandResult(False, "simulated start failure", "boom")
        return super().start(node_id, spec, assignment)


class ExitedContainer(FakeNodeTransport):
    """Reports deployment ``exited`` as a container that exited after launch."""

    def observe(self, node_id) -> NodeObservation:
        observed = super().observe(node_id)
        if observed.deployment_id == "exited":
            return replace(
                observed,
                unit_state=UnitState.STOPPED,
                managed=False,
                deployment_id=None,
                endpoint_healthy=False,
                active_alias=None,
                served_aliases=(),
                facts={"evidence": {"exited": {"status": "exited", "exited": True}}},
            )
        return observed


class LateStart(FakeNodeTransport):
    """Loses the answer of the next start of a deployment, which takes effect late."""

    def __init__(self, nodes, deployment_id: str, *, effect_after: int) -> None:
        super().__init__(nodes)
        self.deployment_id = deployment_id
        self.effect_after = effect_after
        self.pending_start: tuple[Any, ...] | None = None

    def start(self, node_id, spec, assignment):
        if spec.deployment_id != self.deployment_id:
            return super().start(node_id, spec, assignment)
        self.deployment_id = ""
        self.pending_start = (node_id, spec, assignment)
        return CommandResult(
            False, "The node did not answer.", "start_failed", answer_lost=True
        )

    def observe(self, node_id):
        if self.pending_start is not None and node_id == self.pending_start[0]:
            self.effect_after -= 1
            if self.effect_after < 0:
                pending, self.pending_start = self.pending_start, None
                super().start(*pending)
        return super().observe(node_id)


def refuse_the_rollback(journal: OperationJournal) -> AbstractContextManager[Any]:
    """Make the journal write that begins a rollback fail."""
    advance = journal.advance

    def refuse(operation_id, **options):
        if options["code"] == "rollback_started":
            raise sqlite3.OperationalError("database is locked")
        return advance(operation_id, **options)

    return patch.object(journal, "advance", refuse)


def failing_call(
    target: object,
    method: str,
    error: BaseException,
    *,
    number: int = 1,
    times: int = 1,
) -> AbstractContextManager[Any]:
    """Make ``times`` calls of a method raise ``error``, from the ``number``-th on."""
    real = getattr(target, method)
    calls = itertools.count(1)

    def call(*args: Any, **kwargs: Any) -> Any:
        if number <= next(calls) < number + times:
            raise error
        return real(*args, **kwargs)

    return patch.object(target, method, call)


def losing_start_answers(
    transport: FakeNodeTransport, *take_effect: bool | None
) -> AbstractContextManager[Any]:
    """Lose the answers of the next starts, each after or before it takes effect.

    ``None`` lets one start through.
    """
    start = transport.start
    effects = iter(take_effect)

    def lose(*args: Any) -> CommandResult:
        takes_effect = next(effects, None)
        if takes_effect is None:
            return start(*args)
        if takes_effect:
            start(*args)
        return CommandResult(
            False, "The node did not answer.", "start_failed", answer_lost=True
        )

    return patch.object(transport, "start", side_effect=lose)


class LifecycleTestCase(unittest.TestCase):
    """A fresh journal and an engine over fake nodes, by default only node-a."""

    def setUp(self) -> None:
        self.journal = OperationJournal()
        self.addCleanup(self.journal.close)
        self.new_keys = (f"request-{number}" for number in itertools.count())
        self.use_transport(FakeNodeTransport(fake_nodes("node-a")))

    def use_transport(self, transport: FakeNodeTransport, **options: Any) -> None:
        """Run a new engine over ``transport``, polling without a pause by default."""
        self.transport = transport
        self.addCleanup(self.assert_no_model_started_beside_another, transport)
        self.engine = OperationOrchestrator(
            self.journal, transport, **{"poll_interval_seconds": 0, **options}
        )

    def assert_no_model_started_beside_another(
        self, transport: FakeNodeTransport
    ) -> None:
        for node in transport.nodes.values():
            self.assertEqual([], node.started_beside, node.node_id)

    def load(self, deployment: DeploymentSpec) -> OperationRecord:
        queued, _ = self.engine.submit_load(
            deployment, idempotency_key=next(self.new_keys)
        )
        return self.engine.run(queued.id)

    def load_ready(self, *deployments: DeploymentSpec) -> None:
        """Load each deployment in turn; every load must succeed."""
        for deployment in deployments:
            operation = self.load(deployment)
            self.assertEqual(
                OperationState.SUCCEEDED, operation.state, operation.error_message
            )

    def unload(self, deployment_id: str) -> OperationRecord:
        queued, _ = self.engine.submit_unload(
            deployment_id, idempotency_key=next(self.new_keys)
        )
        return self.engine.run(queued.id)

    def reconcile(self) -> ReconciliationReport:
        return Reconciler(self.journal, self.transport).reconcile(
            tuple(self.transport.nodes)
        )

    def journaled_states(self, deployment_id: str) -> tuple[str, str]:
        """The desired and the observed state of a deployment."""
        record = self.journal.get_deployment(deployment_id)
        assert record is not None
        return record.desired_state, record.observed_state

    def changes_since(self, index: int) -> list[tuple[str, str, str]]:
        """The drains, stops and starts from the ``index``-th transport call on."""
        return [
            call
            for call in self.transport.calls[index:]
            if call[0] in {"drain", "stop", "stop-force", "start"}
        ]
