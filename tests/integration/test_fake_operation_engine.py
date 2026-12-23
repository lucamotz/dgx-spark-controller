# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Fake-node integration scenarios mirroring the load/unload safety runbook."""

from __future__ import annotations

import itertools
import sqlite3
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from lifecycle_fakes import (
    CANARY,
    HEAD_AND_WORKER,
    ExitedContainer,
    FailingNewStart,
    LateStart,
    LifecycleTestCase,
    failing_call,
    fake_nodes,
    losing_start_answers,
    refuse_the_rollback,
    spec,
)

from controller.operations import (
    NodeAssignment,
    OperationAction,
    OperationRecord,
    OperationState,
)
from controller.resources import operation_resource
from controller.transport.base import CommandResult, NodeObservation, UnitState
from controller.transport.fake import FakeNodeTransport
from controller.verification import PlacementVerifier, VerificationFailed


class LoadAndUnloadTests(LifecycleTestCase):
    def test_idle_load_then_unload_proves_alias_and_memory_release(self) -> None:
        loaded = self.load(spec("dep-a", required_memory=12, post_stop_free=32))
        self.assertEqual(OperationState.SUCCEEDED, loaded.state)
        observation = self.transport.observe("node-a")
        self.assertEqual(("dep-a-alias",), observation.served_aliases)
        self.assertEqual(20, observation.free_memory_bytes)

        unloaded = self.unload("dep-a")
        self.assertEqual(OperationState.SUCCEEDED, unloaded.state)
        observation = self.transport.observe("node-a")
        self.assertIsNone(observation.deployment_id)
        self.assertEqual(32, observation.free_memory_bytes)

    def test_exited_container_fails_readiness_without_waiting(self) -> None:
        # A wait would raise, and the load would end with another error code.
        self.use_transport(
            ExitedContainer(fake_nodes("node-a")),
            poll_interval_seconds=100,
            sleeper=self.fail,
        )

        operation = self.load(
            spec(
                "exited",
                NodeAssignment("node-a", "head"),
                post_stop_free=32,
                startup_timeout=600,
            )
        )

        self.assertEqual(OperationState.FAILED, operation.state)
        self.assertEqual("cluster_container_exited", operation.error_code)
        self.assertIn(("stop", "node-a", "exited"), self.transport.calls)
        self.assertEqual(32, self.transport.observe("node-a").free_memory_bytes)

    def test_readiness_reads_the_evidence_of_its_own_deployment(self) -> None:
        class LeftoverShown(FakeNodeTransport):
            """After the start, the node shows what another launch left."""

            evidence: dict[str, dict[str, bool]]

            def observe(self, node_id):
                observed = super().observe(node_id)
                if observed.deployment_id != "new":
                    return observed
                return replace(
                    observed,
                    unit_state=UnitState.FAILED,
                    deployment_id="another",
                    facts={"evidence": self.evidence},
                )

        for owner, key, code in (
            ("new", "launcher_failed", "cluster_launcher_failed"),
            ("new", "exited", "cluster_container_exited"),
            ("another", "launcher_failed", "readiness_timeout"),
            ("another", "exited", "readiness_timeout"),
        ):
            with self.subTest(owner=owner, key=key):
                self.use_transport(LeftoverShown(fake_nodes("node-a")))
                self.transport.evidence = {owner: {key: True}}

                self.assertEqual(code, self.load(spec("new")).error_code)

    def test_a_failed_launch_whose_answer_was_lost_is_named_at_once(self) -> None:
        class FailedLaunch(LateStart):
            def observe(self, node_id):
                observed = super().observe(node_id)
                if observed.deployment_id != "new":
                    return observed
                return replace(
                    observed,
                    unit_state=UnitState.FAILED,
                    facts={"evidence": {"new": {"launcher_failed": True}}},
                )

        clock = itertools.count()
        self.use_transport(
            FailedLaunch(fake_nodes("node-a"), "new", effect_after=1),
            monotonic=clock.__next__,
        )

        operation = self.load(replace(spec("new"), stop_timeout_seconds=1_000))

        self.assertEqual(OperationState.FAILED, operation.state)
        self.assertEqual("cluster_launcher_failed", operation.error_code)
        self.assertLess(next(clock), 1_000)

    def test_an_old_failed_launch_does_not_end_the_wait_for_a_free_node(self) -> None:
        # A stop whose answer was lost can still clear what the launch left.
        leftover = NodeObservation(
            "node-a",
            reachable=True,
            free_memory_bytes=32,
            unit_state=UnitState.FAILED,
            deployment_id="old",
            managed=True,
            facts={"evidence": {"old": {"launcher_failed": True}}},
        )
        free = NodeObservation(
            "node-a",
            reachable=True,
            free_memory_bytes=32,
            unit_state=UnitState.STOPPED,
        )
        for wait in ("wait_idle", "wait_released"):
            for observations, seconds in (([leftover, leftover, free], 600), (None, 0)):
                verifier = PlacementVerifier(
                    self.journal,
                    self.transport,
                    Mock(),
                    poll_interval_seconds=0,
                    sleeper=Mock(),
                    monotonic=lambda: 0,
                )
                old = spec("old", stop_timeout=seconds)
                with (
                    self.subTest(wait, cleared=bool(observations)),
                    patch.object(
                        self.transport,
                        "observe",
                        side_effect=observations,
                        return_value=leftover,
                    ),
                ):
                    if observations:
                        getattr(verifier, wait)("operation", old, old.node_ids)
                        continue
                    with self.assertRaises(VerificationFailed) as raised:
                        getattr(verifier, wait)("operation", old, old.node_ids)
                    self.assertEqual("memory_release_unverified", raised.exception.code)

    def test_stopped_verification_ignores_stale_exit_evidence(self) -> None:
        class StaleExitTransport(FakeNodeTransport):
            def observe(self, node_id):
                return replace(
                    super().observe(node_id),
                    facts={"evidence": {"fresh": {"exited": True}}},
                )

        self.use_transport(StaleExitTransport(fake_nodes("node-a")))

        self.load_ready(spec("fresh", post_stop_free=32))
        self.assertEqual(OperationState.SUCCEEDED, self.unload("fresh").state)

    def test_already_ready_placement_commits_without_remote_mutation(self) -> None:
        self.transport.seed_deployment(
            "node-a", deployment_id="ready", alias="ready-alias", memory_bytes=8
        )

        operation = self.load(spec("ready"))

        self.assertEqual(OperationState.SUCCEEDED, operation.state)
        self.assertTrue(operation.result["already_ready"])
        self.assertEqual([], self.changes_since(0))
        self.assertEqual(("ready", "ready"), self.journaled_states("ready"))

    def test_switch_defers_static_memory_gate_until_managed_model_is_stopped(
        self,
    ) -> None:
        self.load_ready(spec("old", required_memory=19))
        self.assertEqual(13, self.transport.observe("node-a").free_memory_bytes)
        before_switch = len(self.transport.calls)

        # The preflight must not refuse for the memory the old model still holds;
        # the check after the stop still requires 16 bytes.
        self.load_ready(
            spec("new", required_memory=16, minimum_free=16, post_stop_free=16)
        )

        self.assertEqual(
            [
                ("drain", "node-a", "old"),
                ("stop", "node-a", "old"),
                ("start", "node-a", "new"),
            ],
            self.changes_since(before_switch),
        )
        self.assertEqual("new", self.transport.observe("node-a").deployment_id)
        self.assertEqual(("stopped", "stopped"), self.journaled_states("old"))

    def test_wrong_alias_despite_healthy_endpoint_fails_and_cleans_partial_start(
        self,
    ) -> None:
        self.transport.node("node-a").alias_override = "wrong-model"

        operation = self.load(spec("wrong"))

        self.assertEqual(OperationState.FAILED, operation.state)
        self.assertEqual("readiness_timeout", operation.error_code)
        self.assertIsNone(self.transport.observe("node-a").deployment_id)
        self.assertEqual(("stopped", "failed"), self.journaled_states("wrong"))

    def test_readiness_is_polled_at_the_profile_interval(self) -> None:
        self.transport.node("node-a").start_delay_observations = 3
        sleeps: list[float] = []
        self.use_transport(
            self.transport, poll_interval_seconds=0.5, sleeper=sleeps.append
        )

        self.load_ready(spec("slow", startup_timeout=600, readiness_poll=15))

        self.assertEqual([15, 15], sleeps)

    def test_incomplete_rollback_reaches_the_browser_readable(self) -> None:
        self.transport.node("node-a").alias_override = "wrong-model"
        refusal = (
            "container dgxc-g-qwen3-8b-1a2b3c is not owned by this recipe; "
            "leaving it untouched"
        )
        refused = CommandResult(False, refusal, "cluster_stop_failed")

        with patch.object(self.transport, "stop", return_value=refused):
            operation = self.load(spec("stuck"))

        self.assertEqual("rollback_incomplete", operation.error_code)
        events = self.journal.events(operation.id)
        resource = operation_resource(operation, events)
        shown = refusal.replace(";", ",")
        self.assertIn(f"{refusal}. Node node-a", operation.error_message)
        self.assertEqual(
            {
                "message": operation.error_message.replace(refusal, shown),
                "remediation": operation.remediation,
            },
            {key: resource["error"][key] for key in ("message", "remediation")},
        )
        self.assertEqual(
            [event.message.replace(refusal, shown) for event in events],
            [event["message"] for event in resource["events"]],
        )

    def test_failed_restart_of_an_unhealthy_deployment_keeps_its_record(self) -> None:
        self.load_ready(spec("dep-a"))
        self.transport.node("node-a").endpoint_healthy = False
        self.transport.node("node-a").canary_completion_tokens = 0

        operation = self.load(spec("dep-a", canary=CANARY))

        self.assertEqual(OperationState.FAILED, operation.state)
        self.assertEqual("restored", operation.result["rollback"])
        self.assertTrue(
            self.transport.observe("node-a").ready_for("dep-a", "dep-a-alias")
        )
        self.assertEqual(("ready", "ready"), self.journaled_states("dep-a"))

    def test_unmanaged_process_is_never_stopped_by_switch(self) -> None:
        self.transport.seed_deployment(
            "node-a", deployment_id="foreign", alias="foreign", managed=False
        )

        operation = self.load(spec("wanted"))

        self.assertEqual(OperationState.FAILED, operation.state)
        self.assertEqual("unmanaged_conflict", operation.error_code)
        self.assertEqual([], self.changes_since(0))
        self.assertEqual("foreign", self.transport.observe("node-a").deployment_id)

    def test_partial_unload_ends_needs_attention(self) -> None:
        self.load_ready(spec("dep-a"))
        self.transport.node("node-a").fail_stop = True

        operation = self.unload("dep-a")

        self.assertEqual(OperationState.NEEDS_ATTENTION, operation.state)
        self.assertEqual(("stopped", "unknown"), self.journaled_states("dep-a"))

    def test_unload_never_confuses_missing_ownership_with_stopped(self) -> None:
        self.load_ready(spec("dep-a", post_stop_free=32))
        before = len(self.transport.calls)
        baseline = NodeObservation("node-a", True, 32, unit_state=UnitState.STOPPED)
        for observed in (
            replace(baseline, unit_state=UnitState.RUNNING),
            replace(baseline, endpoint_healthy=True),
            replace(baseline, active_alias="dep-a-alias"),
            replace(baseline, served_aliases=("dep-a-alias",)),
        ):
            with (
                self.subTest(observed=observed),
                patch.object(self.transport, "observe", return_value=observed),
            ):
                operation = self.unload("dep-a")
                self.assertEqual(OperationState.FAILED, operation.state)
                self.assertEqual("unmanaged_deployment", operation.error_code)
                self.assertEqual(("ready", "ready"), self.journaled_states("dep-a"))
                self.assertEqual([], self.changes_since(before))

    def test_already_absent_unload_still_requires_memory_recovery(self) -> None:
        self.load_ready(spec("dep-a", post_stop_free=32))
        self.transport.stop("node-a", "dep-a", timeout_seconds=0)
        self.transport.node("node-a").active_memory_bytes = 31

        failed = self.unload("dep-a")
        self.assertEqual(OperationState.FAILED, failed.state)
        self.assertEqual("memory_release_unverified", failed.error_code)

        self.transport.node("node-a").active_memory_bytes = 0
        succeeded = self.unload("dep-a")
        self.assertEqual(OperationState.SUCCEEDED, succeeded.state)
        self.assertTrue(succeeded.result["already_stopped"])

    def test_malformed_canary_settings_fail_preflight_without_mutation(self) -> None:
        operation = self.load(spec("dep-a", canary={**CANARY, "max_tokens": "16"}))

        self.assertEqual(OperationState.FAILED, operation.state)
        self.assertEqual("preflight_failed", operation.error_code)
        self.assertEqual([], self.changes_since(0))

    def test_passing_canary_runs_after_readiness_and_records_text_free_evidence(
        self,
    ) -> None:
        self.transport.node("node-a").canary_finish_reason = "length"
        self.transport.node("node-a").canary_completion_tokens = 16

        operation = self.load(spec("dep-a", canary=CANARY))

        self.assertEqual(OperationState.SUCCEEDED, operation.state)
        self.assertEqual(
            {
                "node_id": "node-a",
                "passed": True,
                "http_status": 200,
                "latency_ms": 1,
                "completion_tokens": 16,
                "finish_reason": "length",
            },
            operation.result["completion_canary"],
        )
        calls = self.transport.calls
        self.assertLess(
            calls.index(("start", "node-a", "dep-a")),
            calls.index(("canary", "node-a", "dep-a")),
        )
        events = self.journal.events(operation.id)
        codes = [event.code for event in events]
        self.assertLess(
            codes.index("verifying_readiness"), codes.index("completion_canary_passed")
        )
        self.assertLess(
            codes.index("completion_canary_passed"),
            codes.index("committing_deployment"),
        )
        recorded = repr([(event.message, event.details) for event in events])
        self.assertNotIn(CANARY["prompt"], recorded + repr(operation.result))

    def test_failing_canary_fails_readiness_and_rolls_back_the_switch(self) -> None:
        self.load_ready(spec("old", post_stop_free=32))
        self.transport.node("node-a").canary_completion_tokens = 0

        operation = self.load(spec("new", post_stop_free=32, canary=CANARY))

        self.assertEqual(OperationState.FAILED, operation.state)
        self.assertEqual("completion_canary_failed", operation.error_code)
        self.assertEqual("restored", operation.result["rollback"])
        self.assertFalse(operation.result["completion_canary"]["passed"])
        self.assertEqual(0, operation.result["completion_canary"]["completion_tokens"])
        self.assertIn(("stop", "node-a", "new"), self.transport.calls)
        self.assertEqual("old", self.transport.observe("node-a").deployment_id)
        self.assertEqual(("ready", "ready"), self.journaled_states("old"))
        self.assertEqual(("stopped", "failed"), self.journaled_states("new"))
        self.assertIn(
            "completion_canary_failed",
            [event.code for event in self.journal.events(operation.id)],
        )


class UnexpectedErrorTests(LifecycleTestCase):
    """An error no step expects takes the same path as an ``OperationError``."""

    def setUp(self) -> None:
        super().setUp()
        self.load_ready(spec("old"))

    def test_load_restores_the_replaced_deployment(self) -> None:
        locked = sqlite3.OperationalError("database is locked")
        for point, failure in (
            ("stopped", failing_call(self.journal, "acquire_locks", locked, number=2)),
            ("started", failing_call(self.journal, "acquire_locks", locked, number=3)),
            ("start", failing_call(self.transport, "start", KeyError("node-a"))),
        ):
            with (
                self.subTest(point=point),
                failure,
                self.assertLogs("controller.orchestrator", "ERROR") as logs,
            ):
                operation = self.load(spec("new"))

                self.assertEqual(OperationState.FAILED, operation.state)
                self.assertEqual("internal_error", operation.error_code)
                self.assertEqual("restored", operation.result["rollback"])
                self.assertEqual("old", self.transport.observe("node-a").deployment_id)
                self.assertEqual(("ready", "ready"), self.journaled_states("old"))
                self.assertEqual(("stopped", "failed"), self.journaled_states("new"))
                self.assertIn("Traceback", logs.output[0])

    def test_failed_commit_is_repeated_once(self) -> None:
        locked = sqlite3.OperationalError("database is locked")
        for method, number in (("save_deployment", 3), ("finish", 1)):
            with (
                self.subTest(method=method),
                failing_call(self.journal, method, locked, number=number),
                self.assertLogs("controller.orchestrator", "WARNING") as logs,
            ):
                operation = self.load(spec("new"))

                self.assertEqual(OperationState.SUCCEEDED, operation.state)
                self.assertEqual("new", self.transport.observe("node-a").deployment_id)
                self.assertEqual(("ready", "ready"), self.journaled_states("new"))
                self.assertEqual(("stopped", "stopped"), self.journaled_states("old"))
                self.assertIn("Traceback", logs.output[0])
                self.load_ready(spec("old"))

    def test_proven_model_keeps_running_without_its_commit(self) -> None:
        locked = sqlite3.OperationalError("database is locked")
        with (
            # The handover saves both deployments before the commit saves the new one.
            failing_call(self.journal, "save_deployment", locked, number=3, times=2),
            self.assertLogs("controller.orchestrator", "ERROR"),
        ):
            operation = self.load(spec("new"))

        self.assertEqual(OperationState.NEEDS_ATTENTION, operation.state)
        self.assertEqual("internal_error", operation.error_code)
        self.assertEqual("new", self.transport.observe("node-a").deployment_id)
        self.assertEqual(("ready", "ready"), self.journaled_states("new"))
        self.assertEqual(("stopped", "stopped"), self.journaled_states("old"))

    def test_reconciliation_completes_a_load_that_could_not_be_ended(self) -> None:
        locked = sqlite3.OperationalError("database is locked")
        with (
            failing_call(self.journal, "finish", locked, times=4),
            self.assertLogs("controller.orchestrator", "ERROR"),
            self.assertRaises(sqlite3.OperationalError),
        ):
            self.load(spec("new"))

        [operation] = self.journal.list_operations(states=[OperationState.RUNNING])
        self.assertEqual("new", self.transport.observe("node-a").deployment_id)
        self.assertEqual((operation.id,), self.reconcile().completed_operations)

    def test_partial_deployment_is_unknown_when_its_rollback_cannot_begin(
        self,
    ) -> None:
        self.transport.node("node-a").canary_completion_tokens = 0
        with (
            refuse_the_rollback(self.journal),
            self.assertLogs("controller.orchestrator", "ERROR"),
        ):
            operation = self.load(spec("new", canary=CANARY))

        self.assertEqual(OperationState.NEEDS_ATTENTION, operation.state)
        self.assertEqual("rollback_incomplete", operation.error_code)
        self.assertEqual("new", self.transport.observe("node-a").deployment_id)
        self.assertEqual(("stopped", "unknown"), self.journaled_states("new"))

    def test_unexpected_error_in_the_rollback_is_logged_too(self) -> None:
        with (
            failing_call(self.transport, "start", KeyError("node-q"), times=2),
            self.assertLogs("controller.orchestrator", "ERROR") as logs,
        ):
            operation = self.load(spec("new"))

        self.assertEqual("rollback_incomplete", operation.error_code)
        self.assertIn("in _start_ranks", logs.output[0])
        self.assertIn("in _restore_previous", logs.output[1])

    def test_log_has_the_traceback_without_secrets(self) -> None:
        with (
            failing_call(self.transport, "start", RuntimeError("HF_TOKEN=abc123")),
            self.assertLogs("controller.orchestrator", "ERROR") as logs,
        ):
            self.load(spec("new"))

        self.assertIn("in _start_ranks", logs.output[0])
        self.assertIn("RuntimeError", logs.output[0])
        self.assertNotIn("abc123", logs.output[0])

    def test_unload_and_recovery_end_uncertain(self) -> None:
        for action, submit in (
            (OperationAction.UNLOAD, self.engine.submit_unload),
            (OperationAction.RECOVER, self.engine.submit_recover),
        ):
            target = "old" if action is OperationAction.UNLOAD else spec("old")
            queued, _ = submit(target, idempotency_key=next(self.new_keys))
            with (
                self.subTest(action=action.value),
                failing_call(self.transport, "stop", KeyError("node-a")),
                self.assertLogs("controller.orchestrator", "ERROR"),
            ):
                operation = self.engine.run(queued.id)

                self.assertEqual(OperationState.NEEDS_ATTENTION, operation.state)
                self.assertEqual("internal_error", operation.error_code)
                self.assertEqual(("stopped", "unknown"), self.journaled_states("old"))

    def test_rollback_that_cannot_be_journaled_needs_attention(self) -> None:
        save = self.journal.save_deployment

        def refuse_the_failed_record(record):
            if record.observed_state == "failed":
                raise sqlite3.OperationalError("database or disk is full")
            return save(record)

        self.transport.node("node-a").canary_completion_tokens = 0
        with (
            patch.object(self.journal, "save_deployment", refuse_the_failed_record),
            self.assertLogs("controller.orchestrator", "ERROR"),
        ):
            operation = self.load(spec("new", canary=CANARY))

        self.assertEqual(OperationState.NEEDS_ATTENTION, operation.state)
        self.assertEqual("internal_error", operation.error_code)
        self.assertEqual("old", self.transport.observe("node-a").deployment_id)

    def test_rollback_does_not_begin_without_the_journal(self) -> None:
        full = sqlite3.OperationalError("database or disk is full")
        start = self.transport.start

        def start_and_break_journal(node_id, deployment, assignment):
            journal_writes.start()
            return start(node_id, deployment, assignment)

        journal_writes = patch.object(self.journal, "_write", side_effect=full)
        with (
            patch.object(self.transport, "start", start_and_break_journal),
            self.assertLogs("controller.orchestrator", "ERROR"),
            self.assertRaises(sqlite3.OperationalError),
        ):
            self.load(spec("new"))
        journal_writes.stop()

        self.assertEqual(("start", "node-a", "new"), self.changes_since(0)[-1])
        [operation] = self.journal.list_operations(states=[OperationState.RUNNING])
        self.assertEqual((operation.id,), self.reconcile().completed_operations)
        self.assertEqual(("stopped", "stopped"), self.journaled_states("old"))
        self.assertEqual(("ready", "ready"), self.journaled_states("new"))

    def test_killed_worker_leaves_the_operation_to_the_reconciler(self) -> None:
        with (
            failing_call(self.transport, "start", KeyboardInterrupt()),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.load(spec("new"))

        [operation] = self.journal.list_operations(states=[OperationState.RUNNING])
        self.assertEqual((operation.id,), self.reconcile().needs_attention_operations)


class ClusterPlacementTests(LifecycleTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.use_transport(FakeNodeTransport(fake_nodes("node-a", "node-b")))
        self.cluster = spec("tp", *HEAD_AND_WORKER, post_stop_free=32)

    def test_cluster_starts_worker_before_head(self) -> None:
        self.load_ready(self.cluster)

        self.assertEqual(
            [("start", "node-b", "tp"), ("start", "node-a", "tp")],
            self.changes_since(0),
        )

    def test_cluster_head_start_failure_rolls_back_the_started_worker(self) -> None:
        self.transport.node("node-a").fail_start = True

        operation = self.load(self.cluster)

        self.assertEqual(OperationState.FAILED, operation.state)
        self.assertIsNone(self.transport.observe("node-b").deployment_id)
        self.assertIn(("stop", "node-b", "tp"), self.transport.calls)

    def test_unload_after_the_head_exited_stops_the_worker(self) -> None:
        class HeadScriptStop(FakeNodeTransport):
            """A head-script recipe: only the head's stop script stops the ranks."""

            def stop(self, node_id, deployment_id, **kwargs):
                if node_id != "node-a":
                    return CommandResult(True, "stopped by the head stop script")
                for rank in self.nodes:
                    super().stop(rank, deployment_id, **kwargs)
                return CommandResult(True, "cluster stop script completed")

        self.use_transport(HeadScriptStop(fake_nodes("node-a", "node-b")))
        self.load_ready(self.cluster)
        # The head container exits on its own; the worker rank keeps running.
        FakeNodeTransport.stop(self.transport, "node-a", "tp", timeout_seconds=0)

        operation = self.unload("tp")

        self.assertEqual(OperationState.SUCCEEDED, operation.state)
        self.assertIsNone(self.transport.observe("node-b").deployment_id)

    def test_recovery_resets_an_exact_orphaned_placement(self) -> None:
        for node_id in self.cluster.node_ids:
            self.transport.seed_deployment(
                node_id,
                deployment_id="tp",
                alias="tp-alias",
                memory_bytes=8,
                managed=False,
                endpoint_healthy=False,
            )
        queued, _ = self.engine.submit_recover(self.cluster, idempotency_key="recover")

        operation = self.engine.run(queued.id)

        self.assertEqual(OperationState.SUCCEEDED, operation.state)
        self.assertTrue(operation.result["recovered"])
        for node_id in self.cluster.node_ids:
            self.assertEqual(
                UnitState.STOPPED, self.transport.observe(node_id).unit_state
            )


class LostStopAnswer(FakeNodeTransport):
    """Loses the answer of the first stop, which takes effect late or never."""

    def __init__(self, nodes, *, effect_after: int | None) -> None:
        super().__init__(nodes)
        self.effect_after = effect_after
        self.answer_lost = False
        self.pending_stop = None

    def observe(self, node_id):
        if self.pending_stop is not None and self.effect_after is not None:
            if self.effect_after == 0:
                super().stop(*self.pending_stop, timeout_seconds=0)
                self.pending_stop = None
            else:
                self.effect_after -= 1
        return super().observe(node_id)

    def stop(self, node_id, deployment_id, **options):
        self.pending_stop = None
        if self.answer_lost:
            return super().stop(node_id, deployment_id, **options)
        self.answer_lost = True
        self.pending_stop = (node_id, deployment_id)
        return CommandResult(False, "SSH timed out", "ssh_execution_failed")


class OutageAfterStart(FakeNodeTransport):
    """Starts deployment ``single``, then loses the answer and the node for a while."""

    def __init__(self, nodes, *, lost_observations: float) -> None:
        super().__init__(nodes)
        self.lost_observations = lost_observations
        self.fail_stop = False

    def start(self, node_id, spec, assignment):
        result = super().start(node_id, spec, assignment)
        if spec.deployment_id != "single":
            return result
        self.node(node_id).reachable = False
        self.node(node_id).fail_stop = self.fail_stop
        return CommandResult(
            False, "SSH timed out", "ssh_execution_failed", answer_lost=True
        )

    def observe(self, node_id):
        if not self.node(node_id).reachable:
            self.lost_observations -= 1
            self.node(node_id).reachable = self.lost_observations < 0
        return super().observe(node_id)


class CrossPlacementSwitchTests(LifecycleTestCase):
    """A switch replaces a deployment on every node it uses, never on part."""

    def setUp(self) -> None:
        super().setUp()
        self.use_transport(FakeNodeTransport(fake_nodes("node-a", "node-b")))
        self.cluster = spec("tp", *HEAD_AND_WORKER, post_stop_free=32)
        self.load_ready(self.cluster)
        self.loaded_calls = len(self.transport.calls)
        self.single = spec("single", post_stop_free=32)

    def test_two_node_to_one_node_switch_stops_both_ranks_then_starts_one(
        self,
    ) -> None:
        with patch.object(
            self.journal, "acquire_locks", wraps=self.journal.acquire_locks
        ) as acquire:
            switched = self.load(self.single)

        self.assertEqual(OperationState.SUCCEEDED, switched.state, switched.error_code)
        # The extension and every renewal after it cover both nodes.
        first, *later = [call.args[1] for call in acquire.call_args_list]
        self.assertEqual(("node-a",), first)
        self.assertEqual({("node-a", "node-b")}, set(later))
        self.assertEqual(
            [
                ("drain", "node-a", "tp"),
                ("drain", "node-b", "tp"),
                ("stop", "node-a", "tp"),
                ("stop", "node-b", "tp"),
                ("start", "node-a", "single"),
            ],
            self.changes_since(self.loaded_calls),
        )
        # Release is proven on the extra node before anything starts.
        calls = self.transport.calls[self.loaded_calls :]
        verify_b = max(
            index
            for index, call in enumerate(calls)
            if call[:2] == ("observe", "node-b")
        )
        self.assertLess(verify_b, calls.index(("start", "node-a", "single")))
        self.assertNotIn("canary", [call[0] for call in calls])
        self.assertEqual("single", self.transport.observe("node-a").deployment_id)
        node_b = self.transport.observe("node-b")
        self.assertIsNone(node_b.deployment_id)
        self.assertEqual(32, node_b.free_memory_bytes)
        self.assertEqual(("stopped", "stopped"), self.journaled_states("tp"))
        self.assertEqual(("ready", "ready"), self.journaled_states("single"))
        self.assertEqual(["node-b"], switched.previous_placement["extra_node_ids"])
        self.assertEqual(
            ["node-a", "node-b"], switched.previous_placement["observed_node_ids"]
        )
        self.assertIn(
            "extending_switch_scope",
            [event.code for event in self.journal.events(switched.id)],
        )
        self.assertEqual({}, self.journal.active_locks())

    def test_failed_start_restores_every_rank_of_the_replaced_deployment(
        self,
    ) -> None:
        self.use_transport(FailingNewStart(self.transport.nodes))

        operation = self.load(self.single)

        self.assertEqual(OperationState.FAILED, operation.state)
        self.assertEqual("boom", operation.error_code)
        self.assertEqual("restored", operation.result["rollback"])
        self.assertEqual(
            [
                ("start", "node-a", "single"),
                ("start", "node-b", "tp"),
                ("start", "node-a", "tp"),
            ],
            [call for call in self.transport.calls if call[0] == "start"],
        )
        for node_id in ("node-a", "node-b"):
            self.assertEqual("tp", self.transport.observe(node_id).deployment_id)
        self.assertEqual(("ready", "ready"), self.journaled_states("tp"))
        self.assertEqual(("stopped", "failed"), self.journaled_states("single"))

    def test_lost_stop_answer_restores_the_replaced_deployment(self) -> None:
        cluster = replace(self.cluster, stop_timeout_seconds=20)
        for effect_after in (0, 1, 2, 5, 10, None):
            with self.subTest(effect_after=effect_after):
                self.use_transport(
                    LostStopAnswer(
                        fake_nodes("node-a", "node-b"), effect_after=effect_after
                    ),
                    monotonic=itertools.count().__next__,
                )
                self.load_ready(cluster)
                before = len(self.transport.calls)

                operation = self.load(self.single)

                self.assertEqual(OperationState.FAILED, operation.state)
                self.assertEqual("ssh_execution_failed", operation.error_code)
                self.assertEqual("restored", operation.result["rollback"])
                self.assertEqual(("ready", "ready"), self.journaled_states("tp"))
                for assignment in cluster.assignments:
                    self.assertTrue(
                        self.transport.observe(assignment.node_id).ready_for_assignment(
                            assignment, cluster
                        )
                    )
                # A deployment the stop did not reach keeps serving.
                self.assertEqual(
                    effect_after is not None,
                    ("start", "node-a", "tp") in self.changes_since(before),
                )
                self.unload("tp")

    def switch_with_outage(
        self, lost_observations: float, *, fail_stop: bool = False
    ) -> OperationRecord:
        """Switch from ``tp`` to ``single``, whose node is lost after its start."""
        self.use_transport(
            OutageAfterStart(
                fake_nodes("node-a", "node-b"), lost_observations=lost_observations
            ),
            monotonic=itertools.count().__next__,
        )
        self.load_ready(self.cluster)
        self.transport.fail_stop = fail_stop
        return self.load(replace(self.single, stop_timeout_seconds=20))

    def test_node_that_answers_again_gets_the_replaced_deployment_back(self) -> None:
        for lost_observations in (0, 5):
            with self.subTest(lost_observations=lost_observations):
                operation = self.switch_with_outage(lost_observations)

                self.assertEqual(OperationState.FAILED, operation.state)
                self.assertEqual("ssh_execution_failed", operation.error_code)
                self.assertEqual("restored", operation.result["rollback"])
                self.assertEqual("tp", self.transport.observe("node-a").deployment_id)
                self.assertEqual(("ready", "ready"), self.journaled_states("tp"))
                self.assertEqual(("stopped", "failed"), self.journaled_states("single"))
                self.unload("tp")

    def test_rollback_repeats_a_stop_whose_answer_was_lost(self) -> None:
        stop = self.transport.stop
        answers = iter([False, False])

        def lose_two_answers(node_id, deployment_id, **options):
            result = stop(node_id, deployment_id, **options)
            if deployment_id == "single" and not next(answers, True):
                return CommandResult(False, "SSH timed out", "ssh_execution_failed")
            return result

        self.transport.node("node-a").canary_completion_tokens = 0
        with patch.object(self.transport, "stop", lose_two_answers):
            operation = self.load(spec("single", post_stop_free=32, canary=CANARY))

        self.assertEqual(OperationState.FAILED, operation.state)
        self.assertEqual("restored", operation.result["rollback"])
        self.assertEqual(("stopped", "failed"), self.journaled_states("single"))

    def test_rollback_survives_one_lost_start_answer(self) -> None:
        for takes_effect in (True, False):
            self.transport.node("node-a").canary_completion_tokens = 0
            with (
                self.subTest(takes_effect=takes_effect),
                losing_start_answers(self.transport, None, takes_effect),
            ):
                operation = self.load(spec("single", post_stop_free=32, canary=CANARY))

                self.assertEqual("completion_canary_failed", operation.error_code)
                self.assertEqual("restored", operation.result["rollback"])
                self.assertEqual(("ready", "ready"), self.journaled_states("tp"))

    def test_rollback_waits_for_a_start_that_takes_effect_late(self) -> None:
        for effect_after in (0, 1, 3, 10):
            for serving in (True, False):
                with self.subTest(effect_after=effect_after, serving=serving):
                    self.use_transport(
                        LateStart(
                            fake_nodes("node-a", "node-b"),
                            "single",
                            effect_after=effect_after,
                        ),
                        monotonic=itertools.count().__next__,
                    )
                    if serving:
                        self.load_ready(self.cluster)

                    operation = self.load(replace(self.single, stop_timeout_seconds=20))

                    self.assertEqual(OperationState.FAILED, operation.state)
                    self.assertIsNone(self.transport.pending_start)
                    self.assertEqual(
                        "tp" if serving else None,
                        self.transport.observe("node-a").deployment_id,
                    )
                    self.assertEqual(
                        ("stopped", "failed"), self.journaled_states("single")
                    )
                    self.unload("tp")

    def test_the_wait_before_a_repeated_start_uses_the_newest_answer(self) -> None:
        observed = self.transport.observe("node-a")
        for node_id in self.cluster.node_ids:
            self.transport.stop(node_id, "tp", timeout_seconds=0)
        observe = self.transport.observe
        verifier = PlacementVerifier(
            self.journal,
            self.transport,
            Mock(),
            poll_interval_seconds=0,
            sleeper=Mock(),
            monotonic=lambda: 0,
        )

        def start_meanwhile(node_id):
            if node_id == "node-b" and observe("node-a").deployment_id is None:
                self.transport.seed_deployment(
                    "node-a", deployment_id="tp", alias="tp-alias"
                )
            return observe(node_id)

        with patch.object(self.transport, "observe", start_meanwhile):
            self.assertTrue(
                verifier.wait_idle_or_running("operation", self.cluster, "node-a")
            )

        failed = replace(
            observed,
            unit_state=UnitState.FAILED,
            facts={"evidence": {"tp": {"launcher_failed": True}}},
        )
        with (
            patch.object(self.transport, "observe", return_value=failed),
            self.assertRaises(VerificationFailed) as raised,
        ):
            verifier.wait_idle_or_running("operation", self.cluster, "node-a")
        self.assertEqual("cluster_launcher_failed", raised.exception.code)

    def test_no_restore_beside_a_deployment_that_may_still_run(self) -> None:
        for lost_observations, fail_stop in ((float("inf"), False), (5, True)):
            with self.subTest(lost_observations=lost_observations):
                operation = self.switch_with_outage(
                    lost_observations, fail_stop=fail_stop
                )

                self.assertEqual(OperationState.NEEDS_ATTENTION, operation.state)
                self.assertEqual("rollback_incomplete", operation.error_code)
                self.assertIn(
                    "could not stop single on node-a", operation.error_message
                )
                self.assertIn(
                    "tp was not started again, because node-a may still run it "
                    "or another model.",
                    operation.error_message,
                )
                self.assertEqual([], self.transport.node("node-a").started_beside)
                self.assertEqual(("ready", "unknown"), self.journaled_states("tp"))
                self.assertEqual(
                    ("stopped", "unknown"), self.journaled_states("single")
                )
                self.transport.node("node-a").reachable = True
                self.transport.node("node-a").fail_stop = False
                self.unload("single")

    def test_a_killed_restore_does_not_leave_the_deployment_stopped(self) -> None:
        start = self.transport.start

        def kill_the_restore(node_id, spec, assignment):
            if spec.deployment_id == "single":
                return CommandResult(False, "simulated start failure", "start_failed")
            start(node_id, spec, assignment)
            raise KeyboardInterrupt

        with (
            patch.object(self.transport, "start", kill_the_restore),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.load(self.single)
        for node in self.transport.nodes.values():
            node.reachable = False
        self.reconcile()

        self.assertEqual(("ready", "unknown"), self.journaled_states("tp"))

    def test_unproven_stop_leaves_the_replaced_deployment_unknown(self) -> None:
        def lose_the_node(node_id, *_args, **_options):
            self.transport.node(node_id).reachable = False
            return CommandResult(False, "SSH connection lost", "ssh_execution_failed")

        with patch.object(self.transport, "stop", lose_the_node):
            operation = self.load(self.single)

        self.assertEqual(OperationState.NEEDS_ATTENTION, operation.state)
        self.assertEqual("rollback_incomplete", operation.error_code)
        self.assertEqual(("ready", "unknown"), self.journaled_states("tp"))

    def test_rollback_stops_no_worker_whose_head_may_still_run(self) -> None:
        self.use_transport(self.transport, monotonic=itertools.count().__next__)
        self.load_ready(replace(self.cluster, stop_timeout_seconds=5))

        stop = self.transport.stop

        def lose_the_head(node_id, *args, **options):
            if node_id != "node-a":
                return stop(node_id, *args, **options)
            self.transport.node(node_id).reachable = False
            return CommandResult(False, "The node did not answer.", "stop_failed")

        with patch.object(self.transport, "stop", side_effect=lose_the_head) as stops:
            operation = self.load(self.single)

        self.assertEqual("rollback_incomplete", operation.error_code)
        self.assertEqual({"node-a"}, {call.args[0] for call in stops.mock_calls})
        self.transport.node("node-a").reachable = True
        self.reconcile()
        self.assertEqual(("ready", "ready"), self.journaled_states("tp"))

    def test_replaced_deployment_is_unknown_when_its_rollback_cannot_begin(
        self,
    ) -> None:
        with (
            refuse_the_rollback(self.journal),
            self.assertLogs("controller.orchestrator", "ERROR"),
        ):
            operation = self.load(spec("single", post_stop_free=33))

        self.assertEqual("rollback_incomplete", operation.error_code)
        self.assertIsNone(self.transport.observe("node-a").deployment_id)
        self.assertEqual(("ready", "unknown"), self.journaled_states("tp"))

    def test_leftover_rank_is_not_restarted_beside_another_model(self) -> None:
        # Only the worker of tp is left, and another model uses the head's node.
        self.transport.stop("node-a", "tp", timeout_seconds=0)
        self.load_ready(self.single)

        # node-b comes first, so tp is stopped first, which node-a refuses.
        operation = self.load(
            spec(
                "new",
                NodeAssignment("node-b", "head"),
                NodeAssignment("node-a", "worker"),
            )
        )

        self.assertEqual("rollback_incomplete", operation.error_code)
        self.assertIn(
            "tp was not started again, because node-a may still run it or another "
            "model.",
            operation.error_message,
        )
        self.assertEqual("single", self.transport.observe("node-a").deployment_id)
        self.assertEqual(("ready", "ready"), self.journaled_states("single"))
        self.assertEqual(("ready", "unknown"), self.journaled_states("tp"))

    def test_unreleased_memory_restores_the_replaced_deployment(self) -> None:
        operation = self.load(spec("single", post_stop_free=33))

        self.assertEqual(OperationState.FAILED, operation.state)
        self.assertEqual("memory_release_unverified", operation.error_code)
        self.assertEqual("restored", operation.result["rollback"])
        self.assertNotIn(("start", "node-a", "single"), self.transport.calls)
        self.assertEqual("tp", self.transport.observe("node-a").deployment_id)
        self.assertEqual("tp", self.transport.observe("node-b").deployment_id)
        self.assertEqual(("ready", "ready"), self.journaled_states("tp"))

    def test_load_settles_the_wish_for_a_deployment_that_no_longer_runs(self) -> None:
        whole = spec("whole", *self.cluster.assignments)
        for new, observed in ((whole, "stopped"), (self.single, "unknown")):
            with self.subTest(new=new.deployment_id):
                self.load_ready(self.cluster)
                for node_id in self.cluster.node_ids:
                    self.transport.stop(node_id, "tp", timeout_seconds=0)

                self.transport.node("node-a").fail_start = True
                self.load(new)
                self.assertEqual(("ready", "ready"), self.journaled_states("tp"))

                self.transport.node("node-a").fail_start = False
                self.load_ready(new)
                self.assertEqual(("stopped", observed), self.journaled_states("tp"))
                self.reconcile()
                self.assertEqual(("stopped", "stopped"), self.journaled_states("tp"))
                self.unload(new.deployment_id)

    def test_load_leaves_a_deployment_on_other_nodes_alone(self) -> None:
        self.unload("tp")
        elsewhere = spec("elsewhere", NodeAssignment("node-b", "single"))
        self.load_ready(elsewhere)
        self.transport.stop("node-b", "elsewhere", timeout_seconds=0)

        self.load_ready(self.single)

        self.assertEqual(("ready", "ready"), self.journaled_states("elsewhere"))

    def test_confirmed_stop_is_not_awaited_again(self) -> None:
        clock = itertools.count()
        self.use_transport(self.transport, monotonic=clock.__next__)
        self.load_ready(replace(self.cluster, stop_timeout_seconds=50))
        # The replaced deployment stops but never proves its memory released.
        self.transport.node("node-b").baseline_free_memory_bytes = 31
        started = next(clock)

        operation = self.load(self.single)

        self.assertEqual("memory_release_unverified", operation.error_code)
        self.assertEqual("restored", operation.result["rollback"])
        self.assertLess(next(clock) - started, 100)

    def test_replaced_deployment_stops_within_its_own_timeout(self) -> None:
        self.load_ready(replace(self.cluster, stop_timeout_seconds=300))

        with patch.object(
            self.transport, "stop", side_effect=self.transport.stop
        ) as stop:
            self.load_ready(replace(self.single, stop_timeout_seconds=120))

        self.assertEqual(
            [300, 300], [call.kwargs["timeout_seconds"] for call in stop.mock_calls]
        )

    def test_lease_held_on_the_extra_node_refuses_before_any_mutation(self) -> None:
        other, _ = self.journal.create_or_get_operation(
            action=OperationAction.RECONCILE,
            idempotency_key="holds-node-b",
            request={"kind": "reconcile"},
            node_ids=["node-b"],
        )
        self.journal.acquire_locks(other.id, ["node-b"], cluster=False)

        operation = self.load(self.single)

        self.assertEqual(OperationState.FAILED, operation.state)
        self.assertEqual("operation_locked", operation.error_code)
        self.assertEqual([], self.changes_since(self.loaded_calls))
        self.assertIsNone(operation.previous_placement)
        for node_id in ("node-a", "node-b"):
            self.assertEqual("tp", self.transport.observe(node_id).deployment_id)
        self.assertEqual(("ready", "ready"), self.journaled_states("tp"))
        self.assertEqual({"node:node-b": other.id}, self.journal.active_locks())

    def test_unmanaged_process_on_the_extra_node_is_refused_and_never_stopped(
        self,
    ) -> None:
        self.transport.seed_deployment(
            "node-b", deployment_id="foreign", alias="foreign", managed=False
        )

        operation = self.load(self.single)

        self.assertEqual(OperationState.FAILED, operation.state)
        self.assertEqual("unmanaged_conflict", operation.error_code)
        self.assertIn("node-b", operation.error_message)
        self.assertEqual([], self.changes_since(self.loaded_calls))
        self.assertEqual("foreign", self.transport.observe("node-b").deployment_id)
        self.assertEqual("tp", self.transport.observe("node-a").deployment_id)

    def test_switch_refuses_when_replaced_deployment_cannot_stop_everywhere(
        self,
    ) -> None:
        other = spec("other", NodeAssignment("node-b"))
        stray = spec(
            "stray",
            NodeAssignment("node-a", "head"),
            NodeAssignment("node-z", "worker"),
        )
        cases = {
            "worker node owned by another deployment": ("node-b", other),
            "worker node not configured": ("node-a", stray),
        }
        for name, (node_id, occupant) in cases.items():
            with self.subTest(name):
                self.transport.seed_deployment(
                    node_id,
                    deployment_id=occupant.deployment_id,
                    alias=occupant.expected_alias,
                )
                self.journal.save_deployment(
                    replace(
                        self.journal.get_deployment("tp"),
                        id=occupant.deployment_id,
                        profile_id=occupant.profile_id,
                        expected_alias=occupant.expected_alias,
                        node_ids=occupant.node_ids,
                        spec=occupant.to_dict(),
                    )
                )

                operation = self.load(self.single)

                self.assertEqual(OperationState.FAILED, operation.state)
                self.assertEqual("partial_cluster_conflict", operation.error_code)
                self.assertEqual([], self.changes_since(self.loaded_calls))
                self.assertEqual({}, self.journal.active_locks())


class ReconciliationTests(LifecycleTestCase):
    def test_restart_does_not_complete_unload_with_alias_or_low_memory(self) -> None:
        self.load_ready(spec("dep-a", post_stop_free=32))
        baseline = NodeObservation("node-a", True, 32, unit_state=UnitState.STOPPED)
        for observed in (
            replace(baseline, served_aliases=("dep-a-alias",)),
            replace(baseline, free_memory_bytes=1),
        ):
            with (
                self.subTest(observed=observed),
                patch.object(self.transport, "observe", return_value=observed),
            ):
                operation, _ = self.engine.submit_unload(
                    "dep-a", idempotency_key=next(self.new_keys)
                )
                self.journal.claim_operation(operation.id)
                self.assertEqual(
                    (operation.id,), self.reconcile().needs_attention_operations
                )

    def test_interrupted_load_completes_when_observation_proves_it(self) -> None:
        operation, _ = self.engine.submit_load(
            spec("recover"), idempotency_key="interrupted"
        )
        self.journal.claim_operation(operation.id)
        self.transport.seed_deployment(
            "node-a", deployment_id="recover", alias="recover-alias"
        )

        self.assertEqual((operation.id,), self.reconcile().completed_operations)
        self.assertEqual(
            OperationState.SUCCEEDED, self.journal.get_operation(operation.id).state
        )

    def test_interrupted_load_without_a_deployment_spec_needs_attention(self) -> None:
        # Maintenance tooling journals loads whose request has no spec.
        operation, _ = self.journal.create_or_get_operation(
            action=OperationAction.LOAD,
            idempotency_key="external-load",
            request={"note": "maintenance window"},
            node_ids=("node-a",),
        )
        self.journal.claim_operation(operation.id)

        self.assertEqual((operation.id,), self.reconcile().needs_attention_operations)
        self.assertEqual(
            OperationState.NEEDS_ATTENTION,
            self.journal.get_operation(operation.id).state,
        )

    def test_a_restart_completes_the_reconcile_it_interrupted(self) -> None:
        operation, _ = self.journal.create_or_get_operation(
            action=OperationAction.RECONCILE,
            idempotency_key="interrupted-reconcile",
            request={},
            node_ids=("node-a",),
        )
        self.journal.claim_operation(operation.id)

        self.assertEqual((operation.id,), self.reconcile().completed_operations)
        self.assertEqual(
            OperationState.SUCCEEDED, self.journal.get_operation(operation.id).state
        )

    def test_stopped_history_stays_stopped_under_a_known_replacement(self) -> None:
        self.load_ready(spec("old"))
        self.assertEqual(OperationState.SUCCEEDED, self.unload("old").state)
        self.load_ready(spec("new"))

        report = self.reconcile()

        self.assertEqual(("stopped", "stopped"), self.journaled_states("old"))
        self.assertEqual(("ready", "ready"), self.journaled_states("new"))
        self.assertEqual(("old",), report.stopped_deployments)
        self.assertEqual((), report.unmanaged_nodes)

    def test_stopped_history_is_unknown_under_an_unmanaged_replacement(self) -> None:
        for name, managed in (("foreign", False), ("foreign", True), ("known", False)):
            with self.subTest(name=name, managed=managed):
                self.load_ready(spec("known"), spec("old"))
                self.assertEqual(OperationState.SUCCEEDED, self.unload("old").state)
                self.transport.seed_deployment(
                    "node-a", deployment_id=name, alias=name, managed=managed
                )

                report = self.reconcile()

                self.assertEqual(("stopped", "unknown"), self.journaled_states("old"))
                self.assertIn("old", report.uncertain_deployments)
                self.assertEqual(("node-a",), report.unmanaged_nodes)
                self.transport.stop("node-a", name, timeout_seconds=0)

    def test_every_trace_that_refuses_a_load_is_reported_unmanaged(self) -> None:
        idle = NodeObservation("node-a", True, 32, unit_state=UnitState.STOPPED)
        for trace in (
            {"unit_state": UnitState.RUNNING},
            {"endpoint_healthy": True},
            {"active_alias": "foreign"},
            {"served_aliases": ("foreign",)},
            {"deployment_id": "unknown", "managed": True},
        ):
            with (
                self.subTest(trace=trace),
                patch.object(
                    self.transport, "observe", return_value=replace(idle, **trace)
                ),
            ):
                self.assertEqual(("node-a",), self.reconcile().unmanaged_nodes)
                self.assertIn(
                    self.load(spec("wanted")).error_code,
                    {"unmanaged_conflict", "unknown_managed_conflict"},
                )

    def test_an_unobserved_node_proves_nothing_about_a_stopped_deployment(self) -> None:
        self.use_transport(FakeNodeTransport(fake_nodes("node-a", "node-b")))
        self.load_ready(spec("tp", *HEAD_AND_WORKER))
        self.unload("tp")
        node_b = self.transport.node("node-b")

        def switch_off() -> None:
            node_b.reachable = False

        def remove() -> None:
            del self.transport.nodes["node-b"]

        for lose_the_node in (switch_off, remove):
            lose_the_node()
            for other in (None, "single"):
                with self.subTest(lose_the_node.__name__, other=other):
                    if other:
                        self.load_ready(spec(other))
                    self.reconcile()
                    self.assertEqual(
                        ("stopped", "stopped"), self.journaled_states("tp")
                    )
                    if other:
                        self.unload(other)

        self.transport.seed_deployment("node-a", deployment_id="tp", alias="tp-alias")
        self.reconcile()
        self.assertEqual(("stopped", "unknown"), self.journaled_states("tp"))

    def test_an_unobserved_node_leaves_a_running_deployment_unknown(self) -> None:
        self.use_transport(FakeNodeTransport(fake_nodes("node-a", "node-b")))
        self.load_ready(spec("tp", *HEAD_AND_WORKER))
        for node_id in ("node-a", "node-b"):
            self.transport.stop(node_id, "tp", timeout_seconds=0)
        self.transport.node("node-b").reachable = False

        self.reconcile()

        self.assertEqual(("ready", "unknown"), self.journaled_states("tp"))

    def test_unload_names_a_node_that_is_no_longer_configured(self) -> None:
        self.use_transport(FakeNodeTransport(fake_nodes("node-a", "node-b")))
        self.load_ready(spec("tp", *HEAD_AND_WORKER))
        del self.transport.nodes["node-b"]

        operation = self.unload("tp")

        self.assertEqual(OperationState.FAILED, operation.state)
        self.assertEqual("node_not_configured", operation.error_code)
        self.assertIn("node-b", operation.error_message)
        self.assertEqual("tp", self.transport.observe("node-a").deployment_id)
        self.assertEqual(("ready", "ready"), self.journaled_states("tp"))

    def test_known_replacement_settles_a_stale_ready_intent(self) -> None:
        self.load_ready(spec("old"), spec("new"))
        # Journals written before switches recorded replaced deployments as
        # stopped still hold this stale history.
        self.journal.save_deployment(
            replace(
                self.journal.get_deployment("old"),
                desired_state="ready",
                observed_state="ready",
            )
        )

        report = self.reconcile()

        self.assertEqual(("old",), report.stopped_deployments)
        self.assertEqual(("new",), report.ready_deployments)
        self.assertEqual((), report.uncertain_deployments)
        self.assertEqual(("stopped", "stopped"), self.journaled_states("old"))

    def test_deployment_that_stopped_on_its_own_keeps_its_ready_intent(self) -> None:
        self.load_ready(spec("loaded"))
        self.transport.stop("node-a", "loaded", timeout_seconds=0)

        report = self.reconcile()

        self.assertEqual(("loaded",), report.stopped_deployments)
        # Nothing replaced it, so the operator's intent stays visible as drift.
        self.assertEqual(("ready", "stopped"), self.journaled_states("loaded"))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
