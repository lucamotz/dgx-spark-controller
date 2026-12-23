# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""The cluster update run against fake nodes and a fake update helper."""

from __future__ import annotations

import itertools
import math
import sqlite3
import tempfile
import unittest
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

from lifecycle_fakes import (
    CANARY,
    HEAD_AND_WORKER,
    LifecycleTestCase,
    failing_call,
    fake_nodes,
    losing_start_answers,
    spec,
)

from controller.operations import OperationAction, OperationRecord, OperationState
from controller.resources import safe_text
from controller.transport.base import CommandResult, PreflightCheck
from controller.transport.fake import FakeNodeTransport
from controller.updates.engine import ClusterUpdateEngine
from controller.updates.node_reports import NodeFacts
from controller.updates.nodeops import FakeUpdateNodeOps, UpdateNodeError
from controller.updates.relay import UpdateRelay
from controller.updates.settings import UpdateSettings

LOST_ANSWER = CommandResult(
    False, "The node did not answer on the network.", "ssh_execution_failed"
)


class ClusterUpdateTests(LifecycleTestCase):
    """A cluster update downloads while serving, then installs and restores."""

    def setUp(self) -> None:
        super().setUp()
        self.use_transport(FakeNodeTransport(fake_nodes("node-a", "node-b")))
        self.cluster = spec("tp", *HEAD_AND_WORKER, post_stop_free=32, canary=CANARY)
        self.load_ready(self.cluster)
        self.updates = FakeUpdateNodeOps(("node-a", "node-b"), helper="ready")
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.relay = UpdateRelay(Path(cache.name))
        self.updater = self.make_updater()

    def make_updater(self, **options: Any) -> ClusterUpdateEngine:
        return ClusterUpdateEngine(
            self.journal,
            self.engine,
            self.transport,
            self.updates,
            self.relay,
            UpdateSettings,
            frozenset,
            **{"poll_seconds": 0, "sleeper": lambda _seconds: None, **options},
        )

    def update(self) -> OperationRecord:
        operation, _ = self.journal.create_or_get_operation(
            action=OperationAction.UPDATE,
            idempotency_key=next(self.new_keys),
            request={"node_ids": ["node-a", "node-b"]},
            node_ids=("node-a", "node-b"),
        )
        return self.updater.run(operation.id)

    def assertReadable(self, operation: OperationRecord) -> None:  # noqa: N802
        """The browser shows every event, message and remediation unredacted."""
        texts = [event.message for event in self.journal.events(operation.id)]
        texts += [operation.error_message or "", operation.remediation or ""]
        for text in filter(None, texts):
            self.assertEqual(text, safe_text(text))

    def serving(self) -> bool:
        return self.transport.observe("node-a").ready_for("tp", "tp-alias")

    def test_downloads_while_serving_then_installs_reboots_and_restores(self) -> None:
        serving_at: dict[str, bool] = {}
        start_run = self.updates.start_run

        def record(node_id, mode):
            serving_at.setdefault(mode, self.serving())
            return start_run(node_id, mode)

        self.updates.start_run = record
        boot_ids = {
            node_id: node.boot_id for node_id, node in self.updates.nodes.items()
        }

        operation = self.update()

        self.assertEqual(
            OperationState.SUCCEEDED, operation.state, operation.error_message
        )
        self.assertEqual({"download": True, "apply": False}, serving_at)
        self.assertTrue(self.serving())
        for node_id, node in self.updates.nodes.items():
            self.assertNotEqual(boot_ids[node_id], node.boot_id)
        self.assertEqual(["tp"], operation.result["restored_deployments"])
        self.assertTrue(all(node["rebooted"] for node in operation.result["nodes"]))
        self.assertTrue(operation.result["completion_canary"]["passed"])
        starts = [call[1] for call in self.transport.calls if call[0] == "start"]
        self.assertEqual(["node-b", "node-a"], starts[-2:])
        self.assertReadable(operation)

    def test_up_to_date_cluster_keeps_serving_untouched(self) -> None:
        for node in self.updates.nodes.values():
            node.packages = node.firmware = 0
            node.reboot_required = False
        before = len(self.transport.calls)

        operation = self.update()

        self.assertEqual(OperationState.SUCCEEDED, operation.state)
        self.assertTrue(operation.result["up_to_date"])
        self.assertEqual([], self.changes_since(before))
        self.assertTrue(self.serving())
        # Nothing was downloaded, installed or rebooted.
        self.assertEqual([("node-a", "check"), ("node-b", "check")], self.updates.calls)

    def test_an_update_ends_after_its_relay_tunnels_closed(self) -> None:
        for node in self.updates.nodes.values():
            node.packages = node.firmware = 0
        finish = self.journal.finish
        relay_open = []

        def record(operation_id, **outcome):
            relay_open.append(self.updates.relay_open)
            return finish(operation_id, **outcome)

        self.journal.finish = record

        self.assertTrue(self.update().result["up_to_date"])
        self.assertEqual([False], relay_open)

    def test_failed_download_fails_before_the_deployment_stops(self) -> None:
        self.updates.nodes["node-b"].fail_step["download"] = "apt-download"

        operation = self.update()

        self.assertEqual(OperationState.FAILED, operation.state)
        self.assertEqual("update_download_failed", operation.error_code)
        self.assertTrue(self.serving())
        self.assertReadable(operation)

    def test_failed_install_reboots_only_the_nodes_that_installed(self) -> None:
        self.updates.nodes["node-b"].fail_step["apply"] = "apt-upgrade"

        operation = self.update()

        self.assertEqual(OperationState.NEEDS_ATTENTION, operation.state)
        self.assertEqual("update_install_failed", operation.error_code)
        self.assertIn(("node-a", "reboot"), self.updates.calls)
        self.assertNotIn(("node-b", "reboot"), self.updates.calls)
        self.assertEqual(["tp"], operation.result["restored_deployments"])
        self.assertTrue(self.serving())
        self.assertReadable(operation)

    def hide_install_result(self, hidden: str) -> None:
        """Let one node report an install without readable counts."""
        run_status = self.updates.run_status

        def hide(node_id):
            status = run_status(node_id)
            if (node_id, status.mode) != (hidden, "apply"):
                return status
            return replace(status, packages=None, firmware=None, reboot_required=None)

        self.updates.run_status = hide

    def test_an_install_without_a_readable_result_is_not_a_success(self) -> None:
        self.hide_install_result("node-b")

        operation = self.update()

        self.assertEqual(OperationState.NEEDS_ATTENTION, operation.state)
        self.assertEqual("update_install_failed", operation.error_code)
        self.assertIn("node-b", operation.error_message)
        self.assertIn("in a maintenance window", operation.remediation)
        self.assertIn(("node-a", "reboot"), self.updates.calls)
        self.assertNotIn(("node-b", "reboot"), self.updates.calls)
        self.assertTrue(self.serving())
        self.assertReadable(operation)

    def test_a_failed_and_an_unreadable_install_are_both_named(self) -> None:
        self.updates.nodes["node-a"].fail_step["apply"] = "apt-upgrade"
        self.hide_install_result("node-b")

        operation = self.update()

        self.assertEqual("update_install_failed", operation.error_code)
        self.assertIn("failed on node-a.", operation.error_message)
        self.assertIn("without a readable result on node-b.", operation.error_message)
        self.assertIn("fix the node's package state", operation.remediation)
        self.assertIn("in a maintenance window", operation.remediation)
        self.assertReadable(operation)

    def test_a_node_whose_probe_fails_is_named_with_the_reason(self) -> None:
        facts = self.updates.facts
        reason = "Host key verification failed."
        self.updates.facts = lambda node_id: (
            NodeFacts(node_id, reachable=False, message=reason)
            if node_id == "node-b"
            else facts(node_id)
        )

        operation = self.update()

        self.assertEqual(OperationState.FAILED, operation.state)
        self.assertEqual("node_unreachable", operation.error_code)
        self.assertEqual(
            f"The state of node-b could not be read: {reason}", operation.error_message
        )
        self.assertNotIn("Install the update helper", operation.remediation)
        self.assertTrue(self.serving())
        self.assertReadable(operation)

    def test_a_node_without_an_observation_is_named_with_the_reason(self) -> None:
        self.transport.node("node-b").reachable = False

        operation = self.update()

        self.assertEqual("node_unreachable", operation.error_code)
        self.assertEqual(
            "The state of node-b could not be read: simulated SSH loss.",
            operation.error_message,
        )
        self.assertReadable(operation)

    def test_a_failed_check_gets_advice_that_fits_its_cause(self) -> None:
        for code, advice in (
            ("node_unreachable", "the connection to the node and the update source"),
            ("update_check_failed", "free disk space and its apt sources"),
            ("update_running", "Wait until"),
            ("systemd_unavailable", "Check systemd on the node"),
            ("apt_update_failed", "Check the update source"),
        ):

            def fail(node_id, code=code):
                raise UpdateNodeError(code, "The check failed.")

            self.updates.check = fail
            with self.subTest(code):
                operation = self.update()
                self.assertEqual(code, operation.error_code)
                self.assertIn(advice, operation.remediation)
                self.assertReadable(operation)

    def test_install_that_cannot_start_still_restores(self) -> None:
        start_run = self.updates.start_run

        def refuse_apply_on_b(node_id, mode):
            if (node_id, mode) == ("node-b", "apply"):
                raise UpdateNodeError("node_unreachable", "connection reset")
            return start_run(node_id, mode)

        self.updates.start_run = refuse_apply_on_b

        operation = self.update()

        self.assertEqual("update_install_failed", operation.error_code)
        self.assertNotIn(("node-b", "reboot"), self.updates.calls)
        self.assertTrue(self.serving())

    def test_refused_reboot_still_restores(self) -> None:
        reboot = self.updates.reboot

        def refuse_on_b(node_id, boot_id):
            if node_id == "node-b":
                raise UpdateNodeError("reboot_failed", "busy")
            return reboot(node_id, boot_id)

        self.updates.reboot = refuse_on_b

        operation = self.update()

        self.assertEqual(OperationState.NEEDS_ATTENTION, operation.state)
        self.assertEqual("node_reboot_refused", operation.error_code)
        self.assertEqual(["tp"], operation.result["restored_deployments"])
        self.assertTrue(self.serving())
        self.assertReadable(operation)

    def lose_reboot_answers_of_b(self, *arrived: bool) -> None:
        """Lose node-b's next answers, to requests that arrived there or not."""
        reboot, remaining = self.updates.reboot, list(arrived)

        def lose(node_id, boot_id):
            if node_id != "node-b" or not remaining:
                return reboot(node_id, boot_id)
            if remaining.pop(0):
                reboot(node_id, boot_id)
                self.updates.nodes[node_id].rebooting_polls = 2
            raise UpdateNodeError("node_unreachable", "The connection was lost.")

        self.updates.reboot = lose

    def test_a_reboot_whose_answer_was_lost_is_followed(self) -> None:
        self.lose_reboot_answers_of_b(True)

        operation = self.update()

        self.assertEqual(OperationState.SUCCEEDED, operation.state)
        self.assertTrue(all(node["rebooted"] for node in operation.result["nodes"]))
        self.assertEqual(1, self.updates.calls.count(("node-b", "reboot")))
        self.assertTrue(self.serving())

    def test_a_reboot_request_that_never_arrived_is_repeated_and_reported_once(
        self,
    ) -> None:
        self.lose_reboot_answers_of_b(False, False)

        operation = self.update()

        self.assertEqual(OperationState.SUCCEEDED, operation.state)
        self.assertEqual(1, self.updates.calls.count(("node-b", "reboot")))
        codes = [event.code for event in self.journal.events(operation.id)]
        self.assertEqual(1, codes.count("reboot_answer_lost"))
        self.assertReadable(operation)

    def test_a_probe_that_hangs_until_the_reboot_does_not_delay_it(self) -> None:
        # A new GPU driver can block nvidia-smi until the node reboots.
        facts = self.updates.facts

        def hang_after_the_install(node_id):
            node = self.updates.nodes[node_id]
            if node.run.mode == "apply" and node.run.boot_id == node.boot_id:
                return NodeFacts(node_id, reachable=False, message="timed out")
            return facts(node_id)

        self.updates.facts = hang_after_the_install

        operation = self.update()

        self.assertEqual(OperationState.SUCCEEDED, operation.state)
        self.assertTrue(all(node["rebooted"] for node in operation.result["nodes"]))

    def test_a_node_that_restarted_before_its_install_is_still_rebooted(self) -> None:
        start_run = self.updates.start_run

        def restart_b_before_the_install(node_id, mode):
            if (node_id, mode) == ("node-b", "apply"):
                self.updates.nodes[node_id].boot_id = str(uuid.uuid4())
            return start_run(node_id, mode)

        self.updates.start_run = restart_b_before_the_install

        operation = self.update()

        self.assertEqual(OperationState.SUCCEEDED, operation.state)
        self.assertIn(("node-b", "reboot"), self.updates.calls)

    def test_nothing_is_restored_while_a_node_may_still_reboot(self) -> None:
        self.updater = self.make_updater(reboot_timeout_seconds=0)
        self.lose_reboot_answers_of_b(True)

        operation = self.update()

        self.assertEqual("node_reboot_timeout", operation.error_code)
        self.assertIn(
            "node-b did not confirm its reboot request", operation.error_message
        )
        self.assertNotIn("did not come back", operation.error_message)
        self.assertEqual([], operation.result["restored_deployments"])
        self.assertEqual(("ready", "stopped"), self.journaled_states("tp"))
        self.assertReadable(operation)

    def test_the_reboot_timeout_counts_from_the_accepted_request(self) -> None:
        clock = [0.0]

        def advance(seconds):
            clock[0] += seconds

        self.updater = self.make_updater(
            reboot_timeout_seconds=30,
            poll_seconds=10,
            sleeper=advance,
            monotonic=lambda: clock[0],
        )
        # Accepted after 20 seconds, then away for 20 more.
        self.lose_reboot_answers_of_b(False, False)
        self.updates.reboot_polls = 2

        self.assertEqual(OperationState.SUCCEEDED, self.update().state)

    def test_apply_whose_start_answer_was_lost_is_followed(self) -> None:
        start_run = self.updates.start_run

        def lose_answer_on_b(node_id, mode):
            status = start_run(node_id, mode)
            if (node_id, mode) == ("node-b", "apply"):
                raise UpdateNodeError("node_unreachable", "connection reset")
            return status

        self.updates.start_run = lose_answer_on_b

        operation = self.update()

        self.assertEqual(OperationState.SUCCEEDED, operation.state)
        self.assertIn(("node-b", "reboot"), self.updates.calls)

    def start_apply_on_b_late(self, **early: str) -> None:
        """Lose the answer to node-b's apply; its run is up after one wait.

        Until then its helper reports its last run, changed by ``early``.
        """
        start_run, waiting = self.updates.start_run, []

        def lose_answer_on_b(node_id, mode):
            if (node_id, mode) != ("node-b", "apply"):
                return start_run(node_id, mode)
            node = self.updates.nodes[node_id]
            node.run = replace(node.run, **early)
            waiting.append((node_id, mode))
            raise UpdateNodeError("node_unreachable", "connection reset")

        def sleep(_seconds):
            if waiting:
                start_run(*waiting.pop())

        self.updates.start_run = lose_answer_on_b
        # Node-a's install outlasts the wait, so a restore would meet node-b's.
        self.updates.polls_per_run = 2
        self.updater = self.make_updater(sleeper=sleep)

    def assert_install_on_b_is_followed(self) -> None:
        run_at_restore = []
        start = self.transport.start

        def record(*args, **options):
            run_at_restore.append(self.updates.nodes["node-b"].run.state)
            return start(*args, **options)

        self.transport.start = record

        operation = self.update()

        self.assertEqual(["succeeded", "succeeded"], run_at_restore)
        self.assertEqual(OperationState.SUCCEEDED, operation.state)
        self.assertIn(("node-b", "reboot"), self.updates.calls)

    def test_an_apply_asked_for_before_its_unit_exists_is_followed(self) -> None:
        self.start_apply_on_b_late(mode="apply", state="interrupted")
        self.assert_install_on_b_is_followed()

    def test_an_apply_asked_for_before_its_state_is_saved_is_followed(self) -> None:
        self.start_apply_on_b_late()
        self.assert_install_on_b_is_followed()

    def test_an_apply_that_stays_interrupted_is_a_failed_install(self) -> None:
        start_run = self.updates.start_run

        def crash_on_b(node_id, mode):
            if (node_id, mode) != ("node-b", "apply"):
                return start_run(node_id, mode)
            node = self.updates.nodes[node_id]
            node.run = replace(node.run, mode=mode, state="interrupted")
            raise UpdateNodeError("node_unreachable", "connection reset")

        self.updates.start_run = crash_on_b

        operation = self.update()

        self.assertEqual("update_install_failed", operation.error_code)
        self.assertNotIn(("node-b", "reboot"), self.updates.calls)
        self.assertTrue(self.serving())

    def silence_b_at_its_apply(self, polls: float, *, arrived: bool) -> None:
        """Lose the answers to node-b's apply and to its next ``polls`` status calls."""
        start_run, run_status = self.updates.start_run, self.updates.run_status
        silent = 0.0

        def lose_answer_on_b(node_id, mode):
            nonlocal silent
            if (node_id, mode) != ("node-b", "apply"):
                return start_run(node_id, mode)
            silent = polls
            if arrived:
                start_run(node_id, mode)
            raise UpdateNodeError("node_unreachable", "connection reset")

        def stay_silent_on_b(node_id):
            nonlocal silent
            if node_id == "node-b" and silent:
                silent -= 1
                raise UpdateNodeError("node_unreachable", "no route to host")
            return run_status(node_id)

        self.updates.start_run = lose_answer_on_b
        self.updates.run_status = stay_silent_on_b

    def test_an_apply_on_a_node_that_goes_silent_is_followed(self) -> None:
        self.silence_b_at_its_apply(3, arrived=True)
        self.assert_install_on_b_is_followed()

    def test_an_apply_that_never_reached_a_silent_node_is_a_failed_install(
        self,
    ) -> None:
        self.silence_b_at_its_apply(3, arrived=False)

        operation = self.update()

        self.assertEqual("update_install_failed", operation.error_code)
        self.assertNotIn(("node-b", "reboot"), self.updates.calls)
        self.assertTrue(self.serving())

    def test_nothing_is_restored_while_a_silent_node_may_install(self) -> None:
        clock = [0.0]

        def advance(seconds):
            clock[0] += seconds

        self.updater = self.make_updater(
            install_timeout_seconds=30,
            poll_seconds=10,
            sleeper=advance,
            monotonic=lambda: clock[0],
        )
        self.silence_b_at_its_apply(math.inf, arrived=True)

        operation = self.update()

        self.assertEqual(OperationState.NEEDS_ATTENTION, operation.state)
        self.assertEqual("update_timeout", operation.error_code)
        self.assertEqual(30, clock[0])
        self.assertEqual([], operation.result["restored_deployments"])
        self.assertEqual(("ready", "stopped"), self.journaled_states("tp"))
        self.assertNotIn("reboot", [call for _, call in self.updates.calls])
        self.assertReadable(operation)

    def test_an_apply_that_every_helper_refuses_is_not_waited_for(self) -> None:
        start_run = self.updates.start_run

        def replace_helper_before_the_apply(node_id, mode):
            if mode == "apply":
                self.updates.nodes[node_id].helper = "outdated"
            return start_run(node_id, mode)

        self.updates.start_run = replace_helper_before_the_apply
        self.updater = self.make_updater(install_timeout_seconds=0)

        operation = self.update()

        self.assertEqual("update_install_failed", operation.error_code)
        self.assertTrue(self.serving())

    def test_an_unexpected_error_leaves_its_traceback_but_no_secret_in_the_log(
        self,
    ) -> None:
        def broken_reboot(*_args):
            raise RuntimeError("HF_TOKEN=abc123")

        self.updates.reboot = broken_reboot

        with self.assertLogs("controller", "ERROR") as logs:
            operation = self.update()

        self.assertEqual(OperationState.NEEDS_ATTENTION, operation.state)
        self.assertEqual("internal_error", operation.error_code)
        self.assertIn("in broken_reboot", logs.output[0])
        self.assertNotIn("abc123", logs.output[0])

    def test_node_that_never_returns_needs_attention_and_restores_nothing(
        self,
    ) -> None:
        self.updates.reboot_polls = 3
        self.updater = self.make_updater(reboot_timeout_seconds=0)

        operation = self.update()

        self.assertEqual(OperationState.NEEDS_ATTENTION, operation.state)
        self.assertEqual("node_reboot_timeout", operation.error_code)
        self.assertEqual([], operation.result["restored_deployments"])
        self.assertEqual(("ready", "stopped"), self.journaled_states("tp"))

    def test_relay_tunnel_failure_fails_before_the_deployment_stops(self) -> None:
        def refuse(node_ids, relay):
            raise UpdateNodeError("relay_tunnel_failed", "port 18877 in use")

        self.updates.open_relay = refuse

        operation = self.update()

        self.assertEqual(OperationState.FAILED, operation.state)
        self.assertEqual("relay_tunnel_failed", operation.error_code)
        self.assertTrue(self.serving())

    def test_pending_reboot_alone_reboots_and_restores(self) -> None:
        for node in self.updates.nodes.values():
            node.packages = node.firmware = 0
        self.updates.nodes["node-b"].reboot_required = True

        operation = self.update()

        self.assertEqual(OperationState.SUCCEEDED, operation.state)
        self.assertFalse(operation.result["up_to_date"])
        self.assertEqual(
            [("node-b", "reboot")],
            [call for call in self.updates.calls if call[1] == "reboot"],
        )
        self.assertTrue(self.serving())

    def test_failed_restore_stops_its_ranks_and_needs_attention(self) -> None:
        self.transport.node("node-a").fail_start = True
        calls_before = len(self.transport.calls)

        operation = self.update()

        self.assertEqual(OperationState.NEEDS_ATTENTION, operation.state)
        self.assertEqual("update_restore_failed", operation.error_code)
        # A node that refuses a start is not asked again.
        self.assertEqual(
            1, self.changes_since(calls_before).count(("start", "node-a", "tp"))
        )
        self.assertIsNone(self.transport.observe("node-b").deployment_id)
        self.assertEqual(("ready", "stopped"), self.journaled_states("tp"))
        self.assertReadable(operation)

    def test_failed_stop_restores_the_deployment_and_installs_nothing(self) -> None:
        stop = self.transport.stop
        answers = iter([True, False, False])

        def lose_two_answers(node_id, deployment_id, **options):
            if next(answers, True):
                return stop(node_id, deployment_id, **options)
            return LOST_ANSWER

        with patch.object(self.transport, "stop", lose_two_answers):
            operation = self.update()

        self.assertEqual(OperationState.FAILED, operation.state)
        self.assertEqual("ssh_execution_failed", operation.error_code)
        self.assertEqual(
            f"{LOST_ANSWER.message} The deployments serve again.",
            operation.error_message,
        )
        self.assertTrue(self.serving())
        self.assertEqual(("ready", "ready"), self.journaled_states("tp"))
        self.assertNotIn("apply", [call[1] for call in self.updates.calls])
        self.assertReadable(operation)

    def test_unexpected_stop_error_restores_the_deployment_too(self) -> None:
        locked = sqlite3.OperationalError("database is locked")
        for failure in (
            failing_call(self.transport, "stop", KeyError("node-b"), number=2),
            failing_call(self.transport, "stop", OSError("no process"), number=2),
            failing_call(self.journal, "save_deployment", locked),
        ):
            with (
                self.subTest(failure=failure),
                failure,
                self.assertLogs("controller.orchestrator", "ERROR"),
            ):
                operation = self.update()

                self.assertEqual(OperationState.FAILED, operation.state)
                self.assertEqual("internal_error", operation.error_code)
                self.assertTrue(self.serving())
                self.assertEqual(("ready", "ready"), self.journaled_states("tp"))

    def test_error_before_the_first_stop_changes_nothing(self) -> None:
        advance = self.journal.advance

        def refuse_the_stop(operation_id, **options):
            if options["code"] == "stopping_for_maintenance":
                raise sqlite3.OperationalError("database is locked")
            return advance(operation_id, **options)

        refused = CommandResult(False, "The drain failed.", "drain_failed")
        for failure, code in (
            (patch.object(self.transport, "drain", return_value=refused), refused.code),
            (patch.object(self.journal, "advance", refuse_the_stop), "internal_error"),
        ):
            calls_before = len(self.transport.calls)
            with self.subTest(code=code), failure:
                operation = self.update()

                self.assertEqual(OperationState.FAILED, operation.state)
                self.assertEqual(code, operation.error_code)
                self.assertIn("Nothing was stopped.", operation.error_message)
                changes = {call[0] for call in self.changes_since(calls_before)}
                self.assertLessEqual(changes, {"drain"})
                self.assertTrue(self.serving())
                self.assertEqual(("ready", "ready"), self.journaled_states("tp"))

    def test_failed_stop_that_cannot_be_undone_needs_attention(self) -> None:
        def lose_the_node(node_id, *_args, **_options):
            self.transport.node(node_id).reachable = False
            return LOST_ANSWER

        with patch.object(self.transport, "stop", lose_the_node):
            operation = self.update()

        self.assertEqual(OperationState.NEEDS_ATTENTION, operation.state)
        self.assertEqual("ssh_execution_failed", operation.error_code)
        self.assertIn("The deployments could not be restored", operation.error_message)
        self.assertEqual(("ready", "unknown"), self.journaled_states("tp"))
        self.assertReadable(operation)

    def test_restore_preflight_gets_a_second_try(self) -> None:
        lost = PreflightCheck("reachable", False, LOST_ANSWER.message)
        preflight = self.transport.preflight
        # Each preflight asks both nodes, once before the update and then to restore.
        for restore_answers, state in (
            ([False, True], OperationState.SUCCEEDED),
            ([False, True, True, False], OperationState.NEEDS_ATTENTION),
        ):
            answers = iter([True, True, *restore_answers])

            def lose_answers(*args, answers=answers):
                checks = preflight(*args)
                return checks if next(answers, True) else [lost]

            with (
                self.subTest(state=state),
                patch.object(self.transport, "preflight", lose_answers),
            ):
                self.updates.nodes["node-a"].packages = 1
                operation = self.update()

                self.assertEqual(state, operation.state)
                self.assertEqual(state is OperationState.SUCCEEDED, self.serving())

    def test_restore_survives_one_lost_start_answer(self) -> None:
        for takes_effect, starts in ((True, 2), (False, 3)):
            with (
                self.subTest(takes_effect=takes_effect),
                losing_start_answers(self.transport, takes_effect) as start,
            ):
                self.updates.nodes["node-a"].packages = 1
                operation = self.update()

                self.assertEqual(OperationState.SUCCEEDED, operation.state)
                self.assertTrue(self.serving())
                self.assertEqual(("ready", "ready"), self.journaled_states("tp"))
                self.assertEqual(starts, start.call_count)

    def test_restore_goes_on_with_a_rank_that_shows_up_late(self) -> None:
        self.use_transport(self.transport, monotonic=itertools.count().__next__)
        self.updater = self.make_updater()
        self.load_ready(replace(self.cluster, stop_timeout_seconds=5))
        real_start, real_observe = self.transport.start, self.transport.observe
        for node_id in ("node-a", "node-b"):
            node = self.transport.node(node_id)
            # The first wait makes fewer observations, both waits together more.
            unreachable = iter([True] * 9)

            def lose_the_node(*args, node=node):
                result = real_start(*args)
                if args[0] != node.node_id:
                    return result
                node.reachable = False
                return real_start(*args)

            def observe(observed_id, node=node, unreachable=unreachable):
                if observed_id == node.node_id and not node.reachable:
                    node.reachable = not next(unreachable, False)
                return real_observe(observed_id)

            with (
                self.subTest(node_id=node_id),
                patch.object(self.transport, "start", lose_the_node),
                patch.object(self.transport, "observe", observe),
            ):
                self.updates.nodes["node-a"].packages = 1
                operation = self.update()

                self.assertEqual(OperationState.SUCCEEDED, operation.state)
                self.assertTrue(self.serving())

    def test_restore_gives_up_after_a_second_lost_start_answer(self) -> None:
        with losing_start_answers(self.transport, False, True) as start:
            operation = self.update()

        self.assertEqual(OperationState.NEEDS_ATTENTION, operation.state)
        self.assertEqual("update_restore_failed", operation.error_code)
        self.assertEqual(2, start.call_count)
        self.assertIsNone(self.transport.observe("node-b").deployment_id)
        self.assertEqual(("ready", "stopped"), self.journaled_states("tp"))

    def test_lost_start_answer_starts_nothing_beside_another_model(self) -> None:
        # A start on one node can start the ranks of all nodes.
        for node_id, other, managed in (
            ("node-b", "x", True),
            ("node-a", "x", True),
            ("node-b", "tp", False),
        ):

            def lose_the_answer(*_args, seed=(node_id, other, managed)):
                self.transport.seed_deployment(
                    seed[0], deployment_id=seed[1], alias="x", managed=seed[2]
                )
                return CommandResult(
                    False, "The node did not answer.", "start_failed", answer_lost=True
                )

            with (
                self.subTest(node_id=node_id, other=other),
                patch.object(
                    self.transport, "start", side_effect=lose_the_answer
                ) as start,
            ):
                self.updates.nodes["node-a"].packages = 1
                operation = self.update()

                self.assertEqual("update_restore_failed", operation.error_code)
                self.assertIn(
                    f"tp was not started again, because {node_id} may still run",
                    operation.error_message,
                )
                self.assertEqual(1, start.call_count)
            self.transport.stop(node_id, other, timeout_seconds=0)
            self.load_ready(self.cluster)

    def test_unexpected_restore_error_leaves_the_started_ranks_running(self) -> None:
        locked = sqlite3.OperationalError("database is locked")
        for failure in (
            failing_call(self.transport, "completion_canary", KeyError("node-a")),
            failing_call(self.transport, "completion_canary", OSError("no process")),
            # The stop saves it once, the restore before and after the start.
            failing_call(self.journal, "save_deployment", locked, number=3),
        ):
            with self.subTest(failure=failure), failure:
                operation = self.update()

                self.assertEqual(OperationState.NEEDS_ATTENTION, operation.state)
                self.assertEqual("internal_error", operation.error_code)
                self.assertTrue(self.serving())
                self.assertEqual(("ready", "unknown"), self.journaled_states("tp"))
                self.updates.nodes["node-a"].packages = 1

    def test_unmanaged_workload_refuses_before_any_change(self) -> None:
        self.unload("tp")
        self.transport.seed_deployment(
            "node-b", deployment_id="foreign", alias="foreign", managed=False
        )

        operation = self.update()

        self.assertEqual(OperationState.FAILED, operation.state)
        self.assertEqual("unmanaged_conflict", operation.error_code)
        self.assertEqual([], self.updates.calls)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
