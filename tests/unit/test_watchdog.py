# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Crash and degradation detection, reports and automatic recovery."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from concurrent.futures import Executor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest import mock

from harness import HeldExecutor, InlineExecutor, wait_until

from controller.app import ControllerApplication
from controller.config import load_nodes, load_profiles
from controller.crash_report import gpu_fault, rank_problem
from controller.domain import (
    AutoRecovery,
    Backend,
    CopyProbe,
    DeploymentMode,
    ModelProfile,
    NodeSelector,
    QualityWatch,
)
from controller.operations import (
    DeploymentRecord,
    DeploymentSpec,
    NodeAssignment,
    OperationAction,
    OperationRecord,
    OperationState,
)
from controller.persistence import OperationJournal
from controller.transport.base import (
    CommandResult,
    CopyResult,
    NodeObservation,
    UnitState,
)
from controller.transport.fake import FakeNode, FakeNodeTransport
from controller.watchdog import CONFIRM_PROBES, PROBE_SECONDS, DeploymentWatchdog

ROOT = Path(__file__).resolve().parents[2]
NODES = load_nodes(ROOT / "config" / "examples" / "nodes.cluster.example.json")
MIMO = next(iter(load_profiles(ROOT / "config" / "examples" / "profiles")))
HEAD, WORKER = "spark-a", "spark-b"
LOAD, RECOVER = OperationAction.LOAD, OperationAction.RECOVER
CRASH_REPORT = OperationAction.CRASH_REPORT
QUALITY_REPORT = OperationAction.QUALITY_REPORT
AUTO_RECOVER = AutoRecovery(enabled=True)
DEPLOYMENT = "dep-" + MIMO.profile_id
OTHER = replace(
    MIMO,
    profile_id="other-model",
    api_alias="other-alias",
    readiness=replace(MIMO.readiness, expected_alias="other-alias"),
)
ACCEPTED = 'vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="m"}'
DRAFTED = 'vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="m"}'
STARTED = "process_start_time_seconds"
# A window lasts two probes and counts from 1,000 drafted tokens.
WATCH = QualityWatch(
    enabled=True,
    min_acceptance_percent=12,
    window_s=2 * int(PROBE_SECONDS),
    consecutive_windows=2,
    min_draft_tokens=1_000,
)
RECOVERING = replace(WATCH, recover=True, hold_s=0)
HOLDING = replace(RECOVERING, hold_s=3_600)
XID = "kernel: NVRM: Xid (PCI:0000:01:00): 31, pid=7, name=VLLM::Worker"
BAD_READ = (
    "kernel: NVRM: Possible bad register read: addr: 0x1000, regvalue: 0xbadf5600"
)
GSP_TIMEOUT = "kernel: NVRM: Xid (PCI:0000:01:00): 119, pid=9, name=nvidia-smi, Timeout"
RESET_REQUIRED = (
    "kernel: NVRM: Xid (PCI:0000:01:00): 154, GPU recovery action changed from "
    "0x0 (None) to 0x1 (GPU Reset Required)"
)
LINES = ("total = sum(x for x in (1, 2, 3))", 'print("a_b", end="")')
# A probe every two probes of the watchdog, so each probe is judged on the next.
COPYING = replace(
    WATCH,
    copy_probe=CopyProbe(enabled=True, lines=LINES, interval_s=2 * int(PROBE_SECONDS)),
)
MISCOPIED = 'total = sum(x for x in (1, 2, 3)\nprint("a_b", end="")'


def exit_container(transport: FakeNodeTransport, node_id: str) -> None:
    """Make one rank's container exit while the other ranks keep running."""
    node = transport.node(node_id)
    node.active_deployment_id = None
    node.active_alias = None
    node.active_memory_bytes = 0
    node.managed = False
    node.unit_state = UnitState.STOPPED
    node.endpoint_healthy = False


class WatchdogTestCase(unittest.TestCase):
    """One served deployment, a watchdog and a clock that each tick advances."""

    def build(
        self,
        policy: AutoRecovery | None = None,
        *extra: ModelProfile,
        quality: QualityWatch | None = None,
    ) -> None:
        self.profile = replace(
            MIMO,
            auto_recover=policy or AutoRecovery(),
            quality_watch=quality or QualityWatch(),
        )
        self.journal = OperationJournal()
        self.addCleanup(self.journal.close)
        self.transport = FakeNodeTransport(
            {
                node.node_id: FakeNode(
                    node.node_id, baseline_free_memory_bytes=128 * 1024**3
                )
                for node in NODES
            }
        )
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.app = self.application(self.profile, *extra)
        self.clock = 0.0
        self.notes: list[str] = []
        self.watchdog = self.make_watchdog()
        self.load(self.profile.profile_id, "load-1")

    def application(self, *profiles: ModelProfile) -> ControllerApplication:
        app = ControllerApplication(
            nodes=NODES,
            profiles=profiles,
            journal=self.journal,
            transport=self.transport,
            start_reconciliation=False,
            owns_journal=False,
            crash_reports_dir=self.home / "logs" / "crash-reports",
        )
        self.addCleanup(app.close)
        return app

    def make_watchdog(self, probes: Executor | None = None) -> DeploymentWatchdog:
        return DeploymentWatchdog(
            app=lambda: self.app,
            state_path=self.home / "watchdog.json",
            monotonic=lambda: self.clock,
            notify=lambda title, _message: self.notes.append(title),
            probes=probes or InlineExecutor(),
        )

    def load(self, profile_id: str, key: str) -> None:
        self.app.submit_load(
            {"profile_id": profile_id, "node_ids": [HEAD, WORKER]},
            idempotency_key=key,
        )
        self.settle()

    def settle(self) -> None:
        wait_until(self, self.app.lifecycle_idle)

    def tick(self, times: int = 1) -> None:
        for _ in range(times):
            self.watchdog.tick()
            self.settle()
            self.clock += PROBE_SECONDS

    def crash(self) -> OperationRecord:
        """Exit the head container and let the watchdog confirm the crash."""
        exit_container(self.transport, HEAD)
        return self.confirm()

    def confirm(self) -> OperationRecord:
        self.tick(CONFIRM_PROBES)
        return self.latest(CRASH_REPORT)

    def recover_while_closing(self, step: str) -> None:
        """Start the due recovery and close the controller during ``step``."""
        run = getattr(self.transport, step)
        shutdown = threading.Thread(target=self.app.close)

        def close_then_run(*args: object) -> object:
            if shutdown.ident is None:
                shutdown.start()
                wait_until(self, lambda: self.app._closed)
            return run(*args)

        with mock.patch.object(self.transport, step, close_then_run):
            self.watchdog.tick()
            wait_until(self, lambda: shutdown.ident is not None)
            shutdown.join(5)

    def serve(self, *node_ids: str, managed: bool = True) -> None:
        """Run the deployment's ranks without the controller's help."""
        for node_id in node_ids:
            self.transport.seed_deployment(
                node_id, deployment_id=DEPLOYMENT, alias=MIMO.api_alias, managed=managed
            )

    def crash_into_foreign_workload(self) -> OperationRecord:
        """Let another model take the head after the crash."""
        exit_container(self.transport, HEAD)
        self.transport.seed_deployment(
            HEAD, deployment_id="tts", alias="tts", managed=False
        )
        return self.confirm()

    def operations(self, action: OperationAction) -> list[OperationRecord]:
        return [
            operation
            for operation in self.journal.list_operations()
            if operation.action is action
        ]

    def latest(self, action: OperationAction) -> OperationRecord:
        return self.operations(action)[0]

    def outcome(self, operation: OperationRecord) -> str:
        return self.journal.events(operation.id)[-1].code

    def deployment(self) -> DeploymentRecord:
        record = self.journal.get_deployment(DEPLOYMENT)
        assert record is not None
        return record

    def watched(self) -> dict:
        return self.watchdog.overview()["deployments"][0]

    def assert_notified(self, *events: str) -> None:
        self.assertEqual(
            [f"{MIMO.display_name} {event}" for event in events], self.notes
        )

    def assert_left_to_the_operator(self, report: OperationRecord, code: str) -> None:
        """The report recorded the failure and the watchdog did nothing more."""
        self.assertEqual(
            (OperationState.NEEDS_ATTENTION, code), (report.state, report.error_code)
        )
        self.assertEqual([], self.operations(RECOVER))
        self.assertEqual(1, len(self.operations(LOAD)))
        deployment = self.deployment()
        self.assertEqual(
            ("ready", "failed", report.id),
            (
                deployment.desired_state,
                deployment.observed_state,
                deployment.owning_operation_id,
            ),
        )
        self.assert_notified("needs attention")

    def assert_recovered_after(self, report: OperationRecord) -> None:
        """The report's one attempt ran recover and load, and serves again."""
        load = self.latest(LOAD)
        self.assertEqual(
            [
                ("watchdog", f"watchdog:{report.id}:recover", OperationState.SUCCEEDED),
                ("watchdog", f"watchdog:{report.id}:load", OperationState.SUCCEEDED),
            ],
            [
                (operation.requester, operation.idempotency_key, operation.state)
                for operation in (self.latest(RECOVER), load)
            ],
        )
        deployment = self.deployment()
        self.assertEqual(
            ("ready", load.id),
            (deployment.observed_state, deployment.owning_operation_id),
        )


class CrashDetectionTests(WatchdogTestCase):
    def test_a_failed_tick_leaves_no_secret_in_the_log(self) -> None:
        def broken_tick() -> None:
            raise RuntimeError("HF_TOKEN=abc123")

        self.build()
        with (
            mock.patch.object(self.watchdog, "tick", broken_tick),
            mock.patch.object(self.watchdog, "_stop") as stop,
            self.assertLogs("controller", "ERROR") as logs,
        ):
            stop.wait.side_effect = [False, True]
            self.watchdog._loop()

        self.assertIn("in broken_tick", logs.output[0])
        self.assertNotIn("abc123", logs.output[0])

    def test_failed_probes_that_do_not_last_are_not_a_crash(self) -> None:
        self.build(AUTO_RECOVER)
        exit_container(self.transport, HEAD)
        self.tick(CONFIRM_PROBES - 1)
        self.serve(HEAD)
        self.tick()
        exit_container(self.transport, HEAD)
        self.tick(CONFIRM_PROBES - 1)

        self.assertEqual([], self.operations(CRASH_REPORT))
        self.assertEqual("ready", self.deployment().observed_state)

    def test_failed_probes_must_span_a_minute(self) -> None:
        self.build(AUTO_RECOVER)
        exit_container(self.transport, HEAD)
        for _probe in range(4):
            self.watchdog.tick()
            self.clock += 15
        self.assertEqual([], self.operations(CRASH_REPORT))
        self.watchdog.tick()
        self.settle()

        self.assertEqual(1, len(self.operations(CRASH_REPORT)))

    def test_an_unreachable_node_is_not_counted_as_a_crash(self) -> None:
        self.build(AUTO_RECOVER)
        self.transport.node(HEAD).reachable = False
        self.tick(CONFIRM_PROBES + 2)

        self.assertEqual([], self.operations(CRASH_REPORT))

    def test_crash_without_auto_recover_is_reported_and_left_alone(self) -> None:
        self.build()
        report = self.crash()
        self.tick(2)

        self.assert_left_to_the_operator(report, "deployment_crashed")

    def test_a_report_quotes_the_exit_code_of_its_own_container(self) -> None:
        self.build()
        observe = self.transport.observe
        evidence = {
            "another": {"status": "exited", "exit_code": 1},
            DEPLOYMENT: {"status": "exited", "exit_code": 137},
        }
        self.transport.observe = lambda node_id: replace(
            observe(node_id), facts={"evidence": evidence}
        )

        head = self.crash().result["ranks"][0]

        self.assertEqual("container exited with exit code 137", head["problem"])
        self.assertEqual(137, head["exit_code"])

    def test_crash_report_keeps_every_rank_with_redacted_log_lines(self) -> None:
        self.build()
        self.transport.node(WORKER)._logs.append(
            "HF_TOKEN=hf_secret Authorization: Bearer abc123"
        )
        self.transport.node(HEAD).kernel_log.append(XID)
        resource = self.app.get_operation(self.crash().id)
        self.assertEqual("watchdog", resource["requester"])
        self.assertEqual(
            [
                {
                    "node_id": HEAD,
                    "role": "head",
                    "problem": "process or container gone",
                    "exit_code": None,
                },
                {"node_id": WORKER, "role": "worker", "problem": "", "exit_code": None},
            ],
            resource["result"]["ranks"],
        )
        text = (self.home / "logs" / resource["result"]["support_bundle"]).read_text()
        bundle = json.loads(text)
        self.assertEqual(CONFIRM_PROBES, bundle["trigger"]["failed_probes"])
        self.assertIn(
            f"started worker for {DEPLOYMENT}", bundle["ranks"][1]["log_tail"]
        )
        self.assertEqual([XID], bundle["ranks"][0]["kernel_faults"])
        self.assertIsNone(bundle["metrics"])
        self.assertIn(
            f"Kernel log: {XID}",
            next(
                event["message"]
                for event in resource["events"]
                if event["code"] == "rank_diagnostics"
            ),
        )
        self.assertNotIn("hf_secret", text)
        self.assertNotIn("abc123", text)

    def test_a_foreign_workload_is_reported_and_nothing_is_stopped(self) -> None:
        self.build(AUTO_RECOVER)
        report = self.crash_into_foreign_workload()
        self.tick(2)

        self.assertEqual("deployment_unrecognized", report.error_code)
        self.assertIn(f"but {HEAD} runs a workload", report.error_message)
        self.assertEqual([], self.operations(RECOVER))
        self.assertEqual("tts", self.transport.node(HEAD).active_deployment_id)

    def test_foreign_workloads_on_several_nodes_are_all_named(self) -> None:
        self.build(AUTO_RECOVER)
        self.serve(HEAD, WORKER, managed=False)
        report = self.confirm()

        self.assertEqual("deployment_unrecognized", report.error_code)
        self.assertIn(f"but {HEAD}, {WORKER} run a workload", report.error_message)

    def test_a_crash_is_recovered_once_the_foreign_workload_is_gone(self) -> None:
        self.build(AUTO_RECOVER)
        unrecognized = self.crash_into_foreign_workload()
        exit_container(self.transport, HEAD)
        self.tick()
        self.assertEqual(1, len(self.operations(CRASH_REPORT)))
        with mock.patch("controller.watchdog.REPORT_RETRY_SECONDS", 0):
            self.tick(2)

        report = self.latest(CRASH_REPORT)
        self.assertEqual(unrecognized.id, report.request["after_operation_id"])
        self.assert_recovered_after(report)

    def test_a_running_but_unhealthy_deployment_is_not_stopped(self) -> None:
        self.build(AUTO_RECOVER)
        self.transport.node(HEAD).endpoint_healthy = False
        report = self.confirm()
        self.tick(2)

        self.assertEqual("deployment_unhealthy", report.error_code)
        self.assertEqual([], self.operations(RECOVER))

    def test_a_gpu_fault_is_reported_at_once_and_not_recovered(self) -> None:
        self.build(AUTO_RECOVER)
        self.transport.node(WORKER).kernel_log.extend((BAD_READ, RESET_REQUIRED))
        self.tick()
        [report] = self.operations(CRASH_REPORT)
        self.tick(2)

        self.assertEqual("gpu_fault", report.error_code)
        self.assertEqual(
            ["", "GPU fault (bad register read, Xid 154)"],
            [rank["problem"] for rank in report.result["ranks"]],
        )
        self.assertEqual([], self.operations(RECOVER))
        self.assert_notified("has a GPU fault", "needs attention")

    def test_a_gpu_fault_is_reported_until_a_report_records_it(self) -> None:
        self.build(AUTO_RECOVER)
        self.transport.node(WORKER).kernel_log.append(RESET_REQUIRED)
        self.transport.node(HEAD).reachable = False
        self.tick()
        self.transport.node(HEAD).reachable = True
        with mock.patch("controller.watchdog.REPORT_RETRY_SECONDS", 0):
            self.tick(2)

        self.assertEqual(
            [
                (OperationState.NEEDS_ATTENTION, "gpu_fault"),
                (OperationState.FAILED, "node_unreachable"),
            ],
            [
                (report.state, report.error_code)
                for report in self.operations(CRASH_REPORT)
            ],
        )
        self.assert_notified("has a GPU fault", "needs attention")

    def test_a_gpu_fault_is_recorded_while_its_rank_cannot_be_observed(self) -> None:
        self.build(AUTO_RECOVER)
        observe = self.transport.observe
        self.transport.observe = lambda node_id: (
            NodeObservation(node_id, reachable=False, free_memory_bytes=0)
            if node_id == WORKER
            else observe(node_id)
        )
        self.transport.node(WORKER).kernel_log.append(RESET_REQUIRED)
        self.tick()

        [report] = self.operations(CRASH_REPORT)
        self.assertEqual("gpu_fault", report.error_code)

    def test_a_gpu_fault_from_before_the_load_does_not_count(self) -> None:
        self.build(AUTO_RECOVER)
        self.transport.node(HEAD).kernel_log.append(
            f"2020-01-01T00:00:00+00:00 {RESET_REQUIRED}"
        )
        report = self.crash()

        self.assertEqual("crash_recovery_scheduled", self.outcome(report))

    def test_a_recovery_that_meets_a_gpu_fault_is_not_retried(self) -> None:
        self.build(AutoRecovery(enabled=True, backoff_s=0))
        self.crash()
        self.transport.node(HEAD).fail_start = True
        self.transport.node(HEAD).kernel_log.append(GSP_TIMEOUT)
        self.tick(3)

        self.assertEqual("gpu_fault", self.latest(CRASH_REPORT).error_code)
        self.assertEqual(1, len(self.operations(RECOVER)))

    def test_only_faults_that_need_a_gpu_reset_count(self) -> None:
        recovered = (
            "kernel: NVRM: Xid (PCI:0000:01:00): 154, GPU recovery action changed "
            "from 0x1 (GPU Reset Required) to 0x0 (None)"
        )
        self.assertEqual("", gpu_fault([XID, recovered]))
        self.assertEqual(
            "GPU fault (bad register read, Xid 119, Xid 154)",
            gpu_fault([BAD_READ, XID, GSP_TIMEOUT, RESET_REQUIRED, GSP_TIMEOUT]),
        )

    def test_crash_is_recovered_with_recover_and_load_of_the_profile(self) -> None:
        self.build(AUTO_RECOVER)
        report = self.crash()
        self.assertEqual("crash_recovery_scheduled", self.outcome(report))
        self.tick(2)

        self.assert_recovered_after(report)
        self.assertTrue(self.latest(LOAD).result["completion_canary"]["passed"])
        self.assert_notified("stopped serving", "is serving again")

    def test_a_deployment_restored_by_a_rollback_is_watched(self) -> None:
        self.build(AUTO_RECOVER, OTHER)
        start = self.transport.start
        self.transport.start = lambda node_id, spec, assignment: (
            CommandResult(False, "simulated start failure", "start_failed")
            if spec.profile_id == OTHER.profile_id
            else start(node_id, spec, assignment)
        )
        self.load(OTHER.profile_id, "failed-switch")
        switch = self.latest(LOAD)
        self.assertEqual(
            ("ready", switch.id),
            (
                self.deployment().observed_state,
                self.deployment().owning_operation_id,
            ),
        )
        report = self.crash()

        self.assertEqual(switch.id, report.request["after_operation_id"])
        self.assertIs(OperationState.SUCCEEDED, report.state)

    def test_a_model_reconciled_ready_after_an_unload_is_not_watched(self) -> None:
        self.build(AUTO_RECOVER)
        self.app.submit_unload(DEPLOYMENT, idempotency_key="operator-unload")
        self.settle()
        self.serve(HEAD, WORKER)
        self.app.submit_reconcile(idempotency_key="operator-reconcile")
        self.settle()
        self.assertEqual("ready", self.deployment().desired_state)
        exit_container(self.transport, HEAD)
        self.tick(CONFIRM_PROBES + 1)

        self.assertEqual([], self.operations(CRASH_REPORT))

    def test_pausing_during_a_recovery_skips_its_load(self) -> None:
        self.build(AUTO_RECOVER)
        recover = self.transport.recover

        def pause_then_recover(spec: DeploymentSpec) -> CommandResult:
            self.watchdog.save({"paused": True})
            return recover(spec)

        self.transport.recover = pause_then_recover
        self.crash()
        self.tick(2)

        self.assertIs(OperationState.SUCCEEDED, self.latest(RECOVER).state)
        self.assertEqual(1, len(self.operations(LOAD)))

    def test_recovery_does_not_start_once_an_operator_unloaded(self) -> None:
        self.build(AUTO_RECOVER)
        report = self.crash()
        self.app.submit_unload(DEPLOYMENT, idempotency_key="operator-unload")
        self.settle()
        self.app.submit_recovery(report.id, lambda: True)
        self.settle()

        self.assertIs(OperationState.CANCELLED, self.latest(RECOVER).state)
        self.assertEqual("stopped", self.deployment().desired_state)

    def test_a_deployment_ready_again_is_not_recovered(self) -> None:
        self.build(AUTO_RECOVER)
        self.crash()
        self.serve(HEAD)
        self.tick(2)

        self.assertIs(OperationState.CANCELLED, self.latest(RECOVER).state)
        self.assertEqual(1, len(self.operations(LOAD)))
        self.assertEqual("watching", self.watched()["state"])

    def test_a_model_started_by_hand_during_the_backoff_is_not_stopped(self) -> None:
        self.build(AUTO_RECOVER)
        self.crash()
        self.serve(HEAD, WORKER, managed=False)
        self.tick(2)

        self.assertIs(OperationState.CANCELLED, self.latest(RECOVER).state)
        self.assertEqual(
            "deployment_unrecognized",
            self.latest(CRASH_REPORT).error_code,
        )
        self.assertEqual(DEPLOYMENT, self.transport.node(HEAD).active_deployment_id)

    def test_recovery_does_not_start_while_paused(self) -> None:
        self.build(AUTO_RECOVER)
        report = self.crash()
        self.app.submit_recovery(report.id, lambda: False)
        self.settle()

        self.assertIs(OperationState.CANCELLED, self.latest(RECOVER).state)

    def test_probes_that_fail_while_reports_find_it_ready_end_the_watch(self) -> None:
        self.build(AUTO_RECOVER)
        for _report in range(3):
            owner = self.deployment().owning_operation_id
            self.app.submit_report(CRASH_REPORT, DEPLOYMENT, owner, {})
            self.settle()

        self.assertEqual(
            [None, None, "deployment_flapping"],
            [report.error_code for report in reversed(self.operations(CRASH_REPORT))],
        )
        self.assertEqual("needs-attention", self.watched()["state"])

    def test_a_failed_report_is_not_repeated_at_once(self) -> None:
        self.build(AUTO_RECOVER)
        owner = self.deployment().owning_operation_id
        self.transport.node(HEAD).reachable = False
        self.app.submit_report(CRASH_REPORT, DEPLOYMENT, owner, {})
        self.settle()
        self.transport.node(HEAD).reachable = True
        self.crash()

        self.assertEqual(
            [
                (
                    OperationState.FAILED,
                    f"The state of {HEAD} could not be read: simulated SSH loss.",
                )
            ],
            [
                (report.state, report.error_message)
                for report in self.operations(CRASH_REPORT)
            ],
        )

    def test_a_shutdown_ends_a_recovery_and_the_next_start_repeats_it(self) -> None:
        for step, recovery in (
            # While it checks the nodes, and while it resets them.
            ("observe", (OperationState.CANCELLED, "recovery_not_started")),
            ("recover", (OperationState.SUCCEEDED, "recovery_succeeded")),
        ):
            with self.subTest(step):
                self.build(AutoRecovery(enabled=True, backoff_s=0))
                self.crash()
                self.recover_while_closing(step)

                ended = self.latest(RECOVER)
                self.assertEqual(recovery, (ended.state, self.outcome(ended)))
                self.assertEqual(1, len(self.operations(LOAD)))

                self.app = self.application(self.profile)
                self.tick(3)
                self.assertEqual("ready", self.deployment().observed_state)

    def test_an_unreachable_node_holds_back_the_next_report(self) -> None:
        self.build(AUTO_RECOVER)
        self.crash()
        self.transport.node(HEAD).fail_start = True
        self.tick()
        self.transport.node(WORKER).reachable = False
        self.tick(5)

        self.assertIs(OperationState.FAILED, self.latest(LOAD).state)
        self.assertEqual(1, len(self.operations(CRASH_REPORT)))

    def test_failed_load_is_retried_within_the_budget(self) -> None:
        self.build(AutoRecovery(enabled=True, backoff_s=0))
        self.crash()
        self.transport.node(HEAD).fail_start = True
        self.tick()
        self.transport.node(HEAD).fail_start = False
        self.tick(3)

        self.assertEqual(
            [OperationState.SUCCEEDED, OperationState.FAILED, OperationState.SUCCEEDED],
            [load.state for load in self.operations(LOAD)][:3],
        )
        self.assertEqual(2, len(self.operations(CRASH_REPORT)))
        self.assertEqual("ready", self.deployment().observed_state)

    def test_a_recovery_ends_its_load_when_the_engine_could_not(self) -> None:
        self.build(AUTO_RECOVER)
        self.crash()
        run = self.app.orchestrator.run

        def run_without_the_last_write_of_a_load(operation_id: str) -> object:
            if self.latest(LOAD).id != operation_id:
                return run(operation_id)
            with mock.patch.object(
                self.journal, "finish", side_effect=OSError("disk full")
            ):
                return run(operation_id)

        with mock.patch.object(
            self.app.orchestrator, "run", run_without_the_last_write_of_a_load
        ):
            self.tick()

        load = self.latest(LOAD)
        self.assertEqual(
            (OperationState.NEEDS_ATTENTION, "application_worker_failed"),
            (load.state, load.error_code),
        )

    def test_repeated_crashes_end_in_needs_attention(self) -> None:
        self.build(AutoRecovery(enabled=True, max_attempts=2, backoff_s=0))
        for _attempt in range(2):
            self.crash()
            self.tick()
        report = self.crash()
        self.tick(2)

        self.assertIs(OperationState.NEEDS_ATTENTION, report.state)
        self.assertEqual("crash_loop_detected", report.error_code)
        self.assertEqual(2, len(self.operations(RECOVER)))
        self.assertEqual("failed", self.deployment().observed_state)

    def test_second_attempt_waits_for_the_backoff(self) -> None:
        self.build(AutoRecovery(enabled=True, backoff_s=3600))
        self.crash()
        self.tick()
        report = self.crash()
        self.tick(2)

        not_before = datetime.fromisoformat(
            report.result["auto_recovery"]["not_before"]
        )
        self.assertGreater((not_before - datetime.now(UTC)).total_seconds(), 3500)
        self.assertEqual(1, len(self.operations(RECOVER)))
        self.assertEqual("recovery-scheduled", self.watched()["state"])

    def test_a_schedule_is_decided_again_after_a_catalog_change(self) -> None:
        self.build(AUTO_RECOVER)
        self.crash()
        self.app = self.application(replace(self.profile, revision=MIMO.revision + 1))
        self.tick()

        self.assertEqual(
            "profile_revision_changed",
            self.latest(CRASH_REPORT).error_code,
        )
        self.assertEqual([], self.operations(RECOVER))

    def test_operator_work_on_the_nodes_after_a_report_stops_the_watchdog(self) -> None:
        self.build(AUTO_RECOVER, OTHER)
        self.load(OTHER.profile_id, "operator-load")
        self.load(MIMO.profile_id, "load-again")
        exit_container(self.transport, WORKER)
        self.crash()
        self.app.submit_unload(
            "dep-" + OTHER.profile_id, idempotency_key="operator-unload"
        )
        self.settle()
        self.tick(2)

        self.assertEqual([], self.operations(RECOVER))
        self.assertEqual(
            "superseded",
            next(
                item["state"]
                for item in self.watchdog.overview()["deployments"]
                if item["deployment_id"] == DEPLOYMENT
            ),
        )

    def test_a_model_replaced_after_its_crash_is_not_brought_back(self) -> None:
        # The watchdog checks the deployments in the order of their names.
        for reported, name in (
            (False, "a-model"),
            (False, "z-model"),
            (True, "z-model"),
        ):
            with self.subTest(reported=reported, name=name):
                other = replace(OTHER, profile_id=name, auto_recover=AUTO_RECOVER)
                self.build(AUTO_RECOVER, other)
                exit_container(self.transport, WORKER)
                exit_container(self.transport, HEAD)
                if reported:
                    self.confirm()
                self.load(name, "operator-load")
                self.assertEqual(
                    [name],
                    [
                        item["profile_id"]
                        for item in self.watchdog.overview()["deployments"]
                    ],
                )
                self.tick(CONFIRM_PROBES)
                exit_container(self.transport, WORKER)
                exit_container(self.transport, HEAD)
                with mock.patch("controller.watchdog.REPORT_RETRY_SECONDS", 0):
                    self.tick(CONFIRM_PROBES + 2)

                recovery = self.latest(LOAD)
                self.assertEqual("watchdog", recovery.requester)
                self.assertEqual(name, recovery.request["deployment"]["profile_id"])
                self.assertIs(OperationState.SUCCEEDED, recovery.state)
                self.assertEqual("stopped", self.deployment().observed_state)

    def test_a_model_replaced_by_a_recovery_stays_silent(self) -> None:
        policy = AutoRecovery(enabled=True, backoff_s=0)
        other = replace(OTHER, display_name="Other", auto_recover=policy)
        # A refresh changes the order in which the watchdog checks the deployments.
        for refresh in (False, True):
            with self.subTest(refresh=refresh):
                self.build(policy, other)
                self.kill_the_controller_during_a_load(other)
                for _crash in range(2):
                    for _tick in range(CONFIRM_PROBES + 3):
                        self.tick()
                        if refresh:
                            self.app.reconciler.reconcile((HEAD, WORKER))
                    self.assertEqual("ready", self.deployment().observed_state)
                    self.exit_containers()

                self.assertEqual(
                    [DEPLOYMENT, DEPLOYMENT],
                    [
                        report.request["deployment_id"]
                        for report in self.operations(CRASH_REPORT)
                    ],
                )
                self.assert_notified(*["stopped serving", "is serving again"] * 2)

    def exit_containers(self) -> None:
        for node_id in (WORKER, HEAD):
            exit_container(self.transport, node_id)

    def kill_the_controller_during_a_load(self, profile: ModelProfile) -> None:
        """Load over the crashed deployment, so that both are wanted afterwards."""
        self.exit_containers()
        load, _ = self.app.orchestrator.submit_load(
            self.app._project(profile, tuple(NODES)), idempotency_key="killed"
        )
        with (
            mock.patch.object(self.transport, "start", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.app.orchestrator.run(load.id)
        self.app = self.application(self.profile, profile)
        self.app.reconciler.reconcile((HEAD, WORKER))

    def test_nothing_is_queued_while_paused_and_the_pause_persists(self) -> None:
        self.build(AUTO_RECOVER)
        self.watchdog.save({"paused": True})
        exit_container(self.transport, HEAD)
        self.tick(CONFIRM_PROBES + 1)

        self.assertEqual([], self.operations(CRASH_REPORT))
        self.assertTrue(self.make_watchdog().paused())

    def test_nothing_is_queued_while_another_operation_holds_a_lease(self) -> None:
        self.build(AUTO_RECOVER)
        other, _ = self.journal.create_or_get_operation(
            action=LOAD,
            idempotency_key="other-tool",
            request={},
            node_ids=(HEAD,),
        )
        self.journal.finish(
            other.id,
            state=OperationState.CANCELLED,
            code="operation_cancelled",
            message="Held by another tool.",
        )
        self.journal.acquire_locks(other.id, [HEAD], lease_seconds=600)
        exit_container(self.transport, HEAD)
        for _probe in range(CONFIRM_PROBES + 1):
            self.watchdog.tick()
            self.clock += PROBE_SECONDS

        self.assertEqual([], self.operations(CRASH_REPORT))

    def test_an_exited_container_is_reported_with_its_exit_code(self) -> None:
        spec = DeploymentSpec(
            DEPLOYMENT, MIMO.profile_id, MIMO.api_alias, (NodeAssignment(HEAD, "head"),)
        )
        observation = NodeObservation(
            HEAD,
            reachable=True,
            free_memory_bytes=0,
            unit_state=UnitState.STOPPED,
            facts={"evidence": {DEPLOYMENT: {"status": "exited", "exit_code": 137}}},
        )
        other = replace(spec, deployment_id="another")

        self.assertEqual(
            "container exited with exit code 137",
            rank_problem(observation, spec.assignments[0], spec),
        )
        self.assertEqual(
            "process or container gone",
            rank_problem(observation, other.assignments[0], other),
        )


class QualityWatchTests(WatchdogTestCase):
    def watch(
        self, quality: QualityWatch = WATCH, policy: AutoRecovery | None = None
    ) -> None:
        """Serve with the quality watch on and take its first counter reading."""
        self.build(policy, quality=quality)
        self.transport.node(HEAD).metrics.update(
            {STARTED: 1.0, ACCEPTED: 0.0, DRAFTED: 0.0}
        )
        self.tick()

    def window(self, accepted: int, drafted: int) -> None:
        """Generate one window's draft tokens on the head and close the window."""
        metrics = self.transport.node(HEAD).metrics
        metrics[ACCEPTED] += accepted
        metrics[DRAFTED] += drafted
        self.tick(2)

    def degrade(self) -> None:
        """Close two windows below the floor, which trips the watch."""
        self.window(50, 1_000)
        self.window(20, 1_000)

    def copies(self, *replies: str | None) -> None:
        """Answer one copy probe per reply (None copies faithfully)."""
        for reply in replies:
            self.transport.node(HEAD).copy_reply = reply
            self.tick(2)

    def quality(self) -> dict:
        return self.watched()["quality_watch"]

    def test_acceptance_above_the_floor_is_not_reported(self) -> None:
        self.watch()
        for _window in range(3):
            self.window(300, 1_000)

        self.assertEqual([], self.operations(QUALITY_REPORT))
        self.assertEqual(
            {
                "min_acceptance_percent": 12,
                "consecutive_windows": 2,
                "recover": False,
                "acceptance_percent": 30.0,
                "low_windows": 0,
                "copy_probe": None,
            },
            self.quality(),
        )

    def test_low_acceptance_is_reported_and_left_alone(self) -> None:
        self.watch()
        self.window(50, 1_000)
        self.assertEqual(1, self.quality()["low_windows"])
        self.window(20, 1_000)
        self.tick()

        report = self.latest(QUALITY_REPORT)
        self.assertEqual("watchdog", report.requester)
        self.assertIn(
            "below 12 % for 2 windows in a row (5 %, 2 %)", report.error_message
        )
        self.assert_left_to_the_operator(report, "output_degraded")
        item = self.watched()
        self.assertEqual(("needs-attention", True), (item["state"], item["degraded"]))

    def test_a_quality_report_keeps_the_windows_metrics_and_kernel_faults(
        self,
    ) -> None:
        self.watch()
        self.transport.node(HEAD).kernel_log.append(XID)
        self.degrade()

        report = self.latest(QUALITY_REPORT)
        bundle = json.loads(
            (self.home / "logs" / report.result["support_bundle"]).read_text()
        )
        self.assertEqual(
            [(50, 1_000, 5.0), (20, 1_000, 2.0)],
            [
                (
                    window["accepted_tokens"],
                    window["drafted_tokens"],
                    window["acceptance_percent"],
                )
                for window in bundle["trigger"]["windows"]
            ],
        )
        self.assertIn(f"{DRAFTED} 2000.0", bundle["metrics"])
        self.assertEqual([XID], bundle["ranks"][0]["kernel_faults"])

    def test_counters_that_cannot_be_read_keep_the_window_open(self) -> None:
        self.watch()
        self.window(50, 1_000)
        metrics = self.transport.node(HEAD).metrics
        counters = dict(metrics)
        metrics.clear()
        self.tick(2)
        metrics.update(counters)
        self.window(20, 1_000)

        self.assertEqual(1, len(self.operations(QUALITY_REPORT)))

    def test_a_load_starts_the_windows_over(self) -> None:
        self.watch()
        self.window(50, 1_000)
        self.load(self.profile.profile_id, "operator-load")
        self.window(20, 1_000)
        self.window(20, 1_000)

        self.assertEqual([], self.operations(QUALITY_REPORT))
        self.assertEqual(1, self.quality()["low_windows"])

    def test_a_window_above_the_floor_clears_the_low_count(self) -> None:
        self.watch()
        self.window(50, 1_000)
        self.window(300, 1_000)
        self.window(50, 1_000)

        self.assertEqual([], self.operations(QUALITY_REPORT))
        self.assertEqual(1, self.quality()["low_windows"])

    def test_windows_with_few_drafted_tokens_are_not_counted(self) -> None:
        self.watch()
        self.window(50, 1_000)
        self.window(5, 999)
        self.window(900, 999)
        self.assertEqual([], self.operations(QUALITY_REPORT))
        self.window(20, 1_000)

        self.assertEqual(1, len(self.operations(QUALITY_REPORT)))

    def test_an_uncounted_window_does_not_trip_a_lowered_window_count(self) -> None:
        self.watch(replace(WATCH, consecutive_windows=3))
        self.degrade()
        self.app = self.application(replace(self.profile, quality_watch=WATCH))
        self.window(0, 10)
        self.assertEqual([], self.operations(QUALITY_REPORT))
        self.window(20, 1_000)

        self.assertEqual(3, len(self.latest(QUALITY_REPORT).request["windows"]))

    def test_a_restarted_server_starts_the_windows_over(self) -> None:
        for name, restart in (
            ("counters reset", {ACCEPTED: 0.0, DRAFTED: 0.0}),
            ("new process", {STARTED: 2.0, ACCEPTED: 5_000.0, DRAFTED: 50_000.0}),
        ):
            with self.subTest(name):
                self.watch()
                self.window(50, 1_000)
                self.transport.node(HEAD).metrics.update(restart)
                self.tick(2)
                self.window(20, 1_000)

                self.assertEqual([], self.operations(QUALITY_REPORT))
                self.assertEqual(1, self.quality()["low_windows"])

    def test_a_server_without_draft_counters_is_never_reported(self) -> None:
        self.build(quality=WATCH)
        self.tick(6)

        self.assertEqual([], self.operations(QUALITY_REPORT))
        self.assertIsNone(self.quality()["acceptance_percent"])

    def test_nothing_is_read_while_paused_and_resuming_starts_over(self) -> None:
        self.watch()
        self.window(50, 1_000)
        reads = self.transport.calls.count(("metrics", HEAD, DEPLOYMENT))
        self.watchdog.save({"paused": True})
        self.window(20, 1_000)
        self.assertEqual(
            reads, self.transport.calls.count(("metrics", HEAD, DEPLOYMENT))
        )
        self.watchdog.save({"paused": False})
        self.tick()
        self.window(20, 1_000)

        self.assertEqual([], self.operations(QUALITY_REPORT))
        self.assertEqual(1, self.quality()["low_windows"])

    def test_degraded_output_is_recovered_with_recover_and_load(self) -> None:
        self.watch(RECOVERING, AUTO_RECOVER)
        self.degrade()
        report = self.latest(QUALITY_REPORT)
        self.assertEqual("quality_recovery_scheduled", self.outcome(report))
        self.tick(2)

        self.assert_recovered_after(report)
        self.assert_notified("output is degraded", "is serving again")

    def test_the_hold_keeps_the_degraded_server_running(self) -> None:
        self.watch(HOLDING, AUTO_RECOVER)
        self.degrade()
        self.tick(2)

        report = self.latest(QUALITY_REPORT)
        not_before = datetime.fromisoformat(
            report.result["auto_recovery"]["not_before"]
        )
        self.assertGreater((not_before - datetime.now(UTC)).total_seconds(), 3_500)
        self.assertEqual([], self.operations(RECOVER))
        self.assertEqual(DEPLOYMENT, self.transport.node(HEAD).active_deployment_id)
        item = self.watched()
        self.assertEqual(
            ("recovery-scheduled", True), (item["state"], item["degraded"])
        )

    def test_a_quality_recovery_cancelled_by_a_lost_node_is_decided_again(
        self,
    ) -> None:
        self.watch(RECOVERING, AUTO_RECOVER)
        self.degrade()
        self.transport.node(WORKER).reachable = False
        self.tick()
        cancelled = self.latest(RECOVER)
        self.assertEqual(
            (OperationState.CANCELLED, "recovery_not_started"),
            (cancelled.state, self.outcome(cancelled)),
        )
        self.assertEqual(DEPLOYMENT, self.transport.node(HEAD).active_deployment_id)
        self.transport.node(WORKER).reachable = True
        self.tick(2)

        self.assertEqual([], self.operations(CRASH_REPORT))
        first, second = reversed(self.operations(QUALITY_REPORT))
        self.assertEqual(first.request["windows"], second.request["windows"])
        self.assertIs(OperationState.SUCCEEDED, self.latest(RECOVER).state)
        self.assertEqual("ready", self.deployment().observed_state)

    def test_a_quality_schedule_is_decided_again_after_a_catalog_change(
        self,
    ) -> None:
        self.watch(HOLDING, AUTO_RECOVER)
        self.degrade()
        self.app = self.application(self.profile)
        self.tick()

        self.assertEqual([], self.operations(CRASH_REPORT))
        self.assertEqual(
            [OperationState.SUCCEEDED, OperationState.SUCCEEDED],
            [report.state for report in self.operations(QUALITY_REPORT)],
        )
        self.assertEqual("recovery-scheduled", self.watched()["state"])
        self.assertEqual([], self.operations(RECOVER))

    def test_a_lowered_floor_ends_the_degradation_when_decided_again(self) -> None:
        self.watch(HOLDING, AUTO_RECOVER)
        self.degrade()
        self.app = self.application(
            replace(
                self.profile,
                quality_watch=replace(HOLDING, min_acceptance_percent=2),
            )
        )
        self.tick()

        report = self.latest(QUALITY_REPORT)
        self.assertEqual("degradation_not_confirmed", self.outcome(report))
        self.assertEqual("watching", self.watched()["state"])
        self.assertEqual("ready", self.deployment().observed_state)
        self.assertEqual([], self.operations(RECOVER))

    def test_a_crash_during_the_hold_is_recovered_without_another_hold(
        self,
    ) -> None:
        self.watch(HOLDING, AUTO_RECOVER)
        self.degrade()
        exit_container(self.transport, HEAD)
        self.app = self.application(self.profile)
        self.tick(2)

        self.assertIs(OperationState.SUCCEEDED, self.latest(LOAD).state)
        self.assertEqual("ready", self.deployment().observed_state)

    def test_degradation_after_a_spent_budget_needs_attention(self) -> None:
        self.watch(RECOVERING, AutoRecovery(enabled=True, max_attempts=1))
        self.degrade()
        self.tick(2)
        self.degrade()

        report = self.latest(QUALITY_REPORT)
        self.assertEqual("crash_loop_detected", report.error_code)
        self.assertEqual(1, len(self.operations(RECOVER)))

    def test_faithful_copies_are_not_reported(self) -> None:
        self.build(quality=COPYING)
        self.copies(None, None, None)

        self.assertEqual([], self.operations(QUALITY_REPORT))
        self.assertEqual(
            {"consecutive_failures": 2, "failures": 0, "last": "pass"},
            self.quality()["copy_probe"],
        )

    def test_failed_copies_in_a_row_are_reported_without_the_reply(self) -> None:
        self.build(quality=COPYING)
        self.copies(MISCOPIED, MISCOPIED)

        report = self.latest(QUALITY_REPORT)
        self.assertEqual("output_degraded", report.error_code)
        self.assertIn(
            "failed 2 copy probes in a row (lines copied exactly: 1 of 2, 1 of 2)",
            report.error_message,
        )
        bundle = (self.home / "logs" / report.result["support_bundle"]).read_text()
        self.assertEqual(
            [(1, 2), (1, 2)],
            [
                (failure["matched_lines"], failure["lines"])
                for failure in json.loads(bundle)["trigger"]["copy_failures"]
            ],
        )
        self.assertNotIn("sum(x for x", bundle)

    def test_a_faithful_copy_clears_the_failures(self) -> None:
        self.build(quality=COPYING)
        self.copies(MISCOPIED, None, MISCOPIED)

        self.assertEqual([], self.operations(QUALITY_REPORT))
        self.assertEqual(1, self.quality()["copy_probe"]["failures"])

    def test_probes_without_a_reply_are_not_counted(self) -> None:
        self.build(quality=COPYING)
        self.copies(MISCOPIED, "")
        self.assertEqual([], self.operations(QUALITY_REPORT))
        self.assertEqual("inconclusive", self.quality()["copy_probe"]["last"])
        self.copies(MISCOPIED)

        self.assertEqual(1, len(self.operations(QUALITY_REPORT)))

    def test_a_queued_copy_probe_does_not_hold_up_crash_detection(self) -> None:
        self.build(quality=COPYING)
        held = HeldExecutor()
        self.watchdog = self.make_watchdog(held)
        self.tick(4)
        self.crash()

        self.assertEqual(1, len(held.futures))
        self.assertEqual(1, len(self.operations(CRASH_REPORT)))

    def test_a_probe_dropped_by_a_pause_never_counts(self) -> None:
        self.build(quality=COPYING)
        held = HeldExecutor()
        self.watchdog = self.make_watchdog(held)
        self.tick()
        self.watchdog.save({"paused": True})
        self.watchdog.save({"paused": False})
        self.tick(2)
        self.assertEqual(1, len(held.futures))
        held.futures[0].set_result(CopyResult("fail", 1, 2))
        self.tick()

        self.assertEqual(2, len(held.futures))
        self.assertEqual(0, self.quality()["copy_probe"]["failures"])

    def test_a_copy_trip_is_decided_again_on_its_failures(self) -> None:
        self.build(
            AUTO_RECOVER,
            quality=replace(COPYING, recover=True, hold_s=3_600),
        )
        self.copies(MISCOPIED, MISCOPIED)
        self.app = self.application(self.profile)
        self.tick()

        first, second = reversed(self.operations(QUALITY_REPORT))
        self.assertEqual(
            first.request["copy_failures"], second.request["copy_failures"]
        )
        self.assertEqual("recovery-scheduled", self.watched()["state"])

    def test_recovery_and_quality_watch_are_refused_for_llama_cpp(self) -> None:
        for name, policy, message in (
            ("auto_recover", {"auto_recover": AUTO_RECOVER}, "shared"),
            ("quality_watch", {"quality_watch": WATCH}, "vLLM's speculative"),
        ):
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                replace(
                    MIMO,
                    profile_id="single",
                    backend=Backend.LLAMA_CPP,
                    deployment_mode=DeploymentMode.INDEPENDENT,
                    node_count=1,
                    node_selector=NodeSelector(allowed_node_ids=frozenset({HEAD})),
                    **policy,
                )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
