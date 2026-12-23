# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Unit coverage for the identifier-only local application service."""

from __future__ import annotations

import itertools
import re
import tempfile
import threading
import time
import unittest
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from harness import wait_until

from controller.app import ApplicationError, ControllerApplication
from controller.config import load_nodes, load_profiles
from controller.domain import Backend, DeploymentMode, ModelProfile, NodeSelector
from controller.host import ServiceHost
from controller.main import start_parent_watchdog
from controller.operations import (
    RECIPE_ACTIONS,
    DeploymentRecord,
    OperationAction,
    OperationPhase,
    OperationRecord,
    OperationState,
)
from controller.paths import AppPaths
from controller.persistence import OperationJournal
from controller.projection import project_deployment
from controller.resources import safe_result, safe_text, unread_node_message
from controller.transport.base import NodeObservation, UnitState
from controller.transport.fake import FakeNode, FakeNodeTransport
from controller.transport.managed_ssh import ManagedSSHTransport

EXAMPLES = Path(__file__).resolve().parents[2] / "config" / "examples"
NODES = load_nodes(EXAMPLES / "nodes.cluster.example.json")
FIRST, SECOND = (node.node_id for node in NODES)
(MIMO_PROFILE,) = load_profiles(EXAMPLES / "profiles")
MIMO_LOAD = {"profile_id": MIMO_PROFILE.profile_id, "node_ids": [FIRST, SECOND]}
SINGLE_PROFILE = replace(
    MIMO_PROFILE,
    profile_id="single-node",
    api_alias="single-alias",
    backend=Backend.LLAMA_CPP,
    deployment_mode=DeploymentMode.INDEPENDENT,
    node_count=1,
    node_selector=NodeSelector(allowed_node_ids=frozenset({FIRST})),
    artifact=replace(MIMO_PROFILE.artifact, size_bytes=8 * 1024**3),
    readiness=replace(MIMO_PROFILE.readiness, expected_alias="single-alias"),
)
TERMINAL_STATES = {"succeeded", "failed", "cancelled", "needs-attention"}


class ControllerApplicationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.build(MIMO_PROFILE)

    def build(self, *profiles: ModelProfile) -> None:
        self.journal = OperationJournal()
        self.transport = FakeNodeTransport(
            {
                node.node_id: FakeNode(
                    node.node_id, baseline_free_memory_bytes=128 * 1024**3
                )
                for node in NODES
            }
        )
        self.app = ControllerApplication(
            nodes=NODES,
            profiles=profiles,
            journal=self.journal,
            transport=self.transport,
            start_reconciliation=False,
            owns_journal=False,
        )
        self.addCleanup(self.journal.close)
        self.addCleanup(self.app.close)

    def test_unobserved_node_is_unknown_and_failure_is_offline(self) -> None:
        self.assertEqual("unknown", self.app.get_node(FIRST)["state"])
        self.assertIsNone(self.app.get_node(FIRST)["last_refresh_at"])
        self.transport.node(FIRST).reachable = False
        self.app.refresh_observations((FIRST,))
        self.assertEqual("offline", self.app.get_node(FIRST)["state"])

    def test_service_stops_when_the_launcher_that_opted_in_is_gone(self) -> None:
        stopped = threading.Event()
        server = Mock(shutdown=stopped.set)
        shutdown_started = threading.Event()
        parent = [4321]
        for opted_in in ("0", "1"):
            with patch.dict("os.environ", DGX_CONTROLLER_EXIT_WITH_PARENT=opted_in):
                thread = start_parent_watchdog(
                    server,
                    shutdown_started,
                    getppid=lambda: parent[0],
                    interval_seconds=0.001,
                )
            self.assertEqual(opted_in == "1", thread is not None)
        self.assertFalse(stopped.is_set())
        parent[0] = 1
        self.assertTrue(stopped.wait(1))
        # A later SIGTERM must not start a second shutdown.
        self.assertTrue(shutdown_started.is_set())
        thread.join(timeout=1)
        self.assertFalse(thread.is_alive())

    def test_projection_only_uses_reviewed_configuration_and_preserves_alias(
        self,
    ) -> None:
        profile = MIMO_PROFILE
        spec = project_deployment(profile, NODES, deployment_id="dep-reviewed")

        self.assertEqual(profile.api_alias, spec.expected_alias)
        self.assertEqual(tuple(node.node_id for node in NODES), spec.node_ids)
        self.assertEqual(profile.runner.script_id, spec.profile["runner"]["script_id"])
        self.assertEqual(
            profile.runner.expected_sha256, spec.profile["runner"]["expected_sha256"]
        )
        self.assertEqual(
            profile.safety.minimum_free_memory_mib_before_start * 1024 * 1024,
            spec.minimum_free_memory_bytes,
        )
        self.assertNotIn("command", spec.profile)
        self.assertEqual(profile.readiness.poll_interval_s, spec.readiness_poll_seconds)
        canary = profile.readiness.completion_canary
        self.assertEqual(
            {
                "enabled": canary.enabled,
                "timeout_s": canary.timeout_s,
                "max_tokens": canary.max_tokens,
                "prompt": canary.prompt,
                "completion_path": profile.endpoint.completion_path,
            },
            spec.profile["completion_canary"],
        )

    def test_switch_refreshes_the_node_it_stopped_outside_the_new_placement(
        self,
    ) -> None:
        self.build(MIMO_PROFILE, SINGLE_PROFILE)
        self._load_mimo()

        switch = self.app.submit_load(
            {"profile_id": SINGLE_PROFILE.profile_id, "node_ids": [FIRST]},
            idempotency_key="switch-to-one",
        )

        self.assertEqual("succeeded", self._wait_terminal(switch["id"])["state"])
        self._wait_until(lambda: self.app.get_node(SECOND)["state"] == "idle")

    def test_each_model_record_names_the_profile_it_describes(self) -> None:
        # Profiles that share weights share a model id; the UI tells them apart
        # by profile id.
        self.build(MIMO_PROFILE, SINGLE_PROFILE)
        self.assertEqual(
            [MIMO_PROFILE.profile_id, SINGLE_PROFILE.profile_id],
            [model["profile_id"] for model in self.app.list_models()],
        )

    def test_reviewed_profile_reports_weights_but_no_recipe_reservation(self) -> None:
        (profile,) = self.app.list_profiles()

        self.assertEqual(
            MIMO_PROFILE.artifact.size_bytes
            or MIMO_PROFILE.artifact.primary_size_bytes,
            profile["weights_bytes"],
        )
        self.assertIsNone(profile["gpu_memory_utilization"])
        self.assertIsNone(profile["reserved_memory_bytes"])

    def test_operation_result_exposes_only_text_free_canary_evidence(self) -> None:
        result = safe_result(
            {
                "deployment_id": "dep-a",
                "completion_canary": {
                    "node_id": "spark-a",
                    "passed": True,
                    "http_status": 200,
                    "latency_ms": 840,
                    "completion_tokens": 3,
                    "finish_reason": "stop",
                    "prompt": "Reply with OK.",
                    "content": "OK",
                },
            }
        )

        self.assertEqual(
            {
                "node_id": "spark-a",
                "passed": True,
                "http_status": 200,
                "latency_ms": 840,
                "completion_tokens": 3,
                "finish_reason": "stop",
            },
            result["completion_canary"],
        )

    def test_invalid_duplicate_placement_is_rejected_before_journaling(self) -> None:
        with self.assertRaises(ApplicationError) as raised:
            self.app.submit_load(
                {**MIMO_LOAD, "node_ids": [FIRST, FIRST]}, idempotency_key="duplicate"
            )

        self.assertEqual("invalid_placement", raised.exception.code)
        self.assertEqual([], self.journal.list_operations())

    def test_mimo_projection_assigns_worker_then_control_head(self) -> None:
        spec = project_deployment(MIMO_PROFILE, NODES, deployment_id="dep-mimo")

        self.assertEqual(
            ("head", "worker"),
            tuple(assignment.role for assignment in spec.assignments),
        )
        self.assertEqual("http://192.0.2.10:8888", spec.endpoint)
        self.assertEqual(88883822114, spec.profile["required_memory_bytes"])

    def test_load_is_idempotent_durable_and_never_accepts_script_input(self) -> None:
        with self.assertRaises(ApplicationError) as raised:
            self.app.submit_load(
                {**MIMO_LOAD, "script_path": "/unreviewed.sh"},
                idempotency_key="load-with-path",
            )
        self.assertEqual("invalid_request", raised.exception.code)
        self.assertEqual([], self.journal.list_operations())

        loaded = self._load_mimo()
        replay = self.app.submit_load(MIMO_LOAD, idempotency_key="load")

        self.assertEqual(loaded["id"], replay["id"])
        self.assertEqual(1, len(self.journal.list_operations()))
        self.assertEqual(
            MIMO_PROFILE.api_alias, self.transport.observe(FIRST).served_aliases[0]
        )
        deployment = self.app.list_deployments()[0]
        self.assertEqual("ready", deployment["state"])
        self.assertEqual(MIMO_PROFILE.api_alias, deployment["alias"])
        self._wait_until(
            lambda: [node["runtime_version"] for node in self.app.list_nodes()]
            == ["vLLM", "vLLM"]
        )

    def test_unload_reuses_existing_operation_for_idempotency_key(self) -> None:
        self._load_mimo()
        deployment_id = self.app.list_deployments()[0]["id"]

        first = self.app.submit_unload(deployment_id, idempotency_key="unload-reviewed")
        replay = self.app.submit_unload(
            deployment_id, idempotency_key="unload-reviewed"
        )

        self.assertEqual(first["id"], replay["id"])
        self.assertEqual("succeeded", self._wait_terminal(first["id"])["state"])
        self.assertEqual("stopped", self.app.list_deployments()[0]["state"])
        self._wait_until(lambda: self.app.get_node(FIRST)["state"] == "idle")
        node = self.app.get_node(FIRST)
        self.assertIsNone(node["active_model_alias"])
        self.assertIsNone(node["deployment"])

    def test_reconcile_is_a_durable_read_only_operation(self) -> None:
        submitted = self.app.submit_reconcile(idempotency_key="reconcile-all")

        operation = self._wait_terminal(submitted["id"])

        self.assertEqual("reconcile", operation["action"])
        self.assertEqual("succeeded", operation["state"])
        self.assertIn("ready_deployments", operation["result"])

    def test_a_reconcile_that_reads_the_nodes_cannot_be_cancelled(self) -> None:
        observe = self.transport.observe
        refusals: list[str | None] = []

        def cancel_then_observe(node_id: str) -> NodeObservation:
            (reconcile,) = self.journal.list_operations()
            refusal = None
            try:
                self.app.cancel_operation(reconcile.id, idempotency_key="cancel")
            except ApplicationError as error:
                refusal = error.code
            refusals.append(refusal)
            return observe(node_id)

        with patch.object(self.transport, "observe", cancel_then_observe):
            submitted = self.app.submit_reconcile(idempotency_key="reconcile")
            operation = self._wait_terminal(submitted["id"])
        # The worker observes once more after the end, when a cancel does nothing.
        self.assertEqual("operation_not_cancellable", refusals[0])
        self.assertEqual("succeeded", operation["state"])
        self.assertIn("ready_deployments", operation["result"])

    def test_finished_reconcile_leaves_a_fresh_node_view(self) -> None:
        self.app.refresh_observations()
        self.transport.seed_deployment(
            FIRST, deployment_id="foreign", alias="foreign", managed=False
        )

        submitted = self.app.submit_reconcile(idempotency_key="reconcile-fresh")
        self._wait_terminal(submitted["id"])

        self.assertEqual("unmanaged", self.app.get_node(FIRST)["state"])

    def test_a_failed_launch_shows_as_degraded_while_its_container_runs(self) -> None:
        for running in (True, False):
            observed = NodeObservation(
                FIRST,
                True,
                1,
                unit_state=UnitState.FAILED,
                deployment_id="dep",
                managed=True,
                facts={"container_running": running},
            )
            with (
                self.subTest(container_running=running),
                patch.object(self.transport, "observe", return_value=observed),
            ):
                self.app.refresh_observations((FIRST,))
                self.assertEqual("degraded", self.app.get_node(FIRST)["state"])

    def test_a_bug_in_a_runner_ends_its_operation_as_failed(self) -> None:
        def claim_and_fail(operation_id: str) -> None:
            self.journal.claim_operation(operation_id)
            raise RuntimeError("bug")

        for name, bug in (("queued", RuntimeError("bug")), ("running", claim_and_fail)):
            with (
                self.subTest(name),
                patch.object(self.app.orchestrator, "run", side_effect=bug),
            ):
                submitted = self.app.submit_load(MIMO_LOAD, idempotency_key=name)
                operation = self._wait_terminal(submitted["id"])
                self.assertEqual("failed", operation["state"])
                self.assertEqual(
                    "application_worker_failed", operation["error"]["code"]
                )

    def test_an_end_the_engine_could_not_write_tells_whether_nodes_changed(
        self,
    ) -> None:
        run = self.app.orchestrator.run

        def run_without_its_last_write(operation_id: str) -> object:
            with patch.object(self.journal, "finish", side_effect=OSError("disk full")):
                return run(operation_id)

        with patch.object(self.app.orchestrator, "run", run_without_its_last_write):
            for reachable, state in ((False, "failed"), (True, "needs-attention")):
                with self.subTest(state):
                    self.transport.node(SECOND).reachable = reachable
                    submitted = self.app.submit_load(MIMO_LOAD, idempotency_key=state)
                    operation = self._wait_terminal(submitted["id"])
                    self.assertEqual(state, operation["state"])
                    self.assertEqual(
                        "application_worker_failed", operation["error"]["code"]
                    )

    def test_worker_is_busy_until_it_has_refreshed_the_nodes(self) -> None:
        refreshing, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def refresh(_node_ids: object) -> None:
            refreshing.set()
            release.wait(10)

        with patch.object(self.app, "refresh_observations", refresh):
            loaded = self._load_mimo()
            self.assertTrue(refreshing.wait(5))
            self.assertEqual("succeeded", self.app.get_operation(loaded["id"])["state"])
            self.assertTrue(self.app.has_active_lifecycle_operation())
            self.assertFalse(self.app.close_if_idle())
            release.set()
            self._wait_until(self.app.close_if_idle)

    def test_shutdown_cancels_what_waits_behind_a_running_operation(self) -> None:
        deployment = self._load_on_this_thread()
        running, closing = threading.Event(), threading.Event()
        self.addCleanup(closing.set)
        observe = self.transport.observe

        def observe_during_the_shutdown(node_id: str) -> NodeObservation:
            running.set()
            closing.wait(10)
            return observe(node_id)

        with patch.object(self.transport, "observe", observe_during_the_shutdown):
            first = self.app.submit_reconcile(idempotency_key="reconcile")
            self.assertTrue(running.wait(5))
            waiting = self.app.submit_unload(deployment.id, idempotency_key="unload")
            shutdown = threading.Thread(target=self.app.close)
            shutdown.start()
            self._wait_until(lambda: self.app._closed)
            closing.set()
            shutdown.join(5)
        self.assertEqual("succeeded", self.app.get_operation(first["id"])["state"])
        self.assertEqual("cancelled", self.app.get_operation(waiting["id"])["state"])
        self.assertEqual("ready", self.app.list_deployments()[0]["state"])

    def test_closed_application_cancels_what_it_cannot_run(self) -> None:
        self.app.close()

        with self.assertRaises(ApplicationError) as raised:
            self.app.submit_load(MIMO_LOAD, idempotency_key="late")

        self.assertEqual("controller_shutting_down", raised.exception.code)
        (record,) = self.journal.list_operations()
        self.assertEqual("cancelled", record.state.value)

    def test_an_operation_claimed_during_its_cancel_keeps_running(self) -> None:
        read = self.journal.get_operation

        def read_before_the_worker_claims(operation_id: str) -> OperationRecord | None:
            record = read(operation_id)
            self.journal.claim_operation(operation_id)
            return record

        for action in OperationAction:
            if action in RECIPE_ACTIONS:
                continue
            operation, _ = self.journal.create_or_get_operation(
                action=action,
                idempotency_key=action.value,
                request={},
                node_ids=(FIRST,),
            )
            with self.subTest(action.value):
                with (
                    patch.object(
                        self.journal, "get_operation", read_before_the_worker_claims
                    ),
                    self.assertRaises(ApplicationError) as raised,
                ):
                    self.app.cancel_operation(operation.id, idempotency_key="cancel")
                self.assertEqual("operation_not_cancellable", raised.exception.code)
                self.assertIs(OperationState.RUNNING, read(operation.id).state)

    def test_a_cancelled_operation_never_runs_and_blocks_nothing(self) -> None:
        cancelled = threading.Event()
        self.addCleanup(cancelled.set)
        run = self.app.orchestrator.run

        def run_after_the_cancel(operation_id: str) -> OperationRecord:
            cancelled.wait(5)
            return run(operation_id)

        with patch.object(self.app.orchestrator, "run", run_after_the_cancel):
            queued = self.app.submit_load(MIMO_LOAD, idempotency_key="cancelled")
            operation = self.app.cancel_operation(
                queued["id"], idempotency_key="cancel"
            )
            cancelled.set()
            self._wait_until(self.app.lifecycle_idle)
        self.assertEqual("cancelled", operation["state"])
        self.assertEqual(operation, self.app.get_operation(queued["id"]))
        self.assertEqual(
            ["operation_queued", "operation_cancelled"],
            [event.code for event in self.journal.events(queued["id"])],
        )
        self.assertEqual([], self.app.list_deployments())
        loaded = self.app.submit_load(MIMO_LOAD, idempotency_key="next")
        self.assertEqual("succeeded", self._wait_terminal(loaded["id"])["state"])

    def test_unrecognized_runtime_is_not_assigned_historical_deployment(self) -> None:
        record = self._load_on_this_thread()
        self.journal.save_deployment(replace(record, observed_state="unknown"))
        observed = NodeObservation(
            FIRST,
            True,
            1,
            unit_state=UnitState.RUNNING,
            active_alias=MIMO_PROFILE.api_alias,
            served_aliases=(MIMO_PROFILE.api_alias,),
            endpoint_healthy=True,
        )
        with patch.object(self.transport, "observe", return_value=observed):
            self.app.refresh_observations((FIRST,))
        node = self.app.get_node(FIRST)
        self.assertIsNone(node["deployment"])
        self.assertEqual("unmanaged", node["state"])
        self.assertEqual(MIMO_PROFILE.api_alias, node["active_model_alias"])

    def test_observed_deployment_wins_over_newer_historical_record(self) -> None:
        record = self._load_on_this_thread()
        self.journal.save_deployment(
            replace(record, id="dep-history", observed_state="unknown")
        )
        self.app.refresh_observations()
        self.assertEqual(record.id, self.app.get_node(FIRST)["deployment"]["id"])

    def test_recover_resets_only_the_reviewed_cluster_placement(self) -> None:
        deployment_id = "dep-" + MIMO_PROFILE.profile_id
        for node in NODES:
            self.transport.seed_deployment(
                node.node_id,
                deployment_id=deployment_id,
                alias=MIMO_PROFILE.api_alias,
                memory_bytes=32 * 1024**3,
                managed=False,
                endpoint_healthy=False,
            )
        submitted = self.app.submit_recover(
            {"profile_id": MIMO_PROFILE.profile_id, "confirmation": True},
            idempotency_key="recover-reviewed-cluster",
        )
        operation = self._wait_terminal(submitted["id"])
        self.assertEqual("succeeded", operation["state"])
        self.assertTrue(operation["result"]["recovered"])
        self.assertTrue(
            all(
                self.transport.observe(node.node_id).unit_state.value == "stopped"
                for node in NODES
            )
        )

    def test_operation_resource_uses_immutable_claim_event_for_started_at(self) -> None:
        ticks = itertools.count()
        clock = patch(
            "controller.persistence.utc_now",
            lambda: f"2026-01-01T00:00:{next(ticks):02d}.000+00:00",
        )
        with clock:
            queued, _created = self.journal.create_or_get_operation(
                action=OperationAction.RECONCILE,
                idempotency_key="started-at-regression",
                request={},
                node_ids=(FIRST,),
            )
            self.assertIsNone(self.app.get_operation(queued.id)["started_at"])

            claimed, claimed_now = self.journal.claim_operation(queued.id)
            self.assertTrue(claimed_now)
            started_event = next(
                event
                for event in self.journal.events(claimed.id)
                if event.code == "operation_started"
            )
            self.journal.advance(
                claimed.id,
                phase=OperationPhase.LOCKING,
                code="later_checkpoint",
                message="A later checkpoint must not replace the start time.",
            )

        resource = self.app.get_operation(claimed.id)
        self.assertEqual(started_event.created_at, resource["started_at"])
        self.assertNotEqual(resource["started_at"], resource["updated_at"])

    def test_a_long_run_of_slashes_is_redacted_in_linear_time(self) -> None:
        started = time.monotonic()
        self.assertEqual("/" * 1_000, safe_text("/" * 40_000))
        self.assertLess(time.monotonic() - started, 5)

    def test_log_and_error_text_are_redacted_before_browser_serialization(self) -> None:
        self.assertEqual(
            "Remote command detail redacted.", safe_text("ssh host bash -s")
        )
        self.assertNotIn("/private/key", safe_text("failed at /private/key"))
        self.assertIn("[redacted]", safe_text("token=top-secret"))
        unread = unread_node_message("node-a", "reset by peer; ssh exited")
        self.assertEqual(
            "The state of node-a could not be read: Remote command detail redacted.",
            safe_text(unread),
        )

    def test_a_refused_stop_stays_readable_but_not_the_command_around_it(self) -> None:
        script = EXAMPLES.parents[1] / "controller/recipes/templates/vllm-release"
        [refusal] = re.findall(
            r'echo "([^"]*;[^"]*)"', (script / "stop.sh").read_text()
        )
        refusal = refusal.replace("$CONTAINER_NAME", "dgxc-g-qwen3-8b-1a2b3c")
        shown = refusal.replace(";", ",")
        report = "Rollback could not be proven: permission denied on node-a. {}. Retry."
        self.assertEqual(shown, safe_text(refusal))
        self.assertEqual(report.format(shown), safe_text(report.format(refusal)))
        for command in (
            f"docker login -p hunter2; {refusal}; cd x",
            f"{refusal} --password x",
            f"ssh node {refusal}",
            refusal.replace("dgxc-g-qwen3-8b-1a2b3c", "192.0.2.7"),
            refusal.replace("dgxc-g-qwen3-8b-1a2b3c", "dgxc-spark.example"),
        ):
            with self.subTest(command):
                self.assertEqual("Remote command detail redacted.", safe_text(command))

    def test_live_factory_wires_only_configured_ssh_and_systemd_boundaries(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            host = ServiceHost(
                paths=AppPaths(home / "config", home / "data", home / "logs").ensure(),
                mode="live",
                nodes_path=EXAMPLES / "nodes.cluster.example.json",
                profile_dirs=(EXAMPLES / "profiles",),
                start_reconciliation=False,
            )
            try:
                app = host.app
                self.assertIsNotNone(app)
                self.assertIsInstance(app.transport, ManagedSSHTransport)
                self.assertEqual(FIRST, app.list_nodes()[0]["id"])
            finally:
                host.close()

    def _load_mimo(self) -> dict:
        submitted = self.app.submit_load(MIMO_LOAD, idempotency_key="load")
        operation = self._wait_terminal(submitted["id"])
        self.assertEqual("succeeded", operation["state"])
        return operation

    def _load_on_this_thread(self) -> DeploymentRecord:
        """Load without the worker, whose later node refresh would race the test."""
        spec = project_deployment(MIMO_PROFILE, NODES, deployment_id="dep-current")
        queued, _ = self.app.orchestrator.submit_load(spec, idempotency_key="load")
        loaded = self.app.orchestrator.run(queued.id)
        self.assertEqual("succeeded", loaded.state.value)
        return self.journal.get_deployment(spec.deployment_id)

    def _wait_terminal(self, operation_id: str) -> dict:
        # The worker refreshes the node view only after the operation turns
        # terminal, so node assertions that follow must poll.
        self._wait_until(
            lambda: self.app.get_operation(operation_id)["state"] in TERMINAL_STATES
        )
        return self.app.get_operation(operation_id)

    def _wait_until(self, condition: Callable[[], bool]) -> None:
        wait_until(self, condition, timeout=5)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
