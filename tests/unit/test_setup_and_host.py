# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Onboarding wizard rules and the setup-mode -> configured -> recipe host flow."""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

from catalog_fakes import QWEN_LINK, fixture_catalog
from discovery_fakes import assert_discovery_error
from harness import wait_until

from controller.app import ApplicationError
from controller.config import load_nodes
from controller.discovery.hostkeys import KnownHostEntry
from controller.discovery.network import LocalNetwork
from controller.discovery.setup import (
    FakeDiscoveryBackend,
    RealDiscoveryBackend,
    SetupService,
)
from controller.discovery.sshkeys import KeyCandidate
from controller.host import ServiceHost, build_live_transport
from controller.operations import (
    OperationAction,
    OperationPhase,
    OperationRecord,
    OperationState,
)
from controller.paths import AppPaths
from controller.recipes.spec import RecipeError

FAKE_HOSTS = list(FakeDiscoveryBackend.NODES)
KEY_ID = "0123456789ab"
SAVE_FAKE_HOSTS = {"nodes": [{"host": host, "key_id": KEY_ID} for host in FAKE_HOSTS]}
QWEN_DRAFT = {
    "model_link": QWEN_LINK,
    "release_tag": "v0.31.0",
    "node_ids": ["spark-1a2b", "spark-3c4d"],
}


def temporary_paths(directory: str) -> AppPaths:
    home = Path(directory)
    return AppPaths(home / "config", home / "data", home / "logs").ensure()


def fake_keys(*_args, **_kwargs) -> list[KeyCandidate]:
    return [
        KeyCandidate(
            id=KEY_ID,
            path="/home/operator/.ssh/id_ed25519",
            display_path="~/.ssh/id_ed25519",
            source="ssh-dir",
            has_public_key=True,
            key_type="ssh-ed25519",
        )
    ]


class SetupFlowMixin:
    paths: AppPaths

    def connect(self, setup: SetupService, host: str, port: int = 22) -> dict:
        keys = setup.host_keys({"host": host, "port": port})["keys"]
        setup.trust_host_key(
            {
                "host": host,
                "port": port,
                "fingerprints": [key["fingerprint_sha256"] for key in keys],
            }
        )
        return setup.identify(
            {"host": host, "port": port, "user": "spark", "key_id": KEY_ID}
        )

    def onboard(self, setup: SetupService) -> list[dict]:
        """Identify both fake Sparks, then save them as the configured nodes."""
        identities = [self.connect(setup, host) for host in FAKE_HOSTS]
        setup.save_nodes(SAVE_FAKE_HOSTS)
        return identities


@patch("controller.discovery.sshkeys.find_key_candidates", fake_keys)
class SetupServiceTests(SetupFlowMixin, unittest.TestCase):
    def setUp(self) -> None:
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.paths = temporary_paths(self.directory)
        self.saved: list[bool] = []
        self.setup = SetupService(
            paths=self.paths,
            backend=FakeDiscoveryBackend(),
            on_nodes_saved=lambda: self.saved.append(True),
        )

    def test_refused_scan_targets_run_no_local_command(self) -> None:
        with patch.object(self.setup.backend, "local_networks") as local_networks:
            for targets, code in (
                (["8.8.8.0/24"], "scan_target_not_private"),
                (["10.0.0.0/8"], "scan_target_too_large"),
                ("10.0.0.0/24", "invalid_scan_target"),
                ([f"10.0.{i}.0/24" for i in range(9)], "invalid_scan_target"),
                ([], "no_scan_target"),
            ):
                with self.subTest(targets=targets), assert_discovery_error(self, code):
                    self.setup.start_scan({"targets": targets})
        local_networks.assert_not_called()

    def test_scan_accepts_eight_targets(self) -> None:
        targets = [f"10.0.{i}.0/24" for i in range(8)]
        self.assertEqual(
            targets, self.setup.start_scan({"targets": targets})["targets"]
        )

    def test_scan_without_targets_covers_more_than_eight_local_networks(self) -> None:
        networks = [
            LocalNetwork(f"en{i}", f"10.0.{i}.5", f"10.0.{i}.0/24") for i in range(9)
        ]
        with patch.object(self.setup.backend, "local_networks", return_value=networks):
            scan = self.setup.start_scan({})
        self.assertEqual([item.network for item in networks], scan["targets"])

    def test_scan_finds_the_fake_sparks(self) -> None:
        scan_id = self.setup.start_scan({})["id"]
        scan = wait_until(
            self,
            lambda: (found := self.setup.get_scan(scan_id))["state"] != "running"
            and found,
            timeout=2,
        )
        self.assertEqual(
            FAKE_HOSTS, [candidate["address"] for candidate in scan["candidates"]]
        )
        self.assertTrue(
            all(candidate["likely_spark"] for candidate in scan["candidates"])
        )

    def test_overview_defaults_the_ssh_user_to_the_local_login(self) -> None:
        for login, expected in (
            (["operator"], "operator"),
            (["Bad User"], ""),
            (OSError("none"), ""),
        ):
            with (
                self.subTest(login=login),
                patch("controller.discovery.setup.getpass.getuser", side_effect=login),
            ):
                self.assertEqual(expected, self.setup.overview()["default_ssh_user"])

    def test_host_keys_are_compared_with_the_operators_known_hosts(self) -> None:
        [presented] = self.setup.host_keys({"host": FAKE_HOSTS[0], "port": 22})["keys"]
        self.assertEqual("absent", presented["user_known_hosts"])
        fingerprint = presented["fingerprint_sha256"]
        setup = SetupService(
            paths=self.paths,
            backend=FakeDiscoveryBackend(
                user_known_hosts={
                    FAKE_HOSTS[0]: [KnownHostEntry("ssh-ed25519", fingerprint)],
                    FAKE_HOSTS[1]: [KnownHostEntry("ssh-ed25519", "SHA256:other")],
                    "192.168.50.12": None,
                }
            ),
        )
        for host, status in (
            (FAKE_HOSTS[0], "match"),
            (FAKE_HOSTS[1], "mismatch"),
            ("192.168.50.12", "unknown"),
        ):
            with self.subTest(host=host):
                [key] = setup.host_keys({"host": host, "port": 22})["keys"]
                self.assertEqual(status, key["user_known_hosts"])

    def test_real_backend_reads_only_the_given_known_hosts_file(self) -> None:
        missing = Path(self.directory) / "absent" / "known_hosts"
        backend = RealDiscoveryBackend(user_known_hosts_path=missing)
        self.assertEqual([], backend.user_known_hosts(FAKE_HOSTS[0], 22))
        relative = RealDiscoveryBackend(user_known_hosts_path=Path("known_hosts"))
        self.assertIsNone(relative.user_known_hosts(FAKE_HOSTS[0], 22))

    def test_trust_requires_the_currently_presented_fingerprint(self) -> None:
        with assert_discovery_error(self, "host_key_mismatch"):
            self.setup.trust_host_key(
                {"host": FAKE_HOSTS[0], "port": 22, "fingerprints": ["SHA256:forged"]}
            )
        self.assertFalse(self.paths.known_hosts_file.exists())

    def test_only_identified_nodes_can_be_saved(self) -> None:
        with assert_discovery_error(self, "node_not_identified"):
            self.setup.save_nodes(SAVE_FAKE_HOSTS)
        self.assertFalse(self.paths.nodes_file.exists())

    def test_a_nodes_file_with_a_byte_order_mark_can_be_extended(self) -> None:
        self.onboard(self.setup)
        first, second = json.loads(self.paths.nodes_file.read_text())["nodes"]
        document = json.dumps({"schema_version": 1, "nodes": [second]})
        self.paths.nodes_file.write_text(document, encoding="utf-8-sig")
        self.setup.save_nodes({"nodes": [{"host": FAKE_HOSTS[0], "key_id": KEY_ID}]})
        saved = [node.node_id for node in load_nodes(self.paths.nodes_file)]
        self.assertEqual([second["id"], first["id"]], saved)

    def test_saved_nodes_come_from_the_identity_probe(self) -> None:
        for identity in self.onboard(self.setup):
            self.assertTrue(identity["ok"], identity)
        nodes = load_nodes(self.paths.nodes_file)
        self.assertEqual(["spark-1a2b", "spark-3c4d"], [node.node_id for node in nodes])
        self.assertEqual(("10.10.10.1",), nodes[0].cluster_addresses)
        self.assertEqual("~/.ssh/id_ed25519", nodes[0].ssh.key_path)
        self.assertEqual([True], self.saved)

    def test_saved_ssh_port_reaches_ssh_with_the_pinned_host_key(self) -> None:
        host = FAKE_HOSTS[0]
        for port, token, port_words in (
            (22, host, []),
            (2222, f"[{host}]:2222", ["-p", "2222"]),
        ):
            with self.subTest(port=port):
                self.connect(self.setup, host, port)
                self.setup.save_nodes(
                    {"nodes": [{"host": host, "port": port, "key_id": KEY_ID}]}
                )
                saved = self.paths.nodes_file.read_text()
                self.assertEqual(port != 22, '"port"' in saved)
                pinned = self.paths.known_hosts_file.read_text().splitlines()[-1]
                self.assertEqual(token, pinned.split()[0])
                [node] = load_nodes(self.paths.nodes_file)
                transport, _recipes, _updates = build_live_transport(
                    [node], (), self.paths
                )
                with (
                    patch("controller.transport.ssh.os.path.isfile", return_value=True),
                    patch(
                        "controller.transport.ssh.subprocess.run",
                        return_value=CompletedProcess([], 255, "", ""),
                    ) as run,
                ):
                    transport.observe(node.node_id)
                argv = run.call_args.args[0]
                options = [*self.setup.known_hosts_options(), *port_words, "-i"]
                start = argv.index("-i") - len(options) + 1
                self.assertEqual(options, argv[start : argv.index("-i") + 1])

    def test_one_address_is_one_node_whatever_its_ssh_port(self) -> None:
        host = FAKE_HOSTS[0]
        nodes = [
            {"host": host, "port": port, "key_id": KEY_ID, "node_id": f"node-{port}"}
            for port in (22, 2222)
        ]
        for node in nodes:
            self.connect(self.setup, host, node["port"])
        suggested_ids = [{**node, "node_id": None} for node in nodes]
        for together in (nodes, suggested_ids):
            with assert_discovery_error(self, "invalid_node_config") as caught:
                self.setup.save_nodes({"nodes": together})
            self.assertIn("same address", caught.exception.message)
        self.assertFalse(self.paths.nodes_file.exists())
        for node in nodes:
            self.setup.save_nodes({"nodes": [node]})
        [saved] = load_nodes(self.paths.nodes_file)
        self.assertEqual(("node-2222", 2222), (saved.node_id, saved.ssh.port))

    def test_cluster_addresses_must_be_reported_by_the_node(self) -> None:
        self.connect(self.setup, FAKE_HOSTS[0])
        for address in ("203.0.113.9", [], {}, None):
            node = {
                "host": FAKE_HOSTS[0],
                "key_id": KEY_ID,
                "cluster_addresses": [address],
            }
            with (
                self.subTest(address=address),
                assert_discovery_error(self, "invalid_cluster_address"),
            ):
                self.setup.save_nodes({"nodes": [node]})

    def test_malformed_nodes_file_is_refused_and_kept(self) -> None:
        self.connect(self.setup, FAKE_HOSTS[0])
        request = {"nodes": [{"host": FAKE_HOSTS[0], "key_id": KEY_ID}]}
        for content, code in (
            (b"{", "nodes_file_unreadable"),
            (b"[]", "nodes_file_unreadable"),
            (b'{"nodes": [], "note": "B\xfcro"}', "nodes_file_unreadable"),
            (b'{"nodes": null}', "nodes_file_unreadable"),
            (b'{"nodes": {"id": "spark"}}', "nodes_file_unreadable"),
            (b'{"nodes": [1]}', "nodes_file_unreadable"),
            (b'{"nodes": [{}]}', "invalid_node_config"),
            (b'{"nodes": [{}, {}]}', "invalid_node_config"),
            (b'{"nodes": [{"id": []}]}', "invalid_node_config"),
            (
                b'{"nodes": [{"id": "x", "management_address": []}]}',
                "invalid_node_config",
            ),
            (b'{"nodes": [{"id": "x"}, {"id": "x"}]}', "duplicate_node_id"),
        ):
            with self.subTest(content=content):
                self.paths.nodes_file.write_bytes(content)
                with assert_discovery_error(self, code) as caught:
                    self.setup.save_nodes(request)
                self.assertEqual(content, self.paths.nodes_file.read_bytes())
                if code == "invalid_node_config":
                    self.assertIn("nodes.json", caught.exception.remediation)
        self.setup.save_nodes({**request, "replace": True})
        [node] = load_nodes(self.paths.nodes_file)
        self.assertEqual("spark-1a2b", node.node_id)


@patch("controller.discovery.sshkeys.find_key_candidates", fake_keys)
class HostFlowTests(SetupFlowMixin, unittest.TestCase):
    def setUp(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.paths = temporary_paths(directory)
        self.host = self.start_host()

    def start_host(self) -> ServiceHost:
        host = ServiceHost(
            paths=self.paths,
            mode="fake",
            catalog=fixture_catalog(),
            recipe_poll_interval_seconds=0,
        )
        self.addCleanup(host.close)
        return host

    def _wait(self, predicate, timeout: float = 5.0):
        return wait_until(self, predicate, timeout=timeout)

    @unittest.skipIf(os.geteuid() == 0, "root has access to everything")
    def test_a_configuration_without_access_is_reported_and_never_replaced(
        self,
    ) -> None:
        self.onboard(self.host.setup)
        saved = self.paths.nodes_file.read_bytes()
        for path, reason in (
            (self.paths.config_dir, "folder cannot be read: Permission denied"),
            (self.paths.nodes_file, "file cannot be read: [Errno 13]"),
        ):
            mode = path.stat().st_mode
            self.addCleanup(path.chmod, mode)
            path.chmod(0)
            with self.subTest(path.name):
                self.host.request_reload()
                self.assertIsNone(self.host.app)
                self.assertIn(reason, self.host.status()["config_error"]["message"])
                self.assertTrue(self.host.setup.overview()["nodes_file_exists"])
                for replace in (False, True):
                    with assert_discovery_error(self, "nodes_file_unreadable") as error:
                        self.host.setup.save_nodes(
                            {**SAVE_FAKE_HOSTS, "replace": replace}
                        )
                    self.assertIn("access", error.exception.remediation)
            path.chmod(mode)
            self.assertEqual(saved, self.paths.nodes_file.read_bytes())

    def test_a_link_to_a_missing_configuration_is_reported_and_kept(self) -> None:
        self.onboard(self.host.setup)
        nodes_file = self.paths.nodes_file
        # Such as a file on a volume that is not mounted at the moment.
        nodes_file.rename(self.paths.data_dir / "nodes.json")
        nodes_file.symlink_to(self.paths.data_dir / "volume" / "nodes.json")
        self.host.request_reload()

        self.assertIsNotNone(self.host.status()["config_error"])
        self.assertTrue(self.host.setup.overview()["nodes_file_exists"])
        for replace in (False, True):
            with (
                self.subTest(replace=replace),
                assert_discovery_error(self, "nodes_file_unreadable"),
            ):
                self.host.setup.save_nodes({**SAVE_FAKE_HOSTS, "replace": replace})
            self.assertTrue(nodes_file.is_symlink())

    def test_setup_mode_to_loaded_generated_recipe(self) -> None:
        self.assertIsNone(self.host.app)
        self.assertTrue(self.host.status()["setup_required"])
        self.onboard(self.host.setup)
        app = self.host.app
        self.assertIsNotNone(app)
        self.assertEqual([], app.list_profiles())

        draft = self.host.recipes.create_draft(QWEN_DRAFT)
        self.host.recipes.submit_prepare(
            draft["draft_id"], idempotency_key="prepare-flow"
        )
        profile_id = self._wait(
            lambda: self.host.recipes.get_draft(draft["draft_id"]).get("profile_id")
        )
        app = self._wait(lambda: (a := self.host.app) and a.profiles and a)
        [profile] = app.list_profiles()
        self.assertEqual(profile_id, profile["id"])
        self.assertEqual("generated", profile["origin"])
        # Recipes sharing weights differ in memory and context, reported per profile.
        draft = self.host.recipes.get_draft(draft["draft_id"])
        self.assertEqual(draft["model"]["weight_bytes"], profile["weights_bytes"])
        self.assertEqual(draft["settings"]["max_model_len"], profile["context_length"])
        self.assertEqual(0.85, profile["gpu_memory_utilization"])
        self.assertEqual(
            math.floor(0.85 * 128 * 1024) * 1024**2, profile["reserved_memory_bytes"]
        )
        self.assertEqual("Qwen/Qwen3-8B", profile["provenance"]["hf_repo"])

        operation = app.submit_load(
            {"profile_id": profile_id, "node_ids": ["spark-1a2b", "spark-3c4d"]},
            idempotency_key="load-flow",
        )
        finished = self._wait(
            lambda: (record := app.get_operation(operation["id"]))["state"] != "queued"
            and record["state"] != "running"
            and record
        )
        self.assertEqual("succeeded", finished["state"], finished)
        deployment = app.list_deployments()[0]
        self.assertEqual("ready", deployment["state"])
        self.assertEqual("qwen3-8b", deployment["alias"])

    def _prepared_recipe(self) -> tuple[str, str]:
        """Prepare a recipe; return its id and its profile as a reviewed one."""
        recipes = self.host.recipes
        draft_id = recipes.create_draft(QWEN_DRAFT)["draft_id"]
        recipes.submit_prepare(draft_id, idempotency_key=f"prepare-{draft_id}")
        profile_id = self._wait(lambda: recipes.get_draft(draft_id).get("profile_id"))
        self._wait(lambda: not recipes.live_operation_ids())
        path = self.paths.generated_profiles_dir / f"{profile_id}.json"
        document = json.loads(path.read_text())
        reviewed = document | {"profile_id": "reviewed", "origin": "reviewed"}
        return draft_id, json.dumps(reviewed)

    def _delete_recipe(self, draft_id: str, *, remove_artifacts: bool) -> set[str]:
        """Delete a recipe; return the outcomes for its weights and image."""
        operation = self.host.recipes.submit_delete(
            draft_id,
            {"remove_artifacts": remove_artifacts},
            idempotency_key=f"delete-{draft_id}",
        )
        self._wait(lambda: not self.host.recipes.live_operation_ids())
        record = self.host.journal.get_operation(operation.id)
        self.assertEqual(OperationState.SUCCEEDED, record.state, record)
        return {
            item["state"]
            for item in record.result["artifacts"]
            if item["kind"] != "cache-volume"
        }

    def _assert_removal_refused(self, draft_id: str, unreadable: str) -> None:
        with self.assertRaises(RecipeError) as refused:
            self._delete_recipe(draft_id, remove_artifacts=True)
        self.assertEqual("invalid_recipe", refused.exception.code)
        self.assertIn(unreadable, refused.exception.message)

    def test_weights_stay_while_a_new_reviewed_profile_is_half_saved(self) -> None:
        self.onboard(self.host.setup)
        draft_id, document = self._prepared_recipe()
        (self.paths.profiles_dir / "reviewed.json").write_text(document[:-1])
        self._assert_removal_refused(draft_id, "profiles/reviewed.json")

    def test_weights_stay_while_another_reviewed_profile_is_broken(self) -> None:
        self.onboard(self.host.setup)
        draft_id, document = self._prepared_recipe()
        (self.paths.profiles_dir / "reviewed.json").write_text(document)
        (self.paths.profiles_dir / "broken.json").write_text("{")
        self._assert_removal_refused(draft_id, "profiles/broken.json")

    def test_weights_stay_while_a_loaded_reviewed_profile_has_a_typo(self) -> None:
        self.onboard(self.host.setup)
        draft_id, document = self._prepared_recipe()
        reviewed = self.paths.profiles_dir / "reviewed.json"
        reviewed.write_text(document.replace("Qwen--Qwen3-8B", "Other--Model"))
        self.host.request_reload()
        self.assertIn("reviewed", self.host.app.profiles)
        reviewed.write_text(document[:-1])
        self._assert_removal_refused(draft_id, "profiles/reviewed.json")

    def test_weights_stay_for_a_new_reviewed_profile_without_a_reload(self) -> None:
        self.onboard(self.host.setup)
        draft_id, document = self._prepared_recipe()
        self._delete_recipe(draft_id, remove_artifacts=False)
        # This recipe has no generated profile, so its delete reloads nothing.
        draft_id = self.host.recipes.create_draft(QWEN_DRAFT)["draft_id"]
        (self.paths.profiles_dir / "reviewed.json").write_text(document)
        outcomes = self._delete_recipe(draft_id, remove_artifacts=True)
        self.assertEqual({"in-use"}, outcomes)

    def test_weights_stay_for_a_new_reviewed_profile_when_a_reload_waits(self) -> None:
        self.onboard(self.host.setup)
        draft_id, document = self._prepared_recipe()
        (self.paths.profiles_dir / "reviewed.json").write_text(document)
        with patch.object(self.host.app, "close_if_idle", return_value=False):
            outcomes = self._delete_recipe(draft_id, remove_artifacts=True)
            self.assertTrue(self.host.status()["reload_pending"])
        self.assertEqual({"in-use"}, outcomes)

    def test_weights_stay_for_a_loaded_profile_whose_file_is_gone(self) -> None:
        self.onboard(self.host.setup)
        draft_id, document = self._prepared_recipe()
        reviewed = self.paths.profiles_dir / "reviewed.json"
        reviewed.write_text(document)
        self.host.request_reload()
        app = self.host.app
        operation = app.submit_load(
            {"profile_id": "reviewed", "node_ids": QWEN_DRAFT["node_ids"]},
            idempotency_key="load-reviewed",
        )
        self._wait(lambda: not app.has_active_lifecycle_operation())
        self.assertEqual("succeeded", app.get_operation(operation["id"])["state"])
        reviewed.unlink()
        outcomes = self._delete_recipe(draft_id, remove_artifacts=True)
        self.assertEqual({"in-use"}, outcomes)

    def test_weights_stay_while_the_config_folder_is_missing(self) -> None:
        self.onboard(self.host.setup)
        draft_id, _document = self._prepared_recipe()
        self.paths.config_dir.rename(self.paths.config_dir.with_name("elsewhere"))
        self._assert_removal_refused(draft_id, "config/profiles")

    def test_a_retired_reviewed_profile_keeps_no_weights(self) -> None:
        self.onboard(self.host.setup)
        draft_id, document = self._prepared_recipe()
        reviewed = self.paths.profiles_dir / "reviewed.json"
        reviewed.write_text(document)
        self.host.request_reload()
        self.assertIn("reviewed", self.host.app.profiles)
        reviewed.unlink()
        outcomes = self._delete_recipe(draft_id, remove_artifacts=True)
        self.assertNotIn("in-use", outcomes)

    def test_a_delete_that_starts_during_a_shutdown_removes_nothing(self) -> None:
        self.onboard(self.host.setup)
        draft_id, _document = self._prepared_recipe()
        recipes, journal = self.host.recipes, self.host.journal
        claim_operation = journal.claim_operation

        def claim_then_shut_down(operation_id: str) -> tuple[OperationRecord, bool]:
            claimed = claim_operation(operation_id)
            self.host.close()
            return claimed

        # The host closes the journal last, seconds after it lost its nodes.
        with (
            patch.object(journal, "close"),
            patch.object(journal, "claim_operation", claim_then_shut_down),
        ):
            operation = recipes.submit_delete(draft_id, {}, idempotency_key="delete")
            self._wait(lambda: not recipes.live_operation_ids())
        journal.close()

        self.assertEqual(1, len(list(self.paths.generated_profiles_dir.iterdir())))
        self.host = self.start_host()
        record = self.host.journal.get_operation(operation.id)
        self.assertEqual("delete_interrupted", record.error_code)
        self.assertEqual("prepared", self.host.recipes.get_draft(draft_id)["status"])

    def test_invalid_nodes_file_is_reported_not_fatal(self) -> None:
        self.paths.nodes_file.write_text(
            json.dumps({"schema_version": 1, "nodes": [], "extra": 1})
        )
        self.host.request_reload()
        self.assertIsNone(self.host.app)
        self.assertIsNotNone(self.host.status()["config_error"])

    def test_shutdown_refuses_lifecycle_work_before_it_waits_for_threads(self) -> None:
        self.onboard(self.host.setup)
        app = self.host.app
        close_updates = self.host.updates.close

        def submit_then_close() -> None:
            with self.assertRaises(ApplicationError) as raised:
                app.submit_reconcile(idempotency_key="late")
            self.assertEqual("controller_shutting_down", raised.exception.code)
            close_updates()

        with patch.object(self.host.updates, "close", submit_then_close):
            self.host.close()

    def test_restart_hands_a_running_prepare_to_the_recipe_service(self) -> None:
        self.onboard(self.host.setup)
        draft = self.host.recipes.create_draft(QWEN_DRAFT)
        # A prepare that was downloading when the previous controller exited.
        journal = self.host.journal
        operation, _ = journal.create_or_get_operation(
            action=OperationAction.PREPARE,
            idempotency_key="prepare-before-restart",
            request={"kind": "prepare", "draft_id": draft["draft_id"]},
            node_ids=("spark-1a2b", "spark-3c4d"),
        )
        journal.claim_operation(operation.id)
        journal.advance(
            operation.id,
            phase=OperationPhase.PREPARING,
            code="prepare_started",
            message="Preparing.",
            details={"profile_id": "g-qwen3-8b-00aa11", "prepare_id": "00aa11bb22"},
        )
        store = self.host.recipes.store
        store.save(
            store.get(draft["draft_id"]).with_status(
                "preparing", last_operation_id=operation.id
            )
        )
        self.host.close()

        self.host = self.start_host()
        record = self._wait(
            lambda: (item := self.host.journal.get_operation(operation.id))
            and item.state.terminal
            and item
        )
        # Startup reconciliation left it alone; the recipe service probed the
        # (fresh, empty) fake nodes, found no unit, and failed it cleanly.
        codes = [event.code for event in self.host.journal.events(operation.id)]
        self.assertNotIn("operation_interrupted", codes)
        self.assertIn("prepare_reattached", codes)
        self.assertEqual("prepare_interrupted", record.error_code)
        self.assertEqual(
            "failed", self.host.recipes.get_draft(draft["draft_id"])["status"]
        )

    def test_a_file_repaired_after_the_start_settles_the_work_of_the_last_run(
        self,
    ) -> None:
        self.onboard(self.host.setup)
        nodes = self.paths.nodes_file.read_bytes()
        journal = self.host.journal
        running, queued = (
            journal.create_or_get_operation(
                action=OperationAction.LOAD,
                idempotency_key=key,
                request={"kind": "load"},
                node_ids=("spark-1a2b",),
            )[0]
            for key in ("running-before-restart", "queued-before-restart")
        )
        journal.claim_operation(running.id)
        self.host.close()
        self.paths.nodes_file.write_text("{")
        host = self.start_host()
        self.assertIsNone(host.app)

        self.paths.nodes_file.write_bytes(nodes)
        host.watchdog.tick()

        self.assertTrue(host.status()["configured"])
        states = [
            host.journal.get_operation(operation.id).state.value
            for operation in (running, queued)
        ]
        self.assertEqual(["needs-attention", "cancelled"], states)
        self.assertTrue(host.app.lifecycle_idle())


if __name__ == "__main__":
    unittest.main()
