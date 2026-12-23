# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""HTTP contract for setup mode, onboarding, catalog, and recipe routes."""

from __future__ import annotations

import http.client
import json
import re
import shutil
import tempfile
import threading
import unittest
from concurrent.futures import Future, ThreadPoolExecutor, wait
from pathlib import Path
from unittest.mock import patch

from catalog_fakes import QWEN_LINK, fixture_catalog
from harness import wait_until
from test_setup_and_host import (
    FAKE_HOSTS,
    KEY_ID,
    QWEN_DRAFT,
    SAVE_FAKE_HOSTS,
    SetupFlowMixin,
    fake_keys,
    temporary_paths,
)

from controller.app import ControllerApplication
from controller.host import ServiceHost
from controller.server import create_server

# JSON can escape a lone surrogate, which UTF-8 cannot encode.
HALF_AN_EMOJI = "Qwen \ud83d"


@patch("controller.discovery.sshkeys.find_key_candidates", fake_keys)
class ServiceRouteTests(SetupFlowMixin, unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.paths = temporary_paths(directory.name)
        self.start_service()

    def start_service(self) -> None:
        self.host = ServiceHost(
            paths=self.paths,
            mode="fake",
            catalog=fixture_catalog(),
            recipe_poll_interval_seconds=0,
        )
        self.addCleanup(self.host.close)
        server = create_server(port=0)
        server.host = self.host
        self.port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

    def request(
        self, method: str, path: str, body: dict | None = None
    ) -> tuple[int, dict]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        key = re.sub(r"[^A-Za-z0-9._:-]", "-", f"test-{method}-{path}")
        headers = {"Idempotency-Key": key}
        payload = None
        if body is not None:
            payload = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        connection.request(method, path, body=payload, headers=headers)
        response = connection.getresponse()
        data = json.loads(response.read() or b"{}")
        connection.close()
        return response.status, data

    def test_unconfigured_controller_reports_setup_required(self) -> None:
        status, health = self.request("GET", "/api/health")
        self.assertEqual((200, True), (status, health["setup_required"]))
        status, bootstrap = self.request("GET", "/api/v1/bootstrap")
        self.assertEqual(200, status)
        self.assertTrue(bootstrap["setup"]["setup_required"])
        status, error = self.request("GET", "/api/v1/nodes")
        self.assertEqual((409, "setup_required"), (status, error["error"]["code"]))
        with patch("controller.discovery.setup.getpass.getuser", return_value="ops"):
            status, overview = self.request("GET", "/api/v1/setup")
        self.assertEqual((200, "ops"), (status, overview["default_ssh_user"]))

    def test_onboarding_over_http_configures_the_controller(self) -> None:
        for host in FAKE_HOSTS:
            status, keys = self.request(
                "POST", "/api/v1/setup/host-keys", {"host": host, "port": 22}
            )
            self.assertEqual(200, status)
            self.assertEqual(
                ["absent"], [key["user_known_hosts"] for key in keys["keys"]]
            )
            fingerprints = [key["fingerprint_sha256"] for key in keys["keys"]]
            status, _ = self.request(
                "POST",
                "/api/v1/setup/host-keys/trust",
                {"host": host, "port": 22, "fingerprints": fingerprints},
            )
            self.assertEqual(200, status)
            status, identity = self.request(
                "POST",
                "/api/v1/setup/identify",
                {"host": host, "port": 22, "user": "spark", "key_id": KEY_ID},
            )
            self.assertTrue(identity["identity"]["is_dgx_spark"])
            self.assertEqual("runtime", identity["identity"]["gpu_container_support"])
        status, saved = self.request("POST", "/api/v1/setup/nodes", SAVE_FAKE_HOSTS)
        self.assertEqual(200, status, saved)
        status, nodes = self.request("GET", "/api/v1/nodes")
        self.assertEqual((200, 2), (status, len(nodes["items"])))

    def test_requests_during_a_reload_wait_for_the_new_application(self) -> None:
        self.onboard(self.host.setup)
        nodes = sorted(self.host.current_nodes())
        answers: list[Future] = []
        health: list[dict] = []

        def build_under_requests(**arguments) -> ControllerApplication:
            # Without an answer in time, the launcher takes the service for dead.
            answer = clients.submit(self.request, "GET", "/api/health")
            if wait([answer], timeout=2).done:
                health.append(answer.result()[1])
            for route in (
                ("GET", "/api/v1/nodes"),
                ("GET", "/api/v1/operations"),
                ("POST", "/api/v1/reconcile"),
            ):
                answers.append(clients.submit(self.request, *route))
            answers.append(clients.submit(self.host.current_nodes))
            # Ends early only if every request is answered in mid-reload.
            wait(answers, timeout=0.5)
            return ControllerApplication(**arguments)

        with (
            ThreadPoolExecutor() as clients,
            patch("controller.host.ControllerApplication", build_under_requests),
        ):
            self.host.request_reload()
            listed, operations, reconcile, recipe_nodes = (
                answer.result(timeout=5) for answer in answers
            )
        self.assertTrue(health, "/api/health did not answer during the reload")
        self.assertFalse(health[0]["setup_required"])
        self.assertEqual(200, listed[0], listed)
        self.assertEqual(nodes, sorted(node["id"] for node in listed[1]["items"]))
        self.assertEqual(200, operations[0], operations)
        self.assertEqual(202, reconcile[0], reconcile)
        self.assertEqual(nodes, sorted(recipe_nodes))

    def test_a_change_during_a_late_first_load_is_refused(self) -> None:
        self.onboard(self.host.setup)
        self.request("POST", "/api/v1/reconcile")  # So there is work to settle.
        nodes = self.paths.nodes_file.read_bytes()
        self.paths.nodes_file.write_text("{")
        self.host.close()
        self.start_service()
        self.paths.nodes_file.write_bytes(nodes)
        changes: list[tuple[int, dict]] = []
        health: list[bool] = []

        def contact_nodes_under_a_change(**arguments) -> ControllerApplication:
            route = ("POST", "/api/v1/nodes/spark-1a2b/refresh")
            answer = clients.submit(self.request, *route)
            if wait([answer], timeout=2).done:
                changes.append(answer.result())
                health.append(self.request("GET", "/api/health")[1]["loading"])
            return ControllerApplication(**arguments)

        with (
            ThreadPoolExecutor() as clients,
            patch(
                "controller.host.ControllerApplication", contact_nodes_under_a_change
            ),
        ):
            status, listed = self.request("GET", "/api/v1/nodes")
        self.assertEqual((200, 2), (status, len(listed["items"])))
        self.assertTrue(changes, "the change waited for the nodes")
        [(status, body)] = changes
        self.assertEqual((503, "controller_loading"), (status, body["error"]["code"]))
        self.assertEqual([True], health)
        self.assertFalse(self.request("GET", "/api/health")[1]["loading"])
        status, _ = self.request("POST", "/api/v1/nodes/spark-1a2b/refresh")
        self.assertEqual(200, status)

    def test_requests_name_the_reason_of_a_failed_reload_until_it_recovers(
        self,
    ) -> None:
        draft_id, _operation = self.prepared_recipe()
        blocked = (
            ("GET", "/api/v1/nodes"),
            ("POST", f"/api/v1/recipes/{draft_id}/delete"),
        )
        with (
            self.assertLogs("controller.host", "ERROR") as logs,
            patch(
                "controller.host.load_profiles",
                side_effect=OSError(24, "Too many open files"),
            ),
        ):
            self.host.request_reload()
            for route in blocked:
                with self.subTest(route):
                    status, body = self.request(*route)
                    error = body["error"]
                    self.assertEqual((409, "setup_required"), (status, error["code"]))
                    self.assertIn("Too many open files", error["message"])
        # Every request tries again; one unchanged reason is logged once.
        self.assertEqual(1, len(logs.records))
        status, nodes = self.request("GET", "/api/v1/nodes")
        self.assertEqual((200, 2), (status, len(nodes["items"])))
        self.assertIsNone(self.host.status()["config_error"])

    def test_a_reload_whose_refresh_cannot_start_is_tried_again(self) -> None:
        self.onboard(self.host.setup)
        with (
            self.assertLogs("controller.host", "ERROR"),
            patch(
                "controller.host.threading.Thread",
                side_effect=RuntimeError("can't start new thread"),
            ),
        ):
            self.host.request_reload()
        self.assertTrue(self.host.status()["reload_pending"])
        self.assertIsNotNone(self.host.app)
        status = self.host.status()
        self.assertEqual(
            (False, None), (status["reload_pending"], status["config_error"])
        )

    def test_requests_name_the_invalid_configuration_file_until_its_repair(
        self,
    ) -> None:
        self.onboard(self.host.setup)
        nodes = self.host.nodes_path.read_bytes()
        self.host.nodes_path.write_text("{")
        with self.assertLogs("controller.host", "WARNING") as logs:
            self.host.request_reload()
            for _ in range(2):
                status, body = self.request("GET", "/api/v1/nodes")
        error = body["error"]
        self.assertEqual((409, "setup_required"), (status, error["code"]))
        self.assertTrue(error["retryable"])
        self.assertIn("invalid JSON at line 1", error["message"])
        self.assertIn("tries again", error["remediation"])
        self.assertNotIn("redacted", error["remediation"])
        self.assertTrue(self.host.status()["reload_pending"])
        self.assertEqual(1, len(logs.records))

        # An editor may remove the file for a moment while it saves.
        self.host.nodes_path.unlink()
        status, body = self.request("GET", "/api/v1/nodes")
        self.assertIn("No nodes are configured", body["error"]["message"])

        self.host.nodes_path.write_bytes(nodes)
        status, listed = self.request("GET", "/api/v1/nodes")
        self.assertEqual((200, 2), (status, len(listed["items"])))
        self.assertFalse(self.host.status()["reload_pending"])

    def test_a_refused_cancel_request_cancels_nothing(self) -> None:
        path = "/api/v1/operations/some-operation/cancel"
        with patch.object(self.host.recipes, "cancel_operation") as cancel:
            status, body = self.request("POST", path, {"now": True})
            self.assertEqual((400, "invalid_request"), (status, body["error"]["code"]))
            cancel.assert_not_called()
            status, body = self.request("POST", path, {})
            self.assertEqual(
                (202, True), (status, body["operation"]["cancel_requested"])
            )

    def test_service_errors_map_to_a_status_and_the_stable_envelope(self) -> None:
        for method, path, body, expected in (
            (
                "POST",
                "/api/v1/setup/scans",
                {"targets": ["8.8.8.0/24"]},
                (400, "scan_target_not_private"),
            ),
            (
                "POST",
                "/api/v1/setup/identify",
                {"host": "-oProxyCommand=x", "user": "a", "key_id": "x"},
                (400, "invalid_host"),
            ),
            ("GET", "/api/v1/recipes/r-000000000000", None, (404, "recipe_not_found")),
            (
                "POST",
                "/api/v1/catalog/models/inspect",
                {"link": "https://example.com/x/y"},
                (400, "invalid_model_link"),
            ),
        ):
            with self.subTest(path=path):
                status, error = self.request(method, path, body)
                self.assertEqual(expected, (status, error["error"]["code"]))

    def test_catalog_routes_return_pinned_metadata(self) -> None:
        status, inspected = self.request(
            "POST", "/api/v1/catalog/models/inspect", {"link": QWEN_LINK}
        )
        self.assertEqual(200, status)
        self.assertRegex(inspected["model"]["revision"], r"^[0-9a-f]{40}$")
        status, releases = self.request("GET", "/api/v1/catalog/vllm-releases")
        self.assertEqual(200, status)
        self.assertIn("v0.31.0", [release["tag"] for release in releases["items"]])
        status, local = self.request("GET", "/api/v1/catalog/local-images")
        self.assertEqual((200, []), (status, local["items"]))
        example = (
            Path(__file__).parents[2] / "config/examples/local-images.example.json"
        )
        shutil.copy(example, self.host.paths.local_images_file)
        status, local = self.request("GET", "/api/v1/catalog/local-images")
        self.assertEqual(200, status)
        # Ids and release facts only: no context paths or file hashes.
        self.assertEqual(
            {"id", "display_name", "release_tag", "base_image", "features"},
            set(local["items"][0]),
        )

    def wait_operation(self, operation_id: str) -> dict:
        def finished() -> dict | None:
            status, body = self.request("GET", f"/api/v1/operations/{operation_id}")
            if status == 200 and body["state"] not in {"queued", "running"}:
                return body
            return None

        return wait_until(self, finished, message="operation did not finish")

    def prepared_recipe(self) -> tuple[str, dict]:
        self.onboard(self.host.setup)
        status, created = self.request("POST", "/api/v1/recipes", QWEN_DRAFT)
        self.assertEqual(201, status, created)
        draft_id = created["recipe"]["draft_id"]
        status, accepted = self.request(
            "POST", f"/api/v1/recipes/{draft_id}/prepare", {}
        )
        self.assertEqual(202, status, accepted)
        return draft_id, self.wait_operation(accepted["operation"]["id"])

    def test_prepare_reports_bounded_per_node_progress(self) -> None:
        _draft_id, operation = self.prepared_recipe()
        self.assertEqual("succeeded", operation["state"], operation)
        progress = operation["progress_by_node"]
        self.assertEqual(["spark-1a2b", "spark-3c4d"], list(progress))
        self.assertEqual(
            {"state", "step", "downloaded_bytes", "total_bytes"},
            set(progress["spark-1a2b"]),
        )
        self.assertNotIn("/", json.dumps(progress))

    def test_prepared_recipe_is_deleted_by_a_journaled_operation(self) -> None:
        draft_id, prepared = self.prepared_recipe()
        profile_id = prepared["result"]["profile_id"]
        status, error = self.request("DELETE", f"/api/v1/recipes/{draft_id}")
        self.assertEqual((409, "recipe_prepared"), (status, error["error"]["code"]))
        status, error = self.request(
            "POST", f"/api/v1/recipes/{draft_id}/delete", {"remove_artifacts": "yes"}
        )
        self.assertEqual((400, "invalid_request"), (status, error["error"]["code"]))
        status, accepted = self.request(
            "POST", f"/api/v1/recipes/{draft_id}/delete", {"remove_artifacts": True}
        )
        self.assertEqual(202, status, accepted)
        self.assertEqual("delete-recipe", accepted["operation"]["action"])
        finished = self.wait_operation(accepted["operation"]["id"])
        self.assertEqual("succeeded", finished["state"], finished)
        self.assertEqual([profile_id], finished["result"]["deleted_profiles"])
        # Fake mode rebuilds its fake nodes on reload, so artifacts may be absent.
        artifacts = finished["result"]["artifacts"]
        self.assertEqual(
            {"weights", "image", "cache-volume"}, {item["kind"] for item in artifacts}
        )
        self.assertLessEqual(
            {item["state"] for item in artifacts}, {"removed", "absent"}
        )
        status, error = self.request("GET", f"/api/v1/recipes/{draft_id}")
        self.assertEqual((404, "recipe_not_found"), (status, error["error"]["code"]))
        status, profiles = self.request("GET", "/api/v1/profiles")
        self.assertEqual((200, []), (status, profiles["items"]))

    def test_text_that_utf8_cannot_encode_is_refused_and_not_saved(self) -> None:
        self.onboard(self.host.setup)
        for route in ("recipes", "deployments", "setup/nodes"):
            with self.subTest(route):
                status, body = self.request(
                    "POST",
                    f"/api/v1/{route}",
                    {**QWEN_DRAFT, "display_name": HALF_AN_EMOJI},
                )
                self.assertEqual((400, "invalid_json"), (status, body["error"]["code"]))
        self.assertEqual((200, {"items": []}), self.request("GET", "/api/v1/recipes"))

    def test_a_recipe_saved_with_half_an_emoji_can_be_listed_and_deleted(self) -> None:
        draft_id, prepared = self.prepared_recipe()
        paths = self.host.paths
        profile_id = prepared["result"]["profile_id"]
        for path in (
            paths.recipe_drafts_dir / f"{draft_id}.json",
            paths.generated_profiles_dir / f"{profile_id}.json",
        ):
            document = json.loads(path.read_text())
            path.write_text(json.dumps({**document, "display_name": HALF_AN_EMOJI}))
        self.host.request_reload()
        for route in ("bootstrap", "profiles", "recipes"):
            with self.subTest(route):
                status, body = self.request("GET", f"/api/v1/{route}")
                self.assertEqual(200, status, body)
        self.assertEqual(["Qwen ?"], [item["display_name"] for item in body["items"]])

        status, accepted = self.request("POST", f"/api/v1/recipes/{draft_id}/delete")
        self.assertEqual(202, status, accepted)
        deleted = self.wait_operation(accepted["operation"]["id"])
        self.assertEqual("succeeded", deleted["state"], deleted)

    def test_delete_is_refused_while_the_profile_is_loaded(self) -> None:
        draft_id, prepared = self.prepared_recipe()
        status, accepted = self.request(
            "POST",
            "/api/v1/deployments",
            {
                "profile_id": prepared["result"]["profile_id"],
                "node_ids": ["spark-1a2b", "spark-3c4d"],
            },
        )
        self.assertEqual(202, status, accepted)
        loaded = self.wait_operation(accepted["operation"]["id"])
        self.assertEqual("succeeded", loaded["state"], loaded)
        status, error = self.request("POST", f"/api/v1/recipes/{draft_id}/delete")
        self.assertEqual((409, "profile_in_use"), (status, error["error"]["code"]))
        self.assertTrue(error["error"]["retryable"])


if __name__ == "__main__":
    unittest.main()
