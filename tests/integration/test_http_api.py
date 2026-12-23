# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""End-to-end HTTP contract tests against the deterministic fake controller."""

from __future__ import annotations

import http.client
import json
import re
import socket
import tempfile
import threading
import time
import unittest
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, suppress
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from controller.app import ApplicationError
from controller.config import load_nodes, load_profiles
from controller.host import ServiceHost
from controller.operations import OperationAction
from controller.paths import AppPaths
from controller.server import create_server
from controller.updates.service import UpdateService, _update_operation_ids
from controller.updates.settings import (
    SettingsStore,
    UpdateSettings,
    slot_key,
)

ROOT = Path(__file__).resolve().parents[2]
API_DOCS = ROOT / "docs" / "API.md"
EXAMPLES = ROOT / "config" / "examples"
NODE_IDS = [
    node.node_id for node in load_nodes(EXAMPLES / "nodes.cluster.example.json")
]
PROFILE_ID = load_profiles(EXAMPLES / "profiles")[0].profile_id
LOAD = {"profile_id": PROFILE_ID, "node_ids": NODE_IDS}
SLOT = datetime(2026, 11, 1, 3, 0).astimezone()


class ObservedLock:
    """A lock that tells when a caller has to wait for it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.contended = threading.Event()

    def __enter__(self) -> None:
        if not self._lock.acquire(blocking=False):
            self.contended.set()
            self._lock.acquire()

    def __exit__(self, *_error: object) -> None:
        self._lock.release()


class HTTPTestCase(unittest.TestCase):
    """A fake-mode host with the example configuration behind a real server."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        home = Path(directory.name)
        self.paths = AppPaths(home / "config", home / "data", home / "logs").ensure()
        self.host = ServiceHost(
            paths=self.paths,
            mode="fake",
            nodes_path=EXAMPLES / "nodes.cluster.example.json",
            profile_dirs=(EXAMPLES / "profiles",),
        )
        self.addCleanup(self.host.close)
        self.journal = self.host.journal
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
        self,
        method: str,
        path: str,
        body: dict | None = None,
        *,
        key: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict]:
        """Send ``body`` as JSON; ``key`` is the idempotency key."""
        headers = dict(headers or {})
        if key is not None:
            headers["Idempotency-Key"] = key
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        status, _headers, raw = self.raw_request(method, path, data, headers)
        return status, json.loads(raw)

    def raw_request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        with closing(connection):
            connection.request(method, path, body=body, headers=headers or {})
            response = connection.getresponse()
            names = {name.lower(): value for name, value in response.getheaders()}
            return response.status, names, response.read()

    def assert_refused(
        self, expected: tuple[int, str], response: tuple[int, dict]
    ) -> None:
        status, body = response
        self.assertEqual(expected, (status, body["error"]["code"]))

    def wait_terminal(self, accepted: tuple[int, dict]) -> dict:
        """Poll the operation of a ``202`` answer until it has ended."""
        status, body = accepted
        self.assertEqual(202, status, body)
        path = f"/api/v1/operations/{body['operation']['id']}"
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            status, operation = self.request("GET", path)
            self.assertEqual(200, status, operation)
            if operation["state"] not in {"queued", "running"}:
                return operation
            time.sleep(0.01)
        self.fail(f"{path} did not reach a terminal state")


class HTTPAPITests(HTTPTestCase):
    def test_health_and_bootstrap_are_uncached_json(self) -> None:
        status, headers, health = self.raw_request("GET", "/api/health")
        self.assertEqual((200, "no-store"), (status, headers["cache-control"]))
        self.assertEqual("ok", json.loads(health)["status"])

        status, bootstrap = self.request("GET", "/api/v1/bootstrap")
        self.assertEqual(200, status)
        self.assertEqual(NODE_IDS, [node["id"] for node in bootstrap["nodes"]])

    def test_static_index_carries_a_content_security_policy(self) -> None:
        status, headers, body = self.raw_request("GET", "/")
        self.assertEqual(200, status)
        self.assertIn("content-security-policy", headers)
        self.assertIn(b"DGX Spark", body)

    def test_server_refuses_a_non_loopback_bind(self) -> None:
        with self.assertRaises(ValueError):
            create_server(host="0.0.0.0", port=8765)

    def test_malformed_requests_are_refused_with_a_stable_code(self) -> None:
        json_type = {"Content-Type": "application/json"}
        for method, path, body, headers, expected in (
            ("GET", "nope", None, {}, (404, "route_not_found")),
            ("OPTIONS", "nodes", None, {}, (405, "method_not_allowed")),
            ("GET", "operations?limit=101", None, {}, (400, "invalid_limit")),
            ("GET", "operations?limit=1&limit=2", None, {}, (400, "invalid_query")),
            # More digits than Python converts, here and in a body.
            ("GET", f"operations?limit={'9' * 5000}", None, {}, (400, "invalid_limit")),
            ("POST", "recover", b"{}", {}, (415, "invalid_content_type")),
            ("POST", "recover", b"{", json_type, (400, "invalid_json")),
            ("POST", "recover", b"[]", json_type, (400, "invalid_json")),
            ("POST", "recover", b"9" * 5000, json_type, (400, "invalid_json")),
            # Deeper than Python 3.12 and 3.13 parse, and 3.14 on a small stack.
            ("POST", "recover", b"[" * 50_000, json_type, (400, "invalid_json")),
            ("POST", "reconcile", b'{"a":1}', json_type, (400, "invalid_request")),
            (
                "POST",
                "recover",
                b"",
                {**json_type, "Content-Length": str(64 * 1024 + 1)},
                (413, "request_too_large"),
            ),
        ):
            with self.subTest(expected=expected, path=path, body=body):
                status, _headers, raw = self.raw_request(
                    method, f"/api/v1/{path}", body, headers
                )
                self.assert_refused(expected, (status, json.loads(raw)))
        self.assertEqual([], self.journal.list_operations())

    def test_a_request_body_is_never_taken_for_the_next_request(self) -> None:
        text, chunked = "Content-Type: text/plain", "Transfer-Encoding: chunked"
        json_type, length = "Content-Type: application/json", "Content-Length: {}"
        for start, *headers in (
            ("POST /api/v1/deployments", text, length),
            ("POST /api/v1/deployments", text, length, "Expect: 100-continue"),
            ("POST /api/v1/deployments", text, chunked),
            ("POST /api/v1/deployments", json_type, chunked, length),
            ("POST /api/v1/deployments", json_type, "Content-Length: 65537"),
            ("POST /api/v1/deployments", json_type, "Content-Length: 1"),
            ("POST /api/v1/deployments", json_type, "Content-Length: 0", length),
            ("POST /api/v1/deployments", json_type, "Content-Length: -5"),
            ("POST /api/v1/deployments", json_type, "Content-Length: many"),
            ("POST /api/v1/deployments", json_type, f"Content-Length: {'9' * 5000}"),
            ("POST /api/v1/deployments", json_type),
            ("POST /api/v1/reconcile", "Content-Length: 0"),
            ("POST /api/v1/reconcile", "Host: example.org", length),
            ("POST /api/v1/nope", json_type, length),
            ("POST /", json_type, length),
            ("OPTIONS /api/v1/nodes", length),
            ("PUT /api/v1/nodes", length),
            ("GET /", length),
            ("GET /", chunked),
            ("GET / two", length),
            ("GET /api/health", length),
            ("GET /api/v1/nodes", length),
            ("HEAD /api/v1/nodes", length),
        ):
            with self.subTest(start=start, headers=headers):
                self.assert_answers_once(start, headers)

    def test_an_error_does_not_leave_a_body_for_the_next_request(self) -> None:
        handler = "controller.server.ControllerRequestHandler._api"
        headers = ["Content-Length: {}"]
        with patch(handler, side_effect=RuntimeError):
            self.assert_answers_once("POST /api/v1/reconcile", headers)
        # A lost connection gets no answer.
        with patch(handler, side_effect=ConnectionResetError):
            self.assert_answers_once("POST /api/v1/reconcile", headers, answers=0)

    def assert_answers_once(
        self, start: str, headers: list[str], *, answers: int = 1
    ) -> None:
        """Send a body that looks like a request; only the first one may count."""
        host = f"Host: 127.0.0.1:{self.port}"
        body = "\r\n".join(
            ("POST /api/v1/reconcile HTTP/1.1", host, "Idempotency-Key: in-a-body")
        )
        body += "\r\n\r\n"
        lines = [f"{start} HTTP/1.1", *headers]
        if not any(line.startswith("Host:") for line in headers):
            lines.append(host)
        head = "\r\n".join(line.replace("{}", str(len(body))) for line in lines)
        received = b""
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as client:
            client.sendall(f"{head}\r\n\r\n{body}".encode())
            # Ends when the server closes the connection.
            with suppress(ConnectionResetError):
                while chunk := client.recv(65536):
                    received += chunk
        received = received.replace(b"HTTP/1.1 100 Continue\r\n\r\n", b"")
        self.assertEqual(answers, received.count(b"HTTP/1.1 "), received)
        self.assertEqual(answers, received.count(b"\r\nConnection: close\r\n"))
        keys = [record.idempotency_key for record in self.journal.list_operations()]
        self.assertNotIn("in-a-body", keys)

    def test_a_body_that_is_too_short_is_refused(self) -> None:
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as client:
            client.sendall(
                b"POST /api/v1/recover HTTP/1.1\r\nHost: localhost\r\n"
                b"Content-Type: application/json\r\nContent-Length: 9\r\n\r\n{}"
            )
            client.shutdown(socket.SHUT_WR)
            with client.makefile("rb") as answer:
                received = answer.read()
        self.assertIn(b" 400 ", received.splitlines()[0])
        self.assertIn(b"\r\nConnection: close\r\n", received)

    def test_requests_without_a_body_share_a_connection(self) -> None:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        with closing(connection):
            connection.connect()
            used = connection.sock
            for path in ("/", "/api/health", "/api/v1/nodes", "/api/v1/nope", "/"):
                connection.request("GET", path)
                connection.getresponse().read()
                self.assertIs(used, connection.sock, path)

    def test_telemetry_is_cached_read_only_and_marks_simulated_values(self) -> None:
        transport = self.host.app.transport
        transport.seed_deployment(
            NODE_IDS[0],
            deployment_id="dep-test",
            alias="test",
            memory_bytes=32 * 1024**3,
        )
        transport.calls.clear()
        status, body = self.request("GET", "/api/v1/telemetry")
        self.assertEqual(200, status)
        self.assertEqual(10, body["interval_seconds"])
        sample = body["items"][0]
        self.assertTrue(sample["simulated"])
        self.assertEqual(25, sample["memory"]["used_percent"])
        self.assertEqual("ok", sample["status"])
        self.assertEqual((200, body), self.request("GET", "/api/v1/telemetry"))
        self.assertEqual(
            [("telemetry", node_id, "") for node_id in NODE_IDS], transport.calls
        )
        self.assertEqual([], self.journal.list_operations())
        self.assertEqual([], self.journal.list_deployments())

    def test_mutation_rejects_missing_idempotency_and_raw_runtime_fields(self) -> None:
        self.assert_refused(
            (400, "invalid_idempotency_key"),
            self.request("POST", "/api/v1/deployments", LOAD),
        )
        self.assert_refused(
            (400, "invalid_request"),
            self.request(
                "POST",
                "/api/v1/deployments",
                {**LOAD, "script_path": "/unsafe.sh"},
                key="path-injection",
            ),
        )
        self.assertEqual([], self.journal.list_operations())

    def test_async_load_replay_logs_refresh_and_unload(self) -> None:
        accepted = self.request("POST", "/api/v1/deployments", LOAD, key="http-load")
        status, replay = self.request(
            "POST", "/api/v1/deployments", LOAD, key="http-load"
        )
        self.assertEqual(202, status)
        loaded = self.wait_terminal(accepted)
        self.assertEqual("succeeded", loaded["state"])
        self.assertEqual(loaded["id"], replay["operation"]["id"])
        self.assert_refused(
            (409, "idempotency_conflict"),
            self.request("POST", "/api/v1/reconcile", key="http-load"),
        )

        status, deployments = self.request("GET", "/api/v1/deployments")
        self.assertEqual(200, status)
        deployment_id = deployments["items"][0]["id"]

        status, logs = self.request(
            "GET", f"/api/v1/operations/{loaded['id']}/logs?node={NODE_IDS[0]}"
        )
        self.assertEqual(200, status)
        self.assertTrue(logs["logs"])

        status, node = self.request("POST", f"/api/v1/nodes/{NODE_IDS[0]}/refresh", {})
        self.assertEqual((200, "ready"), (status, node["state"]))

        unloaded = self.wait_terminal(
            self.request(
                "DELETE", f"/api/v1/deployments/{deployment_id}", key="http-unload"
            )
        )
        self.assertEqual("succeeded", unloaded["state"])

    def test_reconcile_and_safe_not_found_envelope(self) -> None:
        reconciled = self.wait_terminal(
            self.request("POST", "/api/v1/reconcile", {}, key="http-reconcile")
        )
        self.assertEqual("succeeded", reconciled["state"])

        missing = self.request("GET", "/api/v1/operations/not-a-real-operation")
        self.assert_refused((404, "operation_not_found"), missing)
        self.assertNotIn("traceback", json.dumps(missing).lower())
        self.assert_refused(
            (404, "profile_not_found"),
            self.request(
                "POST",
                "/api/v1/recover",
                {"profile_id": "missing-profile"},
                key="http-recover-unsupported",
            ),
        )

    def test_watchdog_pause_switch_is_validated_and_persisted(self) -> None:
        self.assert_refused(
            (400, "invalid_request"),
            self.request("POST", "/api/v1/watchdog", {"paused": "yes"}),
        )
        status, paused = self.request("POST", "/api/v1/watchdog", {"paused": True})
        self.assertEqual((200, True), (status, paused["paused"]))
        self.assertEqual(
            {"schema_version": 1, "paused": True},
            json.loads((self.paths.data_dir / "watchdog.json").read_text()),
        )
        _status, bootstrap = self.request("GET", "/api/v1/bootstrap")
        self.assertEqual(paused, bootstrap["watchdog"])

    def test_api_refuses_a_rebound_host_name(self) -> None:
        self.assert_refused(
            (403, "invalid_host_header"),
            self.request(
                "GET", "/api/v1/nodes", headers={"Host": f"evil.example:{self.port}"}
            ),
        )
        # An SSH tunnel to another local port keeps a loopback name.
        status, _body = self.request(
            "GET", "/api/v1/nodes", headers={"Host": "localhost:9000"}
        )
        self.assertEqual(200, status)

    def test_only_the_own_page_may_send_changes(self) -> None:
        own = f"http://127.0.0.1:{self.port}"
        foreign = (
            {"Origin": "https://example.org"},
            {"Origin": "null"},
            {"Origin": ""},
            {"Origin": f"http://127.0.0.1:{self.port + 1}"},
            {"Origin": f"http://localhost:{self.port}"},
            {"Origin": own.replace("http:", "https:")},
            {"Sec-Fetch-Site": "cross-site"},
            {"Sec-Fetch-Site": "same-site"},
            {"Origin": own, "Sec-Fetch-Site": "cross-site"},
        )
        accepted = (
            {},
            {"Origin": own},
            {"Origin": own, "Sec-Fetch-Site": "same-origin"},
            {"Sec-Fetch-Site": "none"},
            # An SSH tunnel to another local port.
            {"Origin": "http://localhost:9000", "Host": "localhost:9000"},
        )
        routes = re.findall(
            r"^\| (POST|DELETE) \| `(/api/v1/[^`]+)`", API_DOCS.read_text(), re.M
        )
        self.assertIn(("POST", "/api/v1/setup/ssh-keys"), routes)
        for method, template in routes:
            path = re.sub(r"\{[^}]+\}", "unknown", template)
            for headers in foreign:
                with self.subTest(route=(method, path), headers=headers):
                    self.assert_refused(
                        (403, "cross_origin_request"),
                        self.request(method, path, headers=headers),
                    )
        self.assertFalse(self.paths.ssh_dir.exists())
        for method, template in routes:
            path = re.sub(r"\{[^}]+\}", "unknown", template)
            for headers in accepted:
                with self.subTest(route=(method, path), headers=headers):
                    status, _body = self.request(method, path, headers=headers)
                    self.assertNotEqual(403, status)
        self.assertTrue(self.paths.ssh_dir.exists())
        status, _body = self.request("GET", "/api/v1/nodes", headers=foreign[0])
        self.assertEqual(200, status)

    def test_api_refuses_an_unparsable_host_or_target(self) -> None:
        for host in ("[", "[::1", "evil.example]"):
            with self.subTest(host=host):
                self.assert_refused(
                    (403, "invalid_host_header"),
                    self.request("GET", "/api/v1/nodes", headers={"Host": host}),
                )
        self.assert_refused(
            (404, "route_not_found"),
            self.request("GET", "http://[/api/v1/nodes", headers={"Host": "localhost"}),
        )


class UpdateRoutesTests(HTTPTestCase):
    def test_settings_are_validated_and_saved_privately(self) -> None:
        self.assert_refused(
            (400, "invalid_schedule"),
            self.request("POST", "/api/v1/updates/settings", {"time": "25:00"}),
        )
        status, updates = self.request(
            "POST",
            "/api/v1/updates/settings",
            {"enabled": True, "weekdays": ["sun", "wed"], "time": "03:30"},
        )
        self.assertEqual(200, status)
        self.assertEqual(["wed", "sun"], updates["settings"]["weekdays"])
        self.assertIsNotNone(updates["next_run_at"])
        settings = self.paths.data_dir / "update-settings.json"
        self.assertEqual(0o600, settings.stat().st_mode & 0o777)

    def test_a_check_finishes_while_the_host_rebuilds_its_application(self) -> None:
        # The host has no application from the check's start on.
        apps = iter([self.host.app])
        service = UpdateService(
            store=SettingsStore(self.paths.data_dir / "check-test.json"),
            relay=self.host.update_relay,
            app=lambda: next(apps, None),
            node_ops=self.host.current_update_ops,
        )

        service.start_check()
        deadline = time.monotonic() + 5
        while (updates := service.overview())["checking"]:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)

        self.assertIsNone(updates["check_error"])

    def test_helper_install_then_update_now_runs_to_success(self) -> None:
        status, installed = self.request(
            "POST", "/api/v1/updates/helper", {"password": "correct-horse-7"}
        )
        self.assertEqual(200, status)
        self.assertEqual(
            {"installed"}, {result["state"] for result in installed["results"]}
        )
        self.assertEqual(
            {"ready"}, {node["helper"] for node in installed["updates"]["nodes"]}
        )
        self.assertNotIn("correct-horse-7", json.dumps(installed))

        self.assert_refused(
            (400, "invalid_idempotency_key"),
            self.request("POST", "/api/v1/updates/run", {}),
        )
        operation = self.wait_terminal(
            self.request(
                "POST",
                "/api/v1/updates/run",
                {"confirmation": True},
                key="update-now-1",
            )
        )
        self.assertEqual("update", operation["action"])
        self.assertEqual("succeeded", operation["state"], operation.get("error"))
        self.assertTrue(all(node["rebooted"] for node in operation["result"]["nodes"]))
        _status, updates = self.request("GET", "/api/v1/updates")
        self.assertEqual(operation["id"], updates["last_operation"]["id"])

    def test_second_update_is_refused_while_one_is_queued(self) -> None:
        queued, _created = self.journal.create_or_get_operation(
            action=OperationAction.UPDATE,
            idempotency_key="scheduled-elsewhere",
            request={"node_ids": NODE_IDS},
            node_ids=NODE_IDS,
        )
        response = self.request("POST", "/api/v1/updates/run", {}, key="update-now-2")
        self.assert_refused((409, "update_in_progress"), response)
        self.assertEqual(queued.id, response[1]["error"]["operation_id"])

    def scheduled_service(self) -> UpdateService:
        """An update service of the host whose slot is due."""
        store = SettingsStore(self.paths.data_dir / "schedule-test.json")
        saved_at = (SLOT - timedelta(days=1)).isoformat()
        store.save(UpdateSettings(enabled=True, updated_at=saved_at))
        service = UpdateService(
            store=store,
            relay=self.host.update_relay,
            app=lambda: self.host.app,
            node_ops=self.host.current_update_ops,
            now=lambda: SLOT + timedelta(minutes=10),
        )
        service._mutex = ObservedLock()
        return service

    def meanwhile(self, service: UpdateService, call: Callable[[], object]) -> Future:
        """Make another request's ``call`` until it ends or waits for the lock."""
        stopped = service._mutex.contended
        stopped.clear()
        executor = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(executor.shutdown)
        request = executor.submit(call)
        request.add_done_callback(lambda _request: stopped.set())
        self.assertTrue(stopped.wait(timeout=5))
        return request

    def assert_request_refused(self, code: str, request: Future) -> None:
        with self.assertRaises(ApplicationError) as caught:
            request.result(timeout=5)
        self.assertEqual(code, caught.exception.code)

    def request_while_queuing(
        self,
        start: Callable[[UpdateService], object],
        call: Callable[[UpdateService], object] = UpdateService.start_check,
    ) -> Future:
        """Make a ``call``, by default a check, while ``start`` queues its update."""
        service = self.scheduled_service()
        requests = []

        def queue(_body: dict, *, idempotency_key: str, **_options: object) -> dict:
            requests.append(self.meanwhile(service, lambda: call(service)))
            self.journal.create_or_get_operation(
                action=OperationAction.UPDATE,
                idempotency_key=idempotency_key,
                request={"node_ids": NODE_IDS},
                node_ids=NODE_IDS,
            )
            return {}

        with patch.object(self.host.app, "submit_update", queue):
            start(service)
        return requests[0]

    def test_no_check_starts_while_an_update_is_being_queued(self) -> None:
        check = self.request_while_queuing(
            lambda service: service.submit_update({}, idempotency_key="update-now")
        )
        self.assert_request_refused("update_in_progress", check)

    def test_no_check_starts_while_a_due_slot_is_being_queued(self) -> None:
        check = self.request_while_queuing(UpdateService.tick)
        self.assert_request_refused("update_in_progress", check)

    def test_no_update_is_queued_while_a_check_is_starting(self) -> None:
        service = self.scheduled_service()
        updates = []

        def update_after_looking(app: object) -> tuple[str | None, str | None]:
            found = _update_operation_ids(app)
            if not updates:
                updates.append(
                    self.meanwhile(
                        service,
                        lambda: service.submit_update({}, idempotency_key="update-now"),
                    )
                )
            return found

        with (
            patch(
                "controller.updates.service._update_operation_ids", update_after_looking
            ),
            patch.object(service, "_check"),
        ):
            service.start_check()

        self.assert_request_refused("update_check_running", updates[0])

    def test_no_helper_install_starts_while_an_update_is_being_queued(self) -> None:
        install = self.request_while_queuing(
            lambda service: service.submit_update({}, idempotency_key="update-now"),
            lambda service: service.install_helper({"password": "correct-horse-7"}),
        )
        self.assert_request_refused("update_in_progress", install)

    def test_no_update_starts_while_a_helper_is_installed(self) -> None:
        service = self.scheduled_service()
        ops = self.host.current_update_ops()
        install_helper = ops.install_helper

        def install_meanwhile(node_id: str, password: str) -> None:
            with self.assertRaises(ApplicationError) as caught:
                service.submit_update({}, idempotency_key="update-now")
            self.assertEqual("helper_install_running", caught.exception.code)
            service.tick()
            self.assertEqual([], self.journal.list_operations())
            install_helper(node_id, password)

        with patch.object(ops, "install_helper", install_meanwhile):
            service.install_helper({"password": "correct-horse-7"})
        service.tick()

        self.assertEqual(1, len(self.journal.list_operations()))

    def test_only_one_of_two_updates_at_once_is_queued(self) -> None:
        service = self.scheduled_service()
        create = self.journal.create_or_get_operation
        first = iter([True])
        others = []

        def create_after_another_request(**operation: object) -> object:
            if next(first, False):
                others.append(
                    self.meanwhile(
                        service,
                        lambda: service.submit_update({}, idempotency_key="update-2"),
                    )
                )
            return create(**operation)

        with (
            patch.object(
                self.journal, "create_or_get_operation", create_after_another_request
            ),
            patch.object(self.host.app.update_engine, "run"),
        ):
            service.submit_update({}, idempotency_key="update-1")

        self.assert_request_refused("update_in_progress", others[0])

    def test_due_slot_starts_one_update_per_slot(self) -> None:
        service = self.scheduled_service()

        service.tick()
        service.tick()

        updates = [
            record.idempotency_key
            for record in self.journal.list_operations()
            if record.action is OperationAction.UPDATE
        ]
        self.assertEqual([slot_key(SLOT)], updates)
        self.assertIsNone(service.overview()["schedule_error"])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
