# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""The order of a start: the port first, then the service, then its requests."""

from __future__ import annotations

import errno
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from controller.host import ServiceHost
from controller.launcher_service import check_health
from controller.main import lock_data_folder, main
from controller.paths import resolve_app_paths
from controller.server import create_server


class StartTests(unittest.TestCase):
    def setUp(self) -> None:
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"DGX_CONTROLLER_HOME": home}))

    def test_a_port_in_use_ends_the_start_before_the_service_exists(self) -> None:
        with (
            socket.create_server(("127.0.0.1", 0)) as other,
            patch("controller.main.ServiceHost") as service,
            self.assertRaises(OSError),
        ):
            main(["--mode", "fake", "--port", str(other.getsockname()[1])])
        service.assert_not_called()

    def test_an_unexpected_error_ends_the_start_and_frees_the_port(self) -> None:
        servers = []

        def fail(**_options):
            raise RuntimeError("the journal is damaged")

        def create(**options):
            servers.append(create_server(**options))
            return servers[0]

        with (
            patch("controller.main.create_server", create),
            patch("controller.main.ServiceHost", fail),
            self.assertRaisesRegex(RuntimeError, "the journal is damaged"),
        ):
            main(["--mode", "fake", "--port", "0"])
        socket.create_server(servers[0].server_address).close()

    def test_a_launcher_that_dies_during_the_start_ends_the_service(self) -> None:
        service = """
import time
from controller import main
def start(**_options):
    print("starting", flush=True)
    time.sleep(60)
    raise SystemExit
main.ServiceHost = start
main.main(["--mode", "fake", "--port", "0"])
"""
        launcher = f"""
import subprocess, sys
command = [sys.executable, "-c", {service!r}]
subprocess.Popen(command, stdout=subprocess.PIPE).stdout.readline()
"""
        # The service holds stderr open, so this returns when it has ended too.
        subprocess.run(
            [sys.executable, "-c", launcher],
            env={**os.environ, "DGX_CONTROLLER_EXIT_WITH_PARENT": "1"},
            stderr=subprocess.PIPE,
            timeout=30,
            check=True,
        )

    def test_health_answers_during_the_start_and_requests_after_it(self) -> None:
        healthy_during_the_start = []
        requests = []
        change = {"method": "POST", "headers": {"Idempotency-Key": "during-the-start"}}

        def create(**options):
            self.server = create_server(**options)
            self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
            return self.server

        def request_then_stop() -> None:
            try:
                with urllib.request.urlopen(
                    f"{self.url}/api/v1/bootstrap", timeout=30
                ) as response:
                    requests.append(response.status)
                os.kill(os.getpid(), signal.SIGTERM)
            finally:
                self.server.shutdown()

        def start(**options):
            client.start()
            healthy_during_the_start.append(check_health(self.url))
            # Its client may be gone long before the service could run it.
            request = urllib.request.Request(f"{self.url}/api/v1/reconcile", **change)
            with self.assertRaises(urllib.error.HTTPError) as refused:
                urllib.request.urlopen(request, timeout=2)
            with refused.exception as answer:
                error = json.load(answer)["error"]
            self.assertEqual(
                (503, "controller_loading", True),
                (answer.status, error["code"], error["retryable"]),
            )
            client.join(0.3)
            self.assertEqual([], requests, "answered before the service exists")
            return ServiceHost(**options)

        client = threading.Thread(target=request_then_stop, daemon=True)
        with (
            patch("controller.main.create_server", create),
            patch("controller.main.ServiceHost", start),
        ):
            self.assertEqual(0, main(["--mode", "fake", "--port", "0"]))
        self.assertEqual([True], healthy_during_the_start)
        self.assertEqual([200], requests)

    def test_a_data_folder_in_use_ends_the_start_before_the_service_exists(
        self,
    ) -> None:
        with (
            self.data_folder_in_use() as folder,
            patch("controller.main.LOCK_WAIT_SECONDS", 0),
            patch("controller.main.ServiceHost", side_effect=AssertionError),
            self.assertRaises(SystemExit) as end,
        ):
            main(["--mode", "fake", "--port", "0"])
        self.assertIn(str(folder), str(end.exception))

    def test_a_start_waits_for_a_controller_that_is_ending(self) -> None:
        with self.data_folder_in_use() as folder:
            threading.Timer(0.3, self.lock.close).start()
            lock_data_folder(folder)

    def test_a_file_system_without_locks_does_not_stop_the_start(self) -> None:
        unsupported = OSError(errno.ENOTSUP, "Operation not supported")
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("fcntl.flock", side_effect=unsupported),
            self.assertLogs("controller.main", "WARNING") as logs,
        ):
            lock_data_folder(Path(folder))
        self.assertIn("Operation not supported", logs.output[0])

    @contextmanager
    def data_folder_in_use(self) -> Iterator[Path]:
        """Lock the folder like another controller, until ``self.lock`` is closed."""
        folder = resolve_app_paths().ensure().data_dir
        with open(folder / "controller.lock", "w") as self.lock:
            fcntl.flock(self.lock, fcntl.LOCK_EX)
            yield folder


if __name__ == "__main__":
    unittest.main()
