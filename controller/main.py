# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Command-line entry point for the loopback-only DGX Spark Controller."""

from __future__ import annotations

import argparse
import fcntl
import logging
import os
import signal
import threading
import time
import webbrowser
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from controller.host import ServiceHost
from controller.paths import resolve_app_paths
from controller.server import create_server

logger = logging.getLogger(__name__)

# The launcher kills a service that has not ended after 10 seconds.
LOCK_WAIT_SECONDS = 15.0


def start_parent_watchdog(
    server: Any,
    shutdown_started: threading.Event,
    *,
    getppid: Callable[[], int] = os.getppid,
    interval_seconds: float = 1.0,
) -> threading.Thread | None:
    """Stop the local service, never a remote model, when the launcher is gone.

    The launcher opts in through ``DGX_CONTROLLER_EXIT_WITH_PARENT=1``.
    """
    if os.environ.get("DGX_CONTROLLER_EXIT_WITH_PARENT") != "1":
        return None
    expected_parent = getppid()
    if expected_parent <= 1:
        return None

    def watch() -> None:
        while not shutdown_started.wait(interval_seconds):
            if getppid() == expected_parent:
                continue
            if not shutdown_started.is_set():
                shutdown_started.set()
                # A dedicated thread, so BaseServer.shutdown cannot deadlock
                # the serve_forever thread.
                server.shutdown()
            return

    thread = threading.Thread(
        target=watch, name="dgx-controller-parent-watchdog", daemon=True
    )
    thread.start()
    return thread


def lock_data_folder(folder: Path) -> None:
    """Refuse a second controller on the journal in ``folder``, on any port.

    The kernel drops the lock when the process ends, even if it is killed. A
    controller that is just ending gets some time, so that a restart works.
    """
    lock = os.open(folder / "controller.lock", os.O_RDWR | os.O_CREAT, 0o600)
    deadline = time.monotonic() + LOCK_WAIT_SECONDS
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise SystemExit(
                    f"Another controller uses the data folder {folder}. After a "
                    "force quit it may still be finishing an operation: wait and "
                    "start again. Otherwise stop it, or set DGX_CONTROLLER_HOME to "
                    "another folder for this one."
                ) from None
            time.sleep(0.2)
        except OSError as error:
            logger.warning("%s cannot be locked: %s", folder, error)
            return


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    paths = resolve_app_paths()
    parser = argparse.ArgumentParser(
        prog="dgx-spark-controller",
        description="Run the local DGX Spark Controller API and browser UI.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="loopback bind address (default: %(default)s)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=18876,
        help="loopback TCP port (default: %(default)s)",
    )
    parser.add_argument(
        "--mode",
        choices=("live", "fake"),
        default="live",
        help="transport mode (default: %(default)s)",
    )
    parser.add_argument(
        "--nodes",
        type=Path,
        default=paths.nodes_file,
        help="nodes JSON written by the setup wizard (default: %(default)s)",
    )
    parser.add_argument(
        "--profiles",
        type=Path,
        action="append",
        help="directory of reviewed profile JSON files; repeatable "
        f"(default: {paths.profiles_dir} and {paths.generated_profiles_dir})",
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=paths.database_path,
        help="local SQLite journal path (default: %(default)s)",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="open the UI in the default browser once the server is listening",
    )
    parser.add_argument(
        "--no-startup-reconcile",
        action="store_true",
        help="skip the read-only startup reconciliation pass (diagnostics only)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    paths = resolve_app_paths().ensure()
    # The port comes first: if it is in use, another controller may own the journal.
    # The service then asks every node, which takes long if some do not answer.
    server = create_server(host=args.host, port=args.port)
    serving = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.2},
        name="dgx-controller-http",
        daemon=True,
    )
    serving.start()
    if args.open_browser:
        webbrowser.open(f"http://{args.host}:{server.server_address[1]}/")
    try:
        lock_data_folder(paths.data_dir)
        host = ServiceHost(
            paths=paths,
            mode=args.mode,
            nodes_path=args.nodes,
            profile_dirs=tuple(args.profiles) if args.profiles else None,
            database_path=args.database,
            start_reconciliation=not args.no_startup_reconcile,
        )
    except BaseException:
        server.shutdown()
        server.server_close()
        raise
    shutdown_started = threading.Event()

    def request_shutdown(_signum: object, _frame: object) -> None:
        if shutdown_started.is_set():
            return
        shutdown_started.set()
        threading.Thread(
            target=server.shutdown, name="dgx-controller-shutdown", daemon=True
        ).start()

    previous_handlers = {
        number: signal.signal(number, request_shutdown)
        for number in (signal.SIGINT, signal.SIGTERM)
    }
    start_parent_watchdog(server, shutdown_started)
    server.host = host
    try:
        serving.join()
    finally:
        for number, handler in previous_handlers.items():
            signal.signal(number, handler)
        server.server_close()
        # Local shutdown never unloads a remote model; interrupted lifecycle
        # work is resolved by startup reconciliation on the next run.
        host.close()
    # Without a request to shut down, the server ended by an error.
    return 0 if shutdown_started.is_set() else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
