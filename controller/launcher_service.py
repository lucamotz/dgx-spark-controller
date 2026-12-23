# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""The local controller service that the desktop launcher reuses, starts and stops."""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import IO, Any, Protocol

from controller.paths import AppPaths, resolve_app_paths

LOOPBACK_HOST = "127.0.0.1"
DEFAULT_PORT = 18876
HEALTH_PATH = "/api/health"
HEALTH_TIMEOUT_SECONDS = 1.5
STARTUP_TIMEOUT_SECONDS = 30.0
STOP_GRACE_SECONDS = 10.0
KILL_GRACE_SECONDS = 5.0
LOG_TAIL_LINES = 15
# The directory that contains the ``controller`` package.
PACKAGE_PARENT = Path(__file__).resolve().parents[1]

# (url, timeout) -> response context manager
Opener = Callable[[str, float], Any]


class ChildProcess(Protocol):
    """The subset of :class:`subprocess.Popen` the launcher relies on."""

    @property
    def returncode(self) -> int | None: ...

    def poll(self) -> int | None: ...

    def wait(self, timeout: float | None = None) -> int: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...


class LaunchError(RuntimeError):
    """The local service could not be made available (user-facing message)."""


def service_url(port: int) -> str:
    return f"http://{LOOPBACK_HOST}:{port}"


def build_service_command(python: str, port: int) -> list[str]:
    if not 0 < port < 65536:
        raise ValueError("port must be between 1 and 65535")
    return [python, "-m", "controller", "--host", LOOPBACK_HOST, "--port", str(port)]


def build_child_environment(
    base: Mapping[str, str], home_dir: Path | None
) -> dict[str, str]:
    """Copy ``base`` and make the child exit when the launcher disappears."""
    environment = {
        **base,
        "DGX_CONTROLLER_EXIT_WITH_PARENT": "1",
        "PYTHONUNBUFFERED": "1",
    }
    if home_dir is not None:
        # The child has another working directory, where a relative home would differ.
        environment["DGX_CONTROLLER_HOME"] = str(home_dir)
    return environment


# Loopback probes must never go through an HTTP proxy from the environment.
_PROXY_FREE_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def open_without_proxy(url: str, timeout: float) -> Any:
    return _PROXY_FREE_OPENER.open(url, timeout=timeout)


def check_health(base_url: str, *, opener: Opener = open_without_proxy) -> bool:
    """Whether ``GET /api/health`` answers 200 with a JSON ``status`` of ``ok``."""
    url = base_url.rstrip("/") + HEALTH_PATH
    try:
        with opener(url, HEALTH_TIMEOUT_SECONDS) as response:
            if response.status != 200:
                return False
            payload = json.loads(response.read(65536).decode("utf-8"))
    except (OSError, ValueError, http.client.HTTPException):
        return False
    return isinstance(payload, dict) and payload.get("status") == "ok"


def port_accepts_connections(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


def wait_for_health(
    base_url: str,
    process: ChildProcess,
    *,
    timeout: float = STARTUP_TIMEOUT_SECONDS,
    opener: Opener = open_without_proxy,
    cancel: threading.Event | None = None,
    poll_interval: float = 0.25,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Any] | None = None,
) -> bool:
    """Poll the health route until it answers; return False once ``cancel`` is set.

    Raises:
        LaunchError: If ``process`` exits first or ``timeout`` elapses.

    """
    cancel = cancel or threading.Event()
    sleep = sleep or cancel.wait
    deadline = clock() + timeout
    while not cancel.is_set():
        if check_health(base_url, opener=opener):
            return True
        exit_code = process.poll()
        if exit_code is not None:
            raise LaunchError(
                f"The local controller exited with code {exit_code} "
                f"before {HEALTH_PATH} became ready."
            )
        if clock() >= deadline:
            raise LaunchError(
                "The local controller did not become healthy "
                f"within {timeout:g} seconds."
            )
        sleep(poll_interval)
    return False


def stop_child(
    process: ChildProcess | None,
    *,
    grace_seconds: float = STOP_GRACE_SECONDS,
    kill_seconds: float = KILL_GRACE_SECONDS,
) -> int | None:
    """Terminate a child and kill it after the grace period.

    Returns:
        The exit code, or None without a child or when it could not be reaped.

    """
    if process is None:
        return None
    if process.poll() is not None:
        return process.returncode
    with contextlib.suppress(OSError):
        process.terminate()
    with contextlib.suppress(subprocess.TimeoutExpired):
        return process.wait(timeout=grace_seconds)
    with contextlib.suppress(OSError):
        process.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        return process.wait(timeout=kill_seconds)
    return None


def read_log_tail(path: Path) -> str:
    """Return the last lines of ``path``, or "" if it is unreadable."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            return "".join(deque(stream, maxlen=LOG_TAIL_LINES)).rstrip()
    except OSError:
        return ""


def _open_private_log(path: Path) -> IO[str]:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    return os.fdopen(descriptor, "a", buffering=1, encoding="utf-8")


class LocalService:
    """A healthy loopback controller: one that already runs, or a child of this object.

    Only that child is ever stopped. An object is single-use: once :meth:`cancel` or
    :meth:`stop` ran, it stays cancelled.
    """

    def __init__(
        self,
        *,
        port: int = DEFAULT_PORT,
        python: str | None = None,
        paths: AppPaths | None = None,
        cwd: Path = PACKAGE_PARENT,
        environ: Mapping[str, str] | None = None,
        opener: Opener = open_without_proxy,
        popen: Callable[..., ChildProcess] = subprocess.Popen,
        probe_port: Callable[[str, int], bool] = port_accepts_connections,
        poll_interval: float = 0.25,
    ) -> None:
        self.port = port
        self.url = service_url(port)
        self.command = build_service_command(python or sys.executable, port)
        self.cancelled = threading.Event()
        self.reused = False
        self._paths = paths or resolve_app_paths()
        self._cwd = cwd
        self._environ = os.environ if environ is None else environ
        self._opener = opener
        self._popen = popen
        self._probe_port = probe_port
        self._poll_interval = poll_interval
        self._state_lock = threading.Lock()
        self._stop_lock = threading.Lock()
        self._process: ChildProcess | None = None
        self._log_stream: IO[str] | None = None

    @property
    def log_path(self) -> Path:
        """The file that receives the child's stdout and stderr."""
        return self._paths.app_log_file

    @property
    def owns_child(self) -> bool:
        """Whether this object supervises a child it started and has not stopped."""
        return self._process is not None

    def log_hint(self) -> str:
        """Say where to look after a failure, with the latest log lines."""
        tail = read_log_tail(self.log_path)
        hint = f"See the log at {self.log_path}."
        return f"{hint}\n\nLast log lines:\n{tail}" if tail else hint

    def start(self) -> bool:
        """Make a healthy controller reachable at ``url``; False means cancelled.

        Raises:
            LaunchError: If the service cannot be started.

        """
        if self.cancelled.is_set():
            return False
        if check_health(self.url, opener=self._opener):
            self.reused = True
            return True
        if self._probe_port(LOOPBACK_HOST, self.port):
            raise LaunchError(
                f"Port {self.port} on {LOOPBACK_HOST} is used by a program that "
                "is not a healthy DGX Spark Controller. Stop that program or "
                "choose another port with --port."
            )
        process = self._spawn_child()
        if process is None:
            return False
        try:
            ready = wait_for_health(
                self.url,
                process,
                opener=self._opener,
                cancel=self.cancelled,
                poll_interval=self._poll_interval,
            )
        except LaunchError as error:
            cancelled = self.cancelled.is_set()
            self.stop()
            if cancelled:
                return False
            raise LaunchError(f"{error} {self.log_hint()}") from None
        if not ready:
            self.stop()
            return False
        if process.poll() is not None:
            # Another launcher bound the port first: use it, never stop it.
            _, log = self._detach_child()
            if log is not None:
                log.close()
            self.reused = True
        return True

    def _spawn_child(self) -> ChildProcess | None:
        """Start the child with its output in the log, unless already cancelled."""
        with self._state_lock:
            if self.cancelled.is_set():
                return None
            try:
                log = self._open_log()
            except OSError as error:
                raise LaunchError(
                    f"Could not prepare the local log {self.log_path}: {error}. "
                    "Check the free disk space and the folder permissions."
                ) from error
            try:
                process = self._popen(
                    self.command,
                    cwd=str(self._cwd),
                    env=build_child_environment(self._environ, self._paths.home_dir),
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    close_fds=True,
                )
            except OSError as error:
                log.close()
                raise LaunchError(
                    f"Could not start the local controller: {error}. {self.log_hint()}"
                ) from error
            self._process = process
            self._log_stream = log
            return process

    def _open_log(self) -> IO[str]:
        """Open the log and write the line that marks a new start."""
        log = _open_private_log(self._paths.ensure().app_log_file)
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        try:
            log.write(
                f"\n--- {stamp} launcher pid {os.getpid()} starting: "
                f"{shlex.join(self.command)}\n"
            )
        except OSError:
            # Closing tries to write the line again.
            with contextlib.suppress(OSError):
                log.close()
            raise
        return log

    def _detach_child(self) -> tuple[ChildProcess | None, IO[str] | None]:
        """Give up ownership of the child and its log stream, and return both."""
        with self._state_lock:
            process, self._process = self._process, None
            log, self._log_stream = self._log_stream, None
        return process, log

    def wait_for_child_exit(self, poll_interval: float) -> int | None:
        """Block until the child exits by itself; None means cancelled.

        A reused service has no child to watch, so only :meth:`cancel` ends the wait.
        """
        while not self.cancelled.wait(poll_interval):
            process = self._process
            exit_code = None if process is None else process.poll()
            if exit_code is not None:
                return exit_code
        return None

    def cancel(self) -> None:
        """Abort :meth:`start` or a wait without blocking; safe from any thread."""
        self.cancelled.set()

    def stop(self) -> int | None:
        """Stop the child, if there is one, and return its exit code.

        Idempotent and thread-safe.
        """
        self.cancelled.set()
        with self._stop_lock:
            process, log = self._detach_child()
            exit_code = stop_child(process)
            if log is not None:
                with contextlib.suppress(OSError, ValueError):
                    log.write(
                        "--- launcher stopped the local controller "
                        f"(exit code {exit_code})\n"
                    )
                    log.close()
            return exit_code


class StopSignals:
    """Route SIGINT, SIGTERM and SIGHUP to a callback once.

    A Python signal handler only runs when the main thread executes bytecode,
    which a Cocoa or Qt event loop may not do for a long time. A watcher thread
    on :func:`signal.set_wakeup_fd` therefore delivers the request too, so the
    callback must be idempotent and thread-safe.
    """

    NAMES = ("SIGINT", "SIGTERM", "SIGHUP")

    def __init__(self, callback: Callable[[], object]) -> None:
        self.received: int | None = None
        self._callback = callback
        self._numbers = {
            int(getattr(signal, name)) for name in self.NAMES if hasattr(signal, name)
        }
        self._previous: dict[int, Any] = {}
        self._previous_wakeup = -1
        self._sockets: tuple[socket.socket, socket.socket] | None = None
        self._watcher: threading.Thread | None = None
        self._lock = threading.Lock()

    def install(self) -> bool:
        """Install the handlers; False outside the main thread, where Python cannot."""
        if threading.current_thread() is not threading.main_thread():
            return False
        for number in self._numbers:
            self._previous[number] = signal.signal(number, self._handle)
        try:
            reader, writer = socket.socketpair()
        except OSError:
            return True
        try:
            writer.setblocking(False)
            self._previous_wakeup = signal.set_wakeup_fd(
                writer.fileno(), warn_on_full_buffer=False
            )
        except (OSError, ValueError):
            reader.close()
            writer.close()
            return True
        self._sockets = (reader, writer)
        self._watcher = threading.Thread(
            target=self._watch, args=(reader,), name="dgx-launcher-signals", daemon=True
        )
        self._watcher.start()
        return True

    def restore(self) -> None:
        """Restore the previous handlers and wakeup fd."""
        if threading.current_thread() is not threading.main_thread():
            return
        for number, handler in self._previous.items():
            signal.signal(number, handler)
        self._previous.clear()
        if self._sockets is None:
            return
        reader, writer = self._sockets
        with contextlib.suppress(OSError, ValueError):
            signal.set_wakeup_fd(self._previous_wakeup)
        with contextlib.suppress(OSError):
            writer.shutdown(socket.SHUT_RDWR)
        if self._watcher is not None:
            self._watcher.join(timeout=1.0)
        reader.close()
        writer.close()
        self._sockets = None
        self._watcher = None

    def _handle(self, signum: int, _frame: object) -> None:
        self._fire(signum)

    def _watch(self, reader: socket.socket) -> None:
        while True:
            try:
                data = reader.recv(64)
            except OSError:
                return
            if not data:
                return
            for number in data:
                if number in self._numbers:
                    self._fire(number)

    def _fire(self, signum: int) -> None:
        with self._lock:
            if self.received is not None:
                return
            self.received = signum
        self._callback()
