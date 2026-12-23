# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Bounded SSH execution of fixed scripts on the configured nodes.

It does not decide what may run: the managed transport, the runner and the
recipe and update node operations hold those allowlists.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import IO, cast

from controller.domain import DEFAULT_SSH_PORT

MAX_REMOTE_SCRIPT_BYTES = 64 * 1024
PIPELINE_POLL_SECONDS = 0.2
SSH_FAILED = 255  # the exit status of ssh for its own failures
_HOST_KEY_CHANGED = "remote host identification has changed"


class SSHExecutionError(RuntimeError):
    """An SSH session could not run, or a checked remote script failed."""


def batch_options(connect_timeout_seconds: int) -> tuple[str, ...]:
    """The ``-o`` options of every non-interactive, bounded SSH session."""
    return (
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={connect_timeout_seconds}",
        "-o",
        "ServerAliveInterval=5",
        "-o",
        "ServerAliveCountMax=2",
    )


def ssh_failure_reason(stderr: str) -> tuple[str, str] | None:
    """Return a stable code and a message for a known OpenSSH error, if it is one."""
    lowered = stderr.lower()

    def reports(*errors: str) -> bool:
        return any(error in lowered for error in errors)

    if reports(_HOST_KEY_CHANGED):
        return (
            "host_key_changed",
            "The node's SSH host key changed since it was trusted. Verify the node "
            "before continuing.",
        )
    if reports(
        "host key verification failed",
        "no ed25519 host key is known",
        "host key is not known",
    ):
        return (
            "host_key_untrusted",
            "The node's SSH host key has not been confirmed yet.",
        )
    if reports("permission denied"):
        return (
            "auth_failed",
            "The node rejected this SSH key. Authorise the key on the node first.",
        )
    if reports("could not resolve hostname", "name or service not known"):
        return "host_unresolvable", "The host name could not be resolved."
    if reports("connection refused"):
        return "ssh_refused", "SSH is not accepting connections on this host and port."
    if reports("connection reset"):
        return "ssh_failed", "The node closed the SSH connection."
    if reports(
        "timed out",
        "no route to host",
        "host is down",
        "network is unreachable",
    ):
        return "unreachable", "The node did not answer on the network."
    if reports("network is down", "assign requested address"):
        return (
            "ssh_failed",
            "The controller host's own network is down or has no usable address.",
        )
    if reports("identity file") and reports("not accessible"):
        return "ssh_key_not_found", "The selected SSH key file is not accessible."
    return None


@dataclass(frozen=True)
class SSHNode:
    id: str
    host: str
    user: str
    key_path: str
    connect_timeout_seconds: int = 10
    port: int = DEFAULT_SSH_PORT

    def __post_init__(self) -> None:
        if not self.id or not self.host or not self.user or not self.key_path:
            raise ValueError("SSH node id, host, user, and key_path are required")
        if self.connect_timeout_seconds <= 0:
            raise ValueError("SSH connect timeout must be positive")

    @property
    def destination(self) -> str:
        return f"{self.user}@{self.host}"

    @property
    def expanded_key_path(self) -> str:
        return os.path.expanduser(self.key_path)


@dataclass(frozen=True)
class SSHExecution:
    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    @property
    def detail(self) -> str:
        """What the remote command said about its outcome, possibly nothing."""
        return self.stderr.strip() or self.stdout.strip()


class SSHExecutor:
    def __init__(
        self, nodes: Mapping[str, SSHNode], *, extra_options: tuple[str, ...] = ()
    ) -> None:
        """``extra_options`` are the controller's own ``-o`` pairs, such as the
        pinned known_hosts file, never request data."""
        if (
            len(extra_options) % 2
            or any(flag != "-o" for flag in extra_options[0::2])
            or any(not value or value.startswith("-") for value in extra_options[1::2])
        ):
            raise ValueError("extra SSH options must be '-o' NAME=VALUE pairs")
        self._extra_options = tuple(extra_options)
        self._nodes = dict(nodes)
        if not self._nodes:
            raise ValueError("at least one SSH node must be configured")
        if any(key != node.id for key, node in self._nodes.items()):
            raise ValueError("SSH node registry keys must equal SSHNode.id")

    def node(self, node_id: str) -> SSHNode:
        try:
            return self._nodes[node_id]
        except KeyError as exc:
            raise SSHExecutionError(f"unknown configured node: {node_id}") from exc

    def command_for(
        self, node_id: str, remote_command: str = "bash -s"
    ) -> tuple[str, ...]:
        node = self.node(node_id)
        # The default is not passed: a Port in the operator's ssh_config still counts.
        port = () if node.port == DEFAULT_SSH_PORT else ("-p", str(node.port))
        return (
            "ssh",
            *batch_options(node.connect_timeout_seconds),
            *self._extra_options,
            *port,
            "-i",
            node.expanded_key_path,
            node.destination,
            remote_command,
        )

    def reverse_tunnel_command(
        self, node_id: str, remote_port: int, local_port: int
    ) -> tuple[str, ...]:
        """Return the argv that forwards the node's loopback ``remote_port`` here.

        The session exits if the node refuses the forward. The remote command
        waits for stdin to close, so the tunnel ends with the controller process
        that holds the pipe.
        """
        if not (1024 <= remote_port <= 65535 and 1 <= local_port <= 65535):
            raise ValueError("tunnel ports are out of range")
        return (
            *self.command_for(node_id, "cat >/dev/null")[:-2],
            "-o",
            "ExitOnForwardFailure=yes",
            # A shared master connection would keep the forward alive.
            "-o",
            "ControlMaster=no",
            "-o",
            "ControlPath=none",
            "-R",
            f"127.0.0.1:{remote_port}:127.0.0.1:{local_port}",
            self.node(node_id).destination,
            "cat >/dev/null",
        )

    def run_script(
        self,
        node_id: str,
        script: str,
        *,
        timeout_seconds: float,
        check: bool = False,
    ) -> SSHExecution:
        """Send one reviewed script over stdin and capture its result."""
        if timeout_seconds <= 0:
            raise ValueError("SSH command timeout must be positive")
        if not script.strip():
            raise ValueError("remote script must not be empty")
        if len(script.encode("utf-8")) > MAX_REMOTE_SCRIPT_BYTES:
            raise ValueError("remote script exceeds the 64 KiB safety limit")
        self._require_key_file(node_id)
        try:
            result = _run_captured(self.command_for(node_id), script, timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            # Its text is the whole ssh argv; keep that out of the message.
            raise SSHExecutionError(
                f"the SSH session for node {node_id} timed out after "
                f"{timeout_seconds:g} seconds"
            ) from exc
        except OSError as exc:
            raise SSHExecutionError(
                f"could not start ssh for node {node_id}: {exc}"
            ) from exc
        failure = self._connection_failure(node_id, result)
        if failure:
            result = SSHExecution(result.returncode, result.stdout, failure)
        if check and not result.ok:
            raise SSHExecutionError(
                failure
                or f"the remote script on node {node_id} exited with status "
                f"{result.returncode}: {result.detail or 'no remote detail'}"
            )
        return result

    def _connection_failure(self, node_id: str, result: SSHExecution) -> str | None:
        """Why the controller never reached the node, if that is what failed.

        The exit status alone does not tell: a script passes on that of an ssh to
        another node, and a connection can drop while the script runs. So the text
        must have a line that OpenSSH prints for a connection to this node that was
        never made. A changed host key keeps OpenSSH's warning and fingerprint.
        """
        if result.returncode != SSH_FAILED or result.stdout:
            return None
        node = self.node(node_id)
        address = re.escape(node.host)
        never_made = re.search(
            rf"(?im)^(?:ssh: connect to host {address} port "
            rf"|ssh: Could not resolve hostname {address}:"
            rf"|{re.escape(node.user)}@{address}: Permission denied"
            rf"|Connection (?:reset by|to) {address} port "
            rf"|No \S+ host key is known for \[?{address}[] ]).*",
            result.stderr,
        )
        if never_made is None or _HOST_KEY_CHANGED in result.stderr.lower():
            return None
        reason = ssh_failure_reason(never_made[0])
        return reason and f"the SSH connection to node {node_id} failed: {reason[1]}"

    def pipeline(
        self,
        stages: Sequence[tuple[str, str]],
        *,
        data: bytes,
        timeout_seconds: float,
        stop: Callable[[], bool],
    ) -> SSHExecution:
        """Run fixed commands on nodes, each one's output feeding the next.

        ``stages`` are ``(node_id, command)`` pairs and ``data`` is the first
        command's input. The bytes between nodes pass through this host without
        being stored, and no output is captured. The result fails when any
        command does. When ``stop()`` becomes true or the timeout expires,
        every ssh process is killed and ``SSHExecutionError`` is raised.
        """
        if timeout_seconds <= 0:
            raise ValueError("SSH command timeout must be positive")
        for node_id, _command in stages:
            self._require_key_file(node_id)
        deadline = time.monotonic() + timeout_seconds
        processes: list[subprocess.Popen[bytes]] = []
        try:
            self._start_stages(stages, data, processes)
            while any(process.poll() is None for process in processes):
                if stop():
                    raise SSHExecutionError("the SSH pipeline was stopped")
                if time.monotonic() >= deadline:
                    raise SSHExecutionError(
                        f"the SSH pipeline timed out after {timeout_seconds:g} seconds"
                    )
                time.sleep(PIPELINE_POLL_SECONDS)
        except OSError as exc:
            raise SSHExecutionError(f"could not start ssh: {exc}") from exc
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.wait()
        failures = [process.returncode for process in processes if process.returncode]
        return SSHExecution(failures[0] if failures else 0, "", "")

    def _start_stages(
        self,
        stages: Sequence[tuple[str, str]],
        data: bytes,
        processes: list[subprocess.Popen[bytes]],
    ) -> None:
        """Start one ssh process per stage, each reading the one before it.

        Every started process is appended to ``processes`` at once, so that the
        caller can kill it when a later one does not start.
        """
        with tempfile.TemporaryFile() as first_input:
            first_input.write(data)
            first_input.seek(0)
            upstream: IO[bytes] = first_input
            for index, (node_id, command) in enumerate(stages):
                last = index == len(stages) - 1
                processes.append(
                    subprocess.Popen(
                        self.command_for(node_id, command),
                        stdin=upstream,
                        stdout=subprocess.DEVNULL if last else subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                    )
                )
                # Only the next stage may hold the read end, so a stage that
                # exits early stops the one before it.
                if upstream is not first_input:
                    upstream.close()
                if not last:
                    upstream = cast(IO[bytes], processes[-1].stdout)

    def run_argv(
        self,
        node_id: str,
        argv: tuple[str, ...],
        *,
        stdin: str,
        timeout_seconds: float,
    ) -> SSHExecution:
        """Run one fixed argv, shell-quoted for the node's login shell.

        ``stdin`` may hold a secret (the one-time sudo password of a helper
        install), so it goes over the pipe only and never appears in an argv,
        an exception or a log.
        """
        if timeout_seconds <= 0:
            raise ValueError("SSH command timeout must be positive")
        if not argv or any("\n" in part or "\0" in part for part in argv):
            raise ValueError("remote argv must be single-line words")
        self._require_key_file(node_id)
        try:
            return _run_captured(
                self.command_for(node_id, shlex.join(argv)), stdin, timeout_seconds
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SSHExecutionError(
                f"the SSH session for node {node_id} failed: {type(exc).__name__}"
            ) from None

    def _require_key_file(self, node_id: str) -> None:
        if not os.path.isfile(self.node(node_id).expanded_key_path):
            raise SSHExecutionError(
                f"configured SSH key file for node {node_id} was not found, "
                "check its local path"
            )


def _run_captured(
    command: tuple[str, ...], stdin: str, timeout_seconds: float
) -> SSHExecution:
    """Run ssh and decode its output, where U+FFFD replaces what is not UTF-8.

    The ids, hashes and markers that output is checked against never contain
    U+FFFD, so replaced text cannot match one.
    """
    # subprocess applies ``errors`` to the input as well. A script or a password
    # must arrive unchanged or not at all.
    stdin.encode("utf-8")
    completed = subprocess.run(
        list(command),
        input=stdin,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=timeout_seconds,
        check=False,
    )
    return SSHExecution(completed.returncode, completed.stdout, completed.stderr)
