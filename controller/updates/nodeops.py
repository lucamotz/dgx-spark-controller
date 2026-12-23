# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Remote primitives for system updates of the configured nodes.

All privileged work on a node goes through one root-owned helper,
``templates/dgx-spark-controller-update.sh``, installed at
:data:`HELPER_PATH`. A sudoers rule lets the node user run exactly its
``check``, ``download``, ``apply``, ``status`` and ``reboot`` subcommands
without a password. Every script here verifies the installed helper's
SHA-256 against the packaged copy before it calls ``sudo``, so an outdated
or modified helper is never run.

Only :meth:`SSHUpdateNodeOps.install_helper` needs the node user's sudo
password; it reaches ``sudo`` on the SSH session's stdin and is never written
anywhere.

Nodes need no Internet access: while a check, download or apply runs, the
controller forwards the node's ``127.0.0.1:18877`` to its own update relay
(:mod:`controller.updates.relay`) over an SSH reverse tunnel.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import re
import shlex
import subprocess
import time
from collections.abc import Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from importlib import resources
from typing import Protocol

from controller.resources import readable_lines
from controller.transport.script_output import UnreadableOutput, parse_fields
from controller.transport.ssh import (
    SSH_FAILED,
    SSHExecution,
    SSHExecutionError,
    SSHExecutor,
)
from controller.updates.node_reports import (
    RUN_MODES,
    NodeFacts,
    RunStatus,
    UpdateCheck,
    UpdateNodeError,
    parse_check,
    parse_facts,
    parse_run_status,
    reported_error_code,
)
from controller.updates.relay import RelaySession

HELPER_PATH = "/usr/local/sbin/dgx-spark-controller-update"
# Relative to the node user's home directory.
HELPER_STAGING_PATH = (
    ".local/share/dgx-spark-controller/update-helper/dgx-spark-controller-update"
)
RELAY_REMOTE_PORT = 18877
_SUDO_PASSWORD_MAX = 256
# How sudo 1.9 refuses a password or a user, in the C locale.
_SUDO_REFUSED_RE = re.compile(
    r"incorrect password attempt|is not in the sudoers file"
    r"|is not allowed to (?:run sudo|execute)|may not run sudo"
)
# What sudo adds after the reason when it rejects the account of a correct password.
_SUDO_CONSEQUENCE_RE = re.compile(
    r"sudo: (?:a password is required|no password was provided"
    r"|unable to change expired password)"
)


def helper_bytes() -> bytes:
    """The packaged node helper, byte for byte as it is installed."""
    return (
        resources.files("controller.updates")
        .joinpath("templates/dgx-spark-controller-update.sh")
        .read_bytes()
    )


def helper_sha256() -> str:
    return hashlib.sha256(helper_bytes()).hexdigest()


class RelayTunnels(Protocol):
    def close(self) -> None: ...


class UpdateNodeOps(Protocol):
    def facts(self, node_id: str) -> NodeFacts: ...

    def check(self, node_id: str) -> UpdateCheck: ...

    def start_run(self, node_id: str, mode: str) -> RunStatus: ...

    def run_status(self, node_id: str) -> RunStatus: ...

    def reboot(self, node_id: str, boot_id: str) -> None: ...

    def install_helper(self, node_id: str, password: str) -> None: ...

    def open_relay(
        self, node_ids: Sequence[str], relay: RelaySession
    ) -> RelayTunnels: ...


def relay_hosts(facts: Iterable[NodeFacts]) -> dict[str, str]:
    """Repository hosts the relay may serve, merged over nodes; https wins."""
    hosts: dict[str, str] = {}
    for node in facts:
        for host, scheme in node.source_hosts.items():
            if hosts.get(host) != "https":
                hosts[host] = scheme
    return hosts


def require_sudo_password(value: object) -> str:
    """Validate a one-time sudo password without ever echoing it."""
    if (
        not isinstance(value, str)
        or not value
        or len(value) > _SUDO_PASSWORD_MAX
        or any(char in value for char in "\n\r\0")
    ):
        raise ValueError("invalid sudo password")
    return value


def relay_tunnels(
    ops: UpdateNodeOps, node_ids: Sequence[str], relay: RelaySession
) -> AbstractContextManager[RelayTunnels]:
    """Hold reverse tunnels to the relay for the body's duration."""
    return contextlib.closing(ops.open_relay(node_ids, relay))


def _probe_script(expected_sha256: str, cluster_addresses: Iterable[str]) -> str:
    """The non-root probe; it calls sudo only for a helper with the right hash."""
    addresses = " ".join(shlex.quote(address) for address in cluster_addresses)
    return f"""set -u
helper={shlex.quote(HELPER_PATH)}
expected={shlex.quote(expected_sha256)}
printf 'BOOT_ID=%s\\n' "$(cat /proc/sys/kernel/random/boot_id)"
printf 'SYSTEM_STATE=%s\\n' "$(systemctl is-system-running 2>/dev/null)"
printf 'USER_MANAGER=%s\\n' "$(systemctl --user is-system-running 2>/dev/null)"
if jobs=$(systemctl list-jobs --no-legend 2>/dev/null); then
  printf 'BOOT_JOBS=%s\\n' "$(printf '%s\\n' "$jobs" \\
    | awk '$4 == "running" && $2 != "plymouth-quit-wait.service"' | wc -l)"
fi
if docker info --format '{{{{.ServerVersion}}}}' >/dev/null 2>&1; then
  echo DOCKER_READY=1
fi
if nvidia-smi -L >/dev/null 2>&1; then echo GPU_READY=1; fi
printf 'DRIVER=%s\\n' "$(nvidia-smi --query-gpu=driver_version \\
  --format=csv,noheader 2>/dev/null | head -n 1)"
printf 'KERNEL=%s\\n' "$(uname -r)"
printf 'OS_VERSION=%s\\n' "$(sed -n 's/^PRETTY_NAME=//p' /etc/os-release | tr -d '"')"
printf 'DGX_VERSION=%s\\n' "$(sed -n 's/^DGX_OTA_VERSION=//p' /etc/dgx-release \\
  2>/dev/null | tail -n 1 | tr -d '"')"
expected_links=0
present_links=0
for address in {addresses}; do
  expected_links=$((expected_links + 1))
  if ip -o -4 addr show 2>/dev/null | grep -Fq " $address/"; then
    present_links=$((present_links + 1))
  fi
done
printf 'LINKS_EXPECTED=%s\\nLINKS_PRESENT=%s\\n' "$expected_links" "$present_links"
printf 'SOURCES=%s\\n' "$(cat /etc/apt/sources.list /etc/apt/sources.list.d/*.list \\
  /etc/apt/sources.list.d/*.sources 2>/dev/null | grep -v '^[[:space:]]*#' \\
  | grep -oE 'https?://[A-Za-z0-9.-]+' | sort -u | tr '\\n' ' ')"
if [ -f "$helper" ] && [ ! -L "$helper" ]; then
  actual=$(sha256sum "$helper" | cut -d' ' -f1)
  printf 'HELPER_SHA256=%s\\n' "$actual"
  printf 'HELPER_OWNER=%s\\n' "$(stat -c '%U:%G:%a' "$helper")"
  if [ "$actual" = "$expected" ] && status=$(sudo -n "$helper" status 2>/dev/null); then
    echo SUDO_OK=1
    printf '%s\\n' "$status" | sed 's/^/RUN_/'
  fi
fi
"""


class _Tunnels:
    """Reverse tunnels that forward each node's relay port to the controller."""

    def __init__(self, processes: Sequence[subprocess.Popen[bytes]]) -> None:
        self._processes = processes

    def close(self) -> None:
        for process in self._processes:
            if process.stdin is not None:
                process.stdin.close()
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


class SSHUpdateNodeOps:
    """Execute the fixed update primitives over the configured SSH executor."""

    def __init__(
        self,
        executor: SSHExecutor,
        cluster_addresses: Mapping[str, Sequence[str]],
        *,
        expected_sha256: str | None = None,
    ) -> None:
        self._executor = executor
        self._addresses = {
            node_id: tuple(addresses)
            for node_id, addresses in cluster_addresses.items()
        }
        self._sha256 = expected_sha256 or helper_sha256()

    def facts(self, node_id: str) -> NodeFacts:
        script = _probe_script(self._sha256, self._addresses.get(node_id, ()))
        try:
            result = self._executor.run_script(node_id, script, timeout_seconds=30)
        except SSHExecutionError as error:
            return NodeFacts(node_id=node_id, reachable=False, message=str(error))
        if not result.ok and "BOOT_ID=" not in result.stdout:
            return NodeFacts(
                node_id=node_id,
                reachable=False,
                message=result.stderr.strip()[:300] or "probe failed",
            )
        if result.returncode == SSH_FAILED:
            return NodeFacts(
                node_id=node_id, reachable=False, message="the SSH connection was lost"
            )
        try:
            return parse_facts(node_id, result.stdout, self._sha256)
        except UnreadableOutput as error:
            return NodeFacts(node_id=node_id, reachable=False, message=str(error))

    def check(self, node_id: str) -> UpdateCheck:
        return parse_check(
            self._call_helper(node_id, "check", timeout_seconds=1500).stdout
        )

    def start_run(self, node_id: str, mode: str) -> RunStatus:
        if mode not in RUN_MODES:
            raise ValueError("invalid helper run mode")
        result = self._call_helper(node_id, mode, timeout_seconds=120)
        fields = parse_fields(result.stdout)
        if not result.ok or "STATE" not in fields:
            raise UpdateNodeError(
                reported_error_code(fields, "update_start_failed"),
                f"The update helper on {node_id} could not start its {mode} run.",
            )
        return parse_run_status(result.stdout)

    def run_status(self, node_id: str) -> RunStatus:
        result = self._call_helper(node_id, "status", timeout_seconds=30)
        if not result.ok:
            raise UpdateNodeError(
                reported_error_code(
                    parse_fields(result.stdout), "update_status_failed"
                ),
                f"The update helper on {node_id} did not report its state.",
            )
        return parse_run_status(result.stdout)

    def reboot(self, node_id: str, boot_id: str) -> None:
        """End the boot ``boot_id``; return once the node accepted that or did it.

        ``node_unreachable`` leaves open whether the node reboots. Asking again is
        safe: the node compares the boot id first, so a request that arrives late
        never ends the next boot, and the helper schedules only one reboot.
        """
        script = f"""boot=$(cat /proc/sys/kernel/random/boot_id)
if [ -n "$boot" ] && [ "$boot" != {shlex.quote(boot_id)} ]; then
  echo REBOOTED=1
  exit
fi
(
{self._helper_script("reboot")}) </dev/null && exit
printf 'SYSTEM_STATE=%s\n' "$(systemctl is-system-running 2>/dev/null)"
"""
        result = self._run_helper(node_id, script, timeout_seconds=60)
        fields = parse_fields(result.stdout)
        if "1" in {fields.get("REBOOTED"), fields.get("REBOOT_SCHEDULED")}:
            return
        # A node that is already shutting down cannot schedule a reboot, one in
        # another state may be about to, and the helper's own reasons pass.
        busy = fields.get("ERROR") in {"update-running", "systemd-unavailable"}
        up = fields.get("SYSTEM_STATE") in {"running", "degraded", "starting"}
        if busy or not up:
            raise UpdateNodeError(
                "node_unreachable",
                f"Node {node_id} is busy, shutting down or not running normally.",
            )
        raise UpdateNodeError(
            reported_error_code(fields, "reboot_failed"),
            f"Node {node_id} did not accept the reboot request.",
        )

    def install_helper(self, node_id: str, password: str) -> None:
        """Stage the packaged helper in the user's home, then install it with sudo."""
        require_sudo_password(password)
        payload = base64.b64encode(helper_bytes()).decode("ascii")
        stage = f"""set -eu
umask 077
target={shlex.quote(HELPER_STAGING_PATH)}
mkdir -p "$(dirname "$target")"
tmp=$(mktemp "$target.XXXXXX")
trap 'rm -f "$tmp"' EXIT
printf '%s' {shlex.quote(payload)} | base64 -d > "$tmp"
test "$(sha256sum "$tmp" | cut -d' ' -f1)" = {shlex.quote(self._sha256)}
mv -f "$tmp" "$target"
echo STAGED=1
"""
        try:
            staged = self._executor.run_script(node_id, stage, timeout_seconds=60)
            _require_connection(node_id, staged)
            if "STAGED=1" not in staged.stdout:
                raise UpdateNodeError(
                    "helper_stage_failed",
                    f"The update helper could not be copied to {node_id}.",
                )
            result = self._executor.run_argv(
                node_id,
                (
                    "/usr/bin/env",
                    "LC_ALL=C",
                    "/usr/bin/sudo",
                    "-S",
                    "-k",
                    "-p",
                    "",
                    "--",
                    "/bin/bash",
                    HELPER_STAGING_PATH,
                    "install",
                ),
                stdin=password + "\n",
                timeout_seconds=120,
            )
        except SSHExecutionError as error:
            raise UpdateNodeError("node_unreachable", str(error)) from None
        finally:
            with contextlib.suppress(SSHExecutionError):
                self._executor.run_script(
                    node_id,
                    f"rm -f -- {shlex.quote(HELPER_STAGING_PATH)}\n",
                    timeout_seconds=30,
                )
        _require_installed(node_id, result, self._sha256, password)

    def open_relay(self, node_ids: Sequence[str], relay: RelaySession) -> RelayTunnels:
        processes: list[subprocess.Popen[bytes]] = []
        try:
            for node_id in node_ids:
                processes.append(
                    subprocess.Popen(  # noqa: S603 - fixed argv from configuration
                        list(
                            self._executor.reverse_tunnel_command(
                                node_id, RELAY_REMOTE_PORT, relay.port
                            )
                        ),
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                )
            for node_id, process in zip(node_ids, processes, strict=True):
                self._await_relay(node_id, process, relay.token)
        except BaseException:
            _Tunnels(processes).close()
            raise
        return _Tunnels(processes)

    def _await_relay(
        self, node_id: str, process: subprocess.Popen[bytes], token: str
    ) -> None:
        """Prove the node's forwarded port reaches this relay session."""
        probe = (
            "curl -fsS --connect-timeout 3 --max-time 5 "
            f"--proxy http://127.0.0.1:{RELAY_REMOTE_PORT} "
            "http://dgx-spark-controller.invalid/token\n"
        )
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise UpdateNodeError(
                    "relay_tunnel_failed",
                    f"The update relay tunnel to {node_id} closed. Port "
                    f"{RELAY_REMOTE_PORT} may be in use on the node.",
                )
            with contextlib.suppress(SSHExecutionError):
                result = self._executor.run_script(node_id, probe, timeout_seconds=15)
                if result.ok and result.stdout.strip() == token:
                    return
            time.sleep(1)
        raise UpdateNodeError(
            "relay_tunnel_failed",
            f"Node {node_id} could not reach the controller's update relay. "
            f"Another program may hold port {RELAY_REMOTE_PORT} there.",
        )

    def _call_helper(
        self, node_id: str, subcommand: str, *, timeout_seconds: float
    ) -> SSHExecution:
        return self._run_helper(
            node_id, self._helper_script(subcommand), timeout_seconds=timeout_seconds
        )

    def _helper_script(self, subcommand: str) -> str:
        """Call the helper, but only the packaged version."""
        return f"""set -u
helper={shlex.quote(HELPER_PATH)}
actual=$(sha256sum "$helper" 2>/dev/null | cut -d' ' -f1)
if [ "$actual" != {shlex.quote(self._sha256)} ]; then
  echo ERROR=helper-mismatch
  exit 3
fi
exec sudo -n "$helper" {shlex.quote(subcommand)}
"""

    def _run_helper(
        self, node_id: str, script: str, *, timeout_seconds: float
    ) -> SSHExecution:
        try:
            result = self._executor.run_script(
                node_id, script, timeout_seconds=timeout_seconds
            )
        except SSHExecutionError as error:
            raise UpdateNodeError("node_unreachable", str(error)) from None
        # A reboot that the helper accepted can cut the connection.
        accepted = parse_fields(result.stdout).get("REBOOT_SCHEDULED") == "1"
        if result.returncode == SSH_FAILED and not accepted:
            raise UpdateNodeError(
                "node_unreachable",
                f"The SSH connection to {node_id} failed before the update helper "
                "answered.",
            )
        return result


def _require_installed(
    node_id: str, result: SSHExecution, expected_sha256: str, password: str
) -> None:
    fields = parse_fields(result.stdout)
    if result.ok and fields.get("INSTALLED") == "1":
        if fields.get("SHA256") != expected_sha256:
            # The staged copy changed between staging and install. The hash
            # gate keeps the controller from ever running it.
            raise UpdateNodeError(
                "helper_mismatch",
                f"The helper installed on {node_id} is not the packaged one.",
            )
        return
    if "ERROR" in fields:
        raise UpdateNodeError(
            reported_error_code(fields, "helper_install_failed"),
            f"The update helper on {node_id} reported {fields['ERROR'][:40]!r}.",
        )
    _require_connection(node_id, result)
    if _SUDO_REFUSED_RE.search(result.stderr):
        raise UpdateNodeError(
            "sudo_authentication_failed",
            f"sudo on {node_id} did not accept the password, or the node user "
            "may not use sudo.",
        )
    reason = _failure_reason(result.stderr, password)
    raise UpdateNodeError(
        "helper_install_failed",
        f"The update helper could not be installed on {node_id}: {reason}"
        if reason
        else f"The update helper could not be installed on {node_id}, and the node "
        "gave no readable reason.",
    )


def _failure_reason(stderr: str, password: str) -> str:
    """The line that names an error of sudo or of a command in the helper, or ""."""
    lines = [line for line in stderr.split("\n") if line.strip()]
    if lines and lines[-1].startswith("sudo: "):
        lines = [
            line
            for line in lines
            if line.startswith("sudo: ") and not _SUDO_CONSEQUENCE_RE.match(line)
        ] or lines
    # A node can echo its input, which is the password.
    shown = [line.replace(password, "[redacted]") for line in lines[-1:]]
    return "".join(readable_lines(shown))


def _require_connection(node_id: str, result: SSHExecution) -> None:
    if result.returncode == SSH_FAILED:
        raise UpdateNodeError(
            "node_unreachable",
            f"The SSH connection to {node_id} failed during the installation. "
            "Check that the node is reachable, then install the helper again.",
        )


@dataclass
class FakeUpdateNode:
    """One simulated node for :class:`FakeUpdateNodeOps`."""

    helper: str = "missing"
    boot_id: str = "00000000-0000-4000-8000-000000000001"
    packages: int = 12
    firmware: int = 1
    reboot_required: bool = False
    kernel: str = "6.17.0-1000-nvidia"
    driver: str = "580.0"
    run: RunStatus = field(default_factory=RunStatus)
    run_polls: int = 0
    rebooting_polls: int = 0
    fail_step: dict[str, str] = field(default_factory=dict)


class FakeUpdateNodeOps:
    """Deterministic in-memory update simulation for fake mode and tests.

    A run finishes after ``polls_per_run`` status reads; a reboot changes the
    boot id at once and leaves the node unreachable for ``reboot_polls`` fact
    reads. Tests set ``nodes[...].fail_step[mode]`` to fail a run at that step
    and ``password`` to the accepted sudo password.
    """

    def __init__(
        self,
        node_ids: Sequence[str],
        *,
        helper: str = "missing",
        polls_per_run: int = 1,
        reboot_polls: int = 0,
        password: str | None = None,
    ) -> None:
        self.nodes = {node_id: FakeUpdateNode(helper=helper) for node_id in node_ids}
        self.polls_per_run = max(1, polls_per_run)
        self.reboot_polls = max(0, reboot_polls)
        self.password = password
        self.calls: list[tuple[str, str]] = []
        self.relay_open = False

    def facts(self, node_id: str) -> NodeFacts:
        node = self.nodes[node_id]
        if node.rebooting_polls > 0:
            node.rebooting_polls -= 1
            return NodeFacts(node_id=node_id, reachable=False, message="rebooting")
        return NodeFacts(
            node_id=node_id,
            reachable=True,
            helper=node.helper,
            boot_id=node.boot_id,
            system_state="running",
            user_manager="running",
            docker_ready=True,
            gpu_ready=True,
            kernel=node.kernel,
            driver=node.driver,
            os_version="Ubuntu 24.04.5 LTS",
            dgx_version="7.5.0",
            source_hosts={"ports.ubuntu.com": "http"},
            run=node.run if node.helper == "ready" else None,
        )

    def check(self, node_id: str) -> UpdateCheck:
        node = self._call_helper(node_id, "check")
        if not self.relay_open:
            raise UpdateNodeError("relay_unreachable", "relay is not open")
        return UpdateCheck(node.packages, node.firmware, node.reboot_required)

    def start_run(self, node_id: str, mode: str) -> RunStatus:
        if mode not in RUN_MODES:
            raise ValueError("invalid helper run mode")
        node = self._call_helper(node_id, mode)
        if not self.relay_open:
            raise UpdateNodeError("relay_unreachable", "relay is not open")
        node.run = RunStatus(state="running", mode=mode, step="apt-update")
        node.run_polls = 0
        return node.run

    def run_status(self, node_id: str) -> RunStatus:
        node = self._call_helper(node_id, "status")
        if node.run.state == "running":
            node.run_polls += 1
            if node.run_polls >= self.polls_per_run:
                failed = node.fail_step.get(node.run.mode, "")
                applied = node.run.mode == "apply" and not failed
                node.run = replace(
                    node.run,
                    state="failed" if failed else "succeeded",
                    step=failed or "complete",
                    failed_step=failed,
                    boot_id=node.boot_id,
                    packages=node.packages,
                    firmware=node.firmware,
                    reboot_required=applied
                    and bool(node.packages or node.firmware or node.reboot_required),
                    log_tail=(
                        "E: Unable to fetch some archives, maybe run "
                        "apt-get update or try with --fix-missing?",
                        "E: simulated failure",
                    )
                    if failed
                    else (),
                )
                if applied:
                    node.packages = node.firmware = 0
                    node.reboot_required = False
        return node.run

    def reboot(self, node_id: str, boot_id: str) -> None:
        if self.nodes[node_id].boot_id != boot_id:
            return
        node = self._call_helper(node_id, "reboot")
        node.boot_id = _next_boot_id(node.boot_id)
        node.kernel = node.kernel.replace("1000", "1001")
        node.rebooting_polls = self.reboot_polls

    def install_helper(self, node_id: str, password: str) -> None:
        require_sudo_password(password)
        node = self.nodes[node_id]
        self.calls.append((node_id, "install"))
        if self.password is not None and password != self.password:
            raise UpdateNodeError("sudo_authentication_failed", "wrong password")
        node.helper = "ready"

    def open_relay(self, node_ids: Sequence[str], relay: RelaySession) -> RelayTunnels:
        self.relay_open = True
        return _FakeTunnels(self)

    def _call_helper(self, node_id: str, call: str) -> FakeUpdateNode:
        node = self.nodes[node_id]
        self.calls.append((node_id, call))
        if node.helper != "ready":
            raise UpdateNodeError("helper_mismatch", "helper not installed")
        return node


class _FakeTunnels:
    def __init__(self, ops: FakeUpdateNodeOps) -> None:
        self._ops = ops

    def close(self) -> None:
        self._ops.relay_open = False


def _next_boot_id(boot_id: str) -> str:
    return boot_id[:-12] + f"{(int(boot_id[-12:], 16) + 1) % 16**12:012x}"
