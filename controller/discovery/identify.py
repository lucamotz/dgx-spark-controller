# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Authenticated, read-only identification of a candidate DGX Spark node.

One fixed probe script runs over SSH after the operator confirmed the node's host
key and selected a local key. It only reads system facts; it never installs, starts
or changes anything. Authentication is key-only (``BatchMode=yes``), so a password
never passes through the controller.
"""

from __future__ import annotations

import ipaddress
import json
import re
import subprocess
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

from controller.discovery.commands import Runner, run_captured
from controller.discovery.network import DiscoveryError
from controller.domain import DEFAULT_SSH_PORT
from controller.transport.script_output import decode_b64, parse_fields
from controller.transport.ssh import batch_options

PROBE_TIMEOUT_SECONDS = 25.0
LINK_CHECK_TIMEOUT_SECONDS = 30.0
MAX_LINK_CHECK_PEERS = 256

PROBE_SCRIPT = r"""set -u
emit() { printf '%s=%s\n' "$1" "$(printf '%s' "$2" | base64 -w0)"; }
emit HOSTNAME "$(hostname 2>/dev/null)"
emit OS_PRETTY "$( (. /etc/os-release 2>/dev/null && printf '%s' "${PRETTY_NAME:-}") )"
emit KERNEL "$(uname -r 2>/dev/null)"
emit ARCH "$(uname -m 2>/dev/null)"
emit DGX_RELEASE "$(head -c 2048 /etc/dgx-release 2>/dev/null)"
emit PRODUCT_NAME "$(cat /sys/class/dmi/id/product_name 2>/dev/null)"
emit SYS_VENDOR "$(cat /sys/class/dmi/id/sys_vendor 2>/dev/null)"
emit GPU "$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader \
  2>/dev/null | head -4)"
emit CUDA "$(nvidia-smi 2>/dev/null | grep -o 'CUDA Version: [0-9.]*' | head -1)"
emit MEM_TOTAL "$(awk '/^MemTotal:/ {print $2 * 1024}' /proc/meminfo 2>/dev/null)"
emit HOME_DIR "$HOME"
emit USER_NAME "$(id -un 2>/dev/null)"
emit DISK_FREE "$(df -B1 --output=avail "$HOME" 2>/dev/null | tail -1 | tr -d ' ')"
emit DOCKER_VERSION "$(docker version --format '{{.Server.Version}}' 2>/dev/null)"
emit DOCKER_RUNTIMES "$(docker info --format '{{json .Runtimes}}' 2>/dev/null)"
CDI_JSON="$(docker info --format '{{json .DiscoveredDevices}}' 2>/dev/null)"
emit DOCKER_CDI_JSON "$CDI_JSON"
case "$CDI_JSON" in
  \[*) ;;
  *) emit DOCKER_CDI_TEXT "$(docker info 2>/dev/null | grep -E '^[[:space:]]*cdi: ' \
       | head -32)" ;;
esac
emit SYSTEMD_USER "$(systemctl --user is-system-running 2>/dev/null)"
emit LINGER "$(loginctl show-user "$(id -un)" -p Linger --value 2>/dev/null)"
emit IP_JSON "$(ip -j -4 addr show 2>/dev/null)"
emit RDMA "$(ls /sys/class/infiniband 2>/dev/null | tr '\n' ' ')"
emit NET_DRIVERS "$(for d in /sys/class/net/*; do n=${d##*/}; \
  drv=$(readlink -f "$d/device/driver" 2>/dev/null); \
  sp=$(cat "$d/speed" 2>/dev/null); \
  printf '%s %s %s\n' "$n" "${drv##*/}" "${sp:--1}"; done)"
emit MODELS_DIR "$(test -d "$HOME/models" && printf yes)"
emit HF_TOKEN_PRESENT "$(test -r "$HOME/.cache/huggingface/token" && printf yes)"
"""

# A CDI device name as Docker lists it, e.g. ``nvidia.com/gpu=all``.
_CDI_GPU_RE = re.compile(r"nvidia\.com/gpu=[A-Za-z0-9._:-]{1,80}")
_INTERFACE_NAME_RE = re.compile(r"[A-Za-z0-9._@-]{1,32}")

# NVIDIA's own system, the ASUS Ascent GX10, and any OEM system named after GB10.
_SPARK_PRODUCT_RE = re.compile(r"dgx\s*spark|ascent\s*gx10|gb10", re.IGNORECASE)


@dataclass(frozen=True)
class SSHTarget:
    """Explicit connection facts chosen by the operator in the wizard."""

    host: str
    user: str
    key_path: str
    port: int = DEFAULT_SSH_PORT

    def __post_init__(self) -> None:
        if not 1 <= self.port <= 65535:
            raise ValueError("SSH port must be between 1 and 65535")


@dataclass(frozen=True)
class NetworkInterface:
    name: str
    driver: str
    speed_mbps: int | None
    addresses: tuple[str, ...]  # CIDR strings

    @property
    def is_connectx(self) -> bool:
        return self.driver.startswith("mlx5")


@dataclass(frozen=True)
class NodeIdentity:
    """Facts from one authenticated probe; ``ok`` is False when SSH failed."""

    host: str
    user: str
    ok: bool
    error_code: str | None = None
    message: str = ""
    hostname: str = ""
    os_pretty: str = ""
    kernel: str = ""
    arch: str = ""
    dgx_release: str = ""
    product_name: str = ""
    sys_vendor: str = ""
    gpus: tuple[str, ...] = ()
    gpu_driver: str = ""
    cuda_version: str = ""
    memory_total_bytes: int | None = None
    home_dir: str = ""
    disk_free_bytes: int | None = None
    docker_version: str = ""
    nvidia_runtime: bool = False
    # How Docker exposes the GPU: "runtime" (nvidia runtime), "cdi" (a
    # discovered nvidia.com/gpu CDI device, Docker 28+), or None.
    gpu_container_support: str | None = None
    systemd_user_state: str = ""
    linger: bool | None = None
    interfaces: tuple[NetworkInterface, ...] = ()
    rdma_devices: tuple[str, ...] = ()
    models_dir_exists: bool = False
    hf_token_present: bool = False
    is_dgx_spark: bool = False
    spark_evidence: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    cluster_addresses: tuple[str, ...] = ()

    @classmethod
    def failed(cls, target: SSHTarget, code: str, message: str) -> NodeIdentity:
        return cls(target.host, target.user, False, code, message)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["interfaces"] = [
            {**asdict(interface), "is_connectx": interface.is_connectx}
            for interface in self.interfaces
        ]
        return value


def ssh_argv(target: SSHTarget, known_hosts_options: Sequence[str]) -> list[str]:
    """Return the probe's argv; the caller validated host, user and key."""
    return [
        "ssh",
        *batch_options(8),
        "-o",
        "IdentitiesOnly=yes",
        *known_hosts_options,
        "-i",
        target.key_path,
        "-p",
        str(target.port),
        "-l",
        target.user,
        "--",
        target.host,
        "bash -s",
    ]


def classify_ssh_failure(returncode: int, stderr: str) -> tuple[str, str]:
    """Map an OpenSSH failure to a stable code and an operator-facing message."""
    lowered = stderr.lower()
    if "remote host identification has changed" in lowered:
        return (
            "host_key_changed",
            "The node's SSH host key changed since it was trusted. Verify the node "
            "before continuing.",
        )
    if (
        "host key verification failed" in lowered
        or "no ed25519 host key is known" in lowered
        or "host key is not known" in lowered
    ):
        return (
            "host_key_untrusted",
            "The node's SSH host key has not been confirmed yet.",
        )
    if "permission denied" in lowered:
        return (
            "auth_failed",
            "The node rejected this SSH key. Authorise the key on the node first.",
        )
    if (
        "could not resolve hostname" in lowered
        or "name or service not known" in lowered
    ):
        return "host_unresolvable", "The host name could not be resolved."
    if "connection refused" in lowered:
        return "ssh_refused", "SSH is not accepting connections on this host and port."
    if (
        "timed out" in lowered
        or "no route to host" in lowered
        or "network is unreachable" in lowered
    ):
        return "unreachable", "The node did not answer on the network."
    if "identity file" in lowered and "not accessible" in lowered:
        return "ssh_key_not_found", "The selected SSH key file is not accessible."
    if returncode == 255:
        return "ssh_failed", "SSH could not establish a session."
    return "probe_failed", "The read-only probe did not complete."


def probe_identity(
    target: SSHTarget,
    *,
    known_hosts_options: Sequence[str],
    runner: Runner = subprocess.run,
) -> NodeIdentity:
    """Run the fixed read-only probe and interpret its output."""
    try:
        completed = run_captured(
            runner,
            ssh_argv(target, known_hosts_options),
            timeout=PROBE_TIMEOUT_SECONDS,
            input=PROBE_SCRIPT,
        )
    except FileNotFoundError:
        return NodeIdentity.failed(
            target, "ssh_missing", "The local OpenSSH client is not installed."
        )
    except subprocess.TimeoutExpired:
        return NodeIdentity.failed(
            target, "unreachable", "The read-only probe timed out."
        )
    if completed.returncode != 0 and "HOSTNAME=" not in completed.stdout:
        code, message = classify_ssh_failure(completed.returncode, completed.stderr)
        return NodeIdentity.failed(target, code, message)
    return interpret_probe(target, completed.stdout)


def _clean(value: str, limit: int = 200) -> str:
    """Return the printable characters of untrusted text, at most ``limit``."""
    return "".join(char for char in value if char.isprintable()).strip()[:limit]


def _int_or_none(value: str) -> int | None:
    value = value.strip()
    return int(value) if value.isdigit() else None


def _has_nvidia_runtime(runtimes_json: str) -> bool:
    try:
        runtimes = json.loads(runtimes_json or "null")
    except json.JSONDecodeError:
        return False
    return isinstance(runtimes, dict) and any(
        name.startswith("nvidia") for name in runtimes
    )


def _cdi_gpu_devices(devices_json: str, devices_text: str) -> tuple[str, ...]:
    """Return the NVIDIA GPU devices Docker discovered through CDI.

    Docker 28+ reports ``DiscoveredDevices`` as JSON
    (``[{"Source": "cdi", "ID": "nvidia.com/gpu=all"}]``); the probe falls back
    to the ``cdi: nvidia.com/gpu=all`` lines of plain ``docker info``.
    """
    try:
        rows = json.loads(devices_json) if devices_json.strip() else None
    except json.JSONDecodeError:
        rows = None
    if isinstance(rows, list):
        names = [
            str(row.get("ID", ""))
            for row in rows
            if isinstance(row, dict) and str(row.get("Source", "")).lower() == "cdi"
        ]
    else:
        entries = (line.strip().partition(":") for line in devices_text.splitlines())
        names = [
            name.strip()
            for source, separator, name in entries
            if separator and source == "cdi"
        ]
    return tuple(name for name in names[:32] if _CDI_GPU_RE.fullmatch(name))


def _gpus(nvidia_smi_csv: str) -> tuple[tuple[str, ...], str]:
    """Return the GPU names and the first GPU's driver version."""
    rows = [line.split(",") for line in nvidia_smi_csv.splitlines() if line.strip()]
    driver = _clean(rows[0][1]) if rows and len(rows[0]) > 1 else ""
    return tuple(_clean(row[0]) for row in rows), driver


def _drivers_and_speeds(net_drivers: str) -> dict[str, tuple[str, int | None]]:
    """Map interface names to the driver and speed on their ``NET_DRIVERS`` line."""
    drivers: dict[str, tuple[str, int | None]] = {}
    for line in net_drivers.splitlines():
        parts = line.split()
        if len(parts) >= 2 and _INTERFACE_NAME_RE.fullmatch(parts[0]):
            speed = _int_or_none(parts[2]) if len(parts) > 2 else None
            drivers[parts[0]] = (_clean(parts[1], 40), speed)
    return drivers


def _ipv4_cidrs(addr_info: Iterable[Any]) -> tuple[str, ...]:
    """Return the valid IPv4 addresses of one ``ip -j`` interface as CIDR strings."""
    cidrs: list[str] = []
    for info in addr_info:
        if not isinstance(info, dict) or info.get("family", "inet") != "inet":
            continue
        local, prefix = info.get("local"), info.get("prefixlen")
        try:
            ipaddress.IPv4Address(local)
        except (TypeError, ValueError):
            continue
        if isinstance(prefix, int) and 0 <= prefix <= 32:
            cidrs.append(f"{local}/{prefix}")
    return tuple(cidrs)


def _interfaces(ip_json: str, net_drivers: str) -> tuple[NetworkInterface, ...]:
    """Return the non-loopback interfaces, also those without an address."""
    try:
        rows = json.loads(ip_json or "[]")
    except json.JSONDecodeError:
        return ()
    drivers = _drivers_and_speeds(net_drivers)
    interfaces: list[NetworkInterface] = []
    for row in rows if isinstance(rows, list) else []:
        name = row.get("ifname") if isinstance(row, dict) else None
        if (
            not isinstance(name, str)
            or name == "lo"
            or not _INTERFACE_NAME_RE.fullmatch(name)
        ):
            continue
        driver, speed = drivers.get(name, ("", None))
        addresses = _ipv4_cidrs(row.get("addr_info") or [])
        interfaces.append(NetworkInterface(name, driver, speed, addresses))
    return tuple(interfaces)


def _cluster_addresses(
    interfaces: Sequence[NetworkInterface], management: str
) -> tuple[str, ...]:
    """Return the ConnectX IPv4 addresses other than management and link-local."""
    addresses = {
        cidr.split("/")[0]
        for interface in interfaces
        if interface.is_connectx
        for cidr in interface.addresses
        if not cidr.startswith("169.254.")
    }
    return tuple(
        sorted(
            addresses - {management},
            key=lambda address: tuple(int(part) for part in address.split(".")),
        )
    )


def _recognize_spark(
    gpus: Sequence[str], product: str, dgx_release: str, arch: str
) -> tuple[bool, tuple[str, ...]]:
    """Return whether the host is a DGX Spark or an OEM version, and the evidence."""
    gb10_gpu = any("GB10" in gpu.upper() for gpu in gpus)
    spark_product = bool(_SPARK_PRODUCT_RE.search(product))
    evidence: list[str] = []
    if gb10_gpu:
        evidence.append("GPU reports NVIDIA GB10")
    if spark_product:
        evidence.append(f"system product is {product!r}")
    if dgx_release:
        evidence.append("DGX OS release file present")
    if arch == "aarch64":
        evidence.append("aarch64 (Grace CPU)")
    return arch == "aarch64" and (gb10_gpu or spark_product), tuple(evidence)


def _onboarding_warnings(identity: NodeIdentity) -> tuple[str, ...]:
    """Say what keeps the controller from serving models on this node."""
    warnings: list[str] = []
    if not identity.docker_version:
        warnings.append(
            "Docker is not usable by this user (install Docker or add the user to the "
            "'docker' group)."
        )
    elif identity.gpu_container_support is None:
        warnings.append(
            "Docker reports neither the NVIDIA runtime nor an NVIDIA CDI device; "
            "GPU containers need the NVIDIA Container Toolkit."
        )
    if identity.linger is False:
        warnings.append(
            "systemd lingering is off: controller-started units stop when the last SSH "
            "session ends. "
            f"Run `sudo loginctl enable-linger {identity.user}` on the node."
        )
    if identity.systemd_user_state not in {"running", "degraded"}:
        warnings.append("The systemd user manager is not available over SSH.")
    if not identity.gpus:
        warnings.append("nvidia-smi reported no GPU.")
    if not identity.is_dgx_spark:
        warnings.append(
            "This host does not look like a DGX Spark (GB10); continue only if you "
            "know it is compatible."
        )
    return tuple(warnings)


def interpret_probe(target: SSHTarget, stdout: str) -> NodeIdentity:
    """Turn the ``KEY=<base64>`` output of ``PROBE_SCRIPT`` into node facts."""
    facts = defaultdict(
        str, {key: decode_b64(value) for key, value in parse_fields(stdout).items()}
    )
    gpus, gpu_driver = _gpus(facts["GPU"])
    product = _clean(facts["PRODUCT_NAME"])
    dgx_release = _clean(facts["DGX_RELEASE"], 400)
    arch = _clean(facts["ARCH"], 32)
    is_spark, spark_evidence = _recognize_spark(gpus, product, dgx_release, arch)
    nvidia_runtime = _has_nvidia_runtime(facts["DOCKER_RUNTIMES"])
    cdi_gpus = _cdi_gpu_devices(facts["DOCKER_CDI_JSON"], facts["DOCKER_CDI_TEXT"])
    interfaces = _interfaces(facts["IP_JSON"], facts["NET_DRIVERS"])
    identity = NodeIdentity(
        host=target.host,
        user=target.user,
        ok=True,
        hostname=_clean(facts["HOSTNAME"], 64),
        os_pretty=_clean(facts["OS_PRETTY"]),
        kernel=_clean(facts["KERNEL"], 80),
        arch=arch,
        dgx_release=dgx_release,
        product_name=product,
        sys_vendor=_clean(facts["SYS_VENDOR"]),
        gpus=gpus,
        gpu_driver=gpu_driver,
        cuda_version=_clean(facts["CUDA"].replace("CUDA Version:", "")),
        memory_total_bytes=_int_or_none(facts["MEM_TOTAL"]),
        home_dir=_clean(facts["HOME_DIR"]),
        disk_free_bytes=_int_or_none(facts["DISK_FREE"]),
        docker_version=_clean(facts["DOCKER_VERSION"], 40),
        nvidia_runtime=nvidia_runtime,
        gpu_container_support=(
            "runtime" if nvidia_runtime else "cdi" if cdi_gpus else None
        ),
        systemd_user_state=_clean(facts["SYSTEMD_USER"], 32),
        linger={"yes": True, "no": False}.get(_clean(facts["LINGER"], 8).lower()),
        interfaces=interfaces,
        rdma_devices=tuple(_clean(item, 32) for item in facts["RDMA"].split()),
        models_dir_exists=facts["MODELS_DIR"] == "yes",
        hf_token_present=facts["HF_TOKEN_PRESENT"] == "yes",
        is_dgx_spark=is_spark,
        spark_evidence=spark_evidence,
        cluster_addresses=_cluster_addresses(interfaces, target.host),
    )
    return replace(identity, warnings=_onboarding_warnings(identity))


# All pings run at once, so the number of peers does not matter for the timeout. Each
# result is one short write, which cannot mix with another. A ping ends by itself after
# two seconds, so nothing keeps running on the node when the SSH session is lost.
LINK_SCRIPT_TEMPLATE = """set -u
for peer in {peers}; do
  if ping -c 2 -W 1 "$peer" >/dev/null 2>&1; then
    printf 'LINK %s ok\\n' "$peer"
  else
    printf 'LINK %s failed\\n' "$peer"
  fi &
done
wait
"""


def check_cluster_links(
    target: SSHTarget,
    peers: Sequence[str],
    *,
    known_hosts_options: Sequence[str],
    runner: Runner = subprocess.run,
) -> dict[str, bool]:
    """Ping peer cluster addresses from ``target``; a failed check reads as no link.

    The peers are what other nodes reported. The limit keeps a faulty one from making
    ``target`` start thousands of processes, possibly while it serves a model.
    """
    if len(peers) > MAX_LINK_CHECK_PEERS:
        raise DiscoveryError(
            "too_many_cluster_addresses",
            f"The other nodes report {len(peers)} cluster addresses, but one check "
            f"takes at most {MAX_LINK_CHECK_PEERS}.",
            "Correct the network settings of the node that reports too many, then "
            "identify it again.",
        )
    addresses = [str(ipaddress.IPv4Address(peer)) for peer in peers]
    if not addresses:
        return {}
    results = dict.fromkeys(addresses, False)
    try:
        completed = run_captured(
            runner,
            ssh_argv(target, known_hosts_options),
            timeout=LINK_CHECK_TIMEOUT_SECONDS,
            input=LINK_SCRIPT_TEMPLATE.format(peers=" ".join(addresses)),
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return results
    for line in completed.stdout.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "LINK" and parts[1] in results:
            results[parts[1]] = parts[2] == "ok"
    return results
