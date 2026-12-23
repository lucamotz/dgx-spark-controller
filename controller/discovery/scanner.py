# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

r"""Bounded, read-only LAN probing that ranks likely DGX Spark nodes.

Safety boundary: every target is re-validated with
``network.validate_scan_target`` and a scan covers at most ``MAX_TOTAL_HOSTS``
addresses. Probes are plain TCP connects, one SSH banner read (no key exchange,
nothing written), reverse DNS, and an unauthenticated ``GET /v1/models`` on the
inference ports of hosts that already answered on port 22. Every probe has a hard
deadline and a byte cap. Whatever a remote host returns is untrusted text: it is
stripped of control characters and truncated before it reaches a ``Candidate``.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import re
import resource
import socket
import threading
import time
import unicodedata
from collections.abc import Callable, Collection, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit

from controller.discovery import mdns
from controller.discovery.network import (
    MAX_SCAN_HOSTS,
    DiscoveryError,
    validate_scan_target,
)

SSH_PORT = 22
MODEL_PORTS = (8000, 8888, 11434)  # usual vLLM, llama.cpp and Ollama ports
MAX_TOTAL_HOSTS = MAX_SCAN_HOSTS * 4
MAX_WORKERS = 256
MAX_CONNECT_TIMEOUT_SECONDS = 5.0
BANNER_TIMEOUT_SECONDS = 1.0
BANNER_MAX_BYTES = 256
BANNER_MAX_CHARS = 255
REVERSE_DNS_TIMEOUT_SECONDS = 1.0
REVERSE_DNS_WORKERS = 16
HTTP_TIMEOUT_SECONDS = 1.5
HTTP_MAX_BODY_BYTES = 64 * 1024
HTTP_MAX_HEADER_BYTES = 8 * 1024
MDNS_WAIT_SECONDS = 3.0
MAX_REASON_TEXT = 120
MAX_MODEL_ID_CHARS = 200
MAX_MODELS_PER_PORT = 32
MAX_HOSTNAME_CHARS = 253
_RESERVED_DESCRIPTORS = 64

CONFIDENCE_HIGH = "high"
CONFIDENCE_MEDIUM = "medium"
CONFIDENCE_LOW = "low"

_STRONG = 2
_GENERIC = 1
# (strength, case-insensitive pattern, reason), strongest first.
_HOSTNAME_PATTERNS = (
    (
        _STRONG,
        r"^spark-[0-9a-f]{4}\b",
        "the DGX Spark factory hostname pattern 'spark-xxxx'",
    ),
    (_STRONG, r"^gx10-", "the ASUS Ascent GX10 hostname pattern 'gx10-'"),
    (_STRONG, r"gb10", "the NVIDIA GB10 platform name"),
    (_STRONG, r"ascent", "the ASUS Ascent product name"),
    (_STRONG, r"promax", "the Dell Pro Max (GB10) product name"),
    (_GENERIC, r"dgx", "the generic name 'dgx'"),
    (_GENERIC, r"spark", "the generic name 'spark'"),
)
_STATUS_LINE_RE = re.compile(rb"HTTP/1\.[01] (\d{3})(?: [^\r\n]*)?")

ConnectFn = Callable[[str, int, float], bool]
BannerFn = Callable[[str, int, float], str | bytes | None]
ReverseDnsFn = Callable[[str], str | None]
HttpGetJsonFn = Callable[[str, float], Any]
MdnsBrowseFn = Callable[[], list[mdns.MdnsService]]
ProgressFn = Callable[[int, int], None]


@dataclass(frozen=True)
class Candidate:
    """One host that answered on TCP port 22, with sanitized evidence."""

    address: str
    hostname: str | None
    ssh_open: bool
    ssh_banner: str | None
    open_ports: tuple[int, ...]
    served_models: tuple[str, ...]
    likely_spark: bool
    confidence: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in asdict(self).items()
        }


def _strip_control_characters(value: str) -> str:
    kept = (char for char in value if not unicodedata.category(char).startswith("C"))
    return "".join(kept).strip()


def safe_text(value: str, limit: int = MAX_REASON_TEXT) -> str:
    """Strip control characters from untrusted text; mark a truncation with ``...``."""
    cleaned = _strip_control_characters(value)
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 3] + "..."


def sanitize_banner(raw: str | bytes | None) -> str | None:
    """Return the SSH identification line as printable ASCII.

    RFC 4253 lets a server send other lines before ``SSH-``; without an ``SSH-``
    line the first non-empty line is used.
    """
    if raw is None:
        return None
    text = raw.decode("latin-1") if isinstance(raw, bytes) else raw
    lines = [line.strip("\r") for line in text[: BANNER_MAX_BYTES * 4].split("\n")]
    chosen = next((line for line in lines if line.startswith("SSH-")), None)
    if chosen is None:
        chosen = next((line for line in lines if line.strip()), "")
    printable = "".join(char for char in chosen if 0x20 <= ord(char) < 0x7F)
    return printable.strip()[:BANNER_MAX_CHARS] or None


def _clean_hostnames(values: Iterable[str]) -> list[str]:
    """Return the plausible names without trailing dots, once each ignoring case."""
    names: dict[str, str] = {}
    for value in values:
        cleaned = _strip_control_characters(value.strip().rstrip("."))
        if cleaned and len(cleaned) <= MAX_HOSTNAME_CHARS:
            names.setdefault(cleaned.lower(), cleaned)
    return list(names.values())


def _clean_model_ids(values: Iterable[object]) -> tuple[str, ...]:
    cleaned = (safe_text(v, MAX_MODEL_ID_CHARS) for v in values if isinstance(v, str))
    return tuple(dict.fromkeys(model_id for model_id in cleaned if model_id))


def _match_hostname(name: str) -> tuple[int, str] | None:
    """Return the strength and the reason of the strongest matching pattern."""
    for strength, pattern, reason in _HOSTNAME_PATTERNS:
        if re.search(pattern, name, re.IGNORECASE):
            return strength, reason
    return None


def _confidence(ssh_open: bool, hostname_strength: int, ubuntu_with_model: bool) -> str:
    """Rate a host; onboarding needs SSH, so nothing counts without it."""
    if ssh_open and hostname_strength == _STRONG:
        return CONFIDENCE_HIGH
    if ssh_open and (hostname_strength == _GENERIC or ubuntu_with_model):
        return CONFIDENCE_MEDIUM
    return CONFIDENCE_LOW


def classify(
    address: str,
    *,
    hostname: str | None,
    ssh_banner: str | bytes | None,
    open_ports: Iterable[int],
    served_models: Iterable[str],
    mdns_names: Iterable[str] = (),
    ssh_open: bool | None = None,
) -> Candidate:
    """Score one host from already-collected raw evidence; performs no I/O.

    ``hostname`` is the reverse-DNS name. The candidate gets the name with the
    strongest pattern match, else the reverse-DNS name, else the first mDNS name.
    """
    ip = ipaddress.IPv4Address(str(address).strip())
    ports = tuple(sorted({p for p in open_ports if type(p) is int and 0 < p < 65536}))
    banner = sanitize_banner(ssh_banner)
    if ssh_open is None:
        ssh_open = SSH_PORT in ports or banner is not None
    models = _clean_model_ids(served_models)
    names = _clean_hostnames([hostname or "", *mdns_names])

    reasons: list[str] = []
    strength = 0
    best_name = names[0] if names else None
    for name in names:
        match = _match_hostname(name)
        if match is None:
            continue
        reasons.append(f"hostname '{safe_text(name)}' matches {match[1]}")
        if match[0] > strength:
            strength, best_name = match[0], name
    if ssh_open:
        reasons.append(f"SSH port {SSH_PORT} is open")
    else:
        reasons.append(f"SSH port {SSH_PORT} did not answer; onboarding needs SSH")
    ubuntu = banner is not None and "ubuntu" in banner.lower()
    if ubuntu:
        reasons.append("SSH banner reports Ubuntu (DGX OS is Ubuntu-based)")
    if models:
        listed = safe_text(", ".join(models))
        reasons.append(f"serves model(s) {listed} on an inference port")

    confidence = _confidence(ssh_open, strength, ubuntu and bool(models))
    return Candidate(
        address=str(ip),
        hostname=best_name,
        ssh_open=ssh_open,
        ssh_banner=banner,
        open_ports=ports,
        served_models=models,
        likely_spark=confidence != CONFIDENCE_LOW,
        confidence=confidence,
        reasons=tuple(reasons),
    )


def tcp_connect(address: str, port: int, timeout: float) -> bool:
    try:
        with socket.create_connection((address, port), timeout=timeout):
            return True
    except OSError:
        return False


def read_ssh_banner(address: str, port: int, timeout: float) -> str | None:
    """Read one line or ``BANNER_MAX_BYTES`` of the raw SSH identification.

    Nothing is sent; the connection is closed before key exchange.
    """
    deadline = time.monotonic() + timeout
    buffer = b""
    try:
        with socket.create_connection((address, port), timeout=timeout) as conn:
            while len(buffer) < BANNER_MAX_BYTES and b"\n" not in buffer:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                conn.settimeout(remaining)
                chunk = conn.recv(BANNER_MAX_BYTES - len(buffer))
                if not chunk:
                    break
                buffer += chunk
    except OSError:
        pass
    return buffer.decode("latin-1") if buffer else None


def reverse_dns_lookup(address: str) -> str | None:
    """Return the PTR name from the system resolver, None without one."""
    try:
        name = socket.gethostbyaddr(address)[0]
    except (OSError, UnicodeError):
        return None
    return name if name and name != address else None


def _header_value(head: bytes, wanted: bytes) -> bytes | None:
    for line in head.split(b"\r\n")[1:]:
        key, _, value = line.partition(b":")
        if key.strip().lower() == wanted:
            return value.strip()
    return None


def _response_complete(buffer: bytes) -> bool:
    head, separator, body = buffer.partition(b"\r\n\r\n")
    if not separator:
        return False
    length = _header_value(head, b"content-length")
    if length is not None:
        return length.isdigit() and len(body) >= int(length)
    encoding = _header_value(head, b"transfer-encoding") or b""
    return b"chunked" in encoding.lower() and body.endswith(b"0\r\n\r\n")


def _decode_chunked(body: bytes) -> bytes | None:
    result = bytearray()
    position = 0
    while True:
        line_end = body.find(b"\r\n", position)
        if line_end < 0:
            return None
        size_text = body[position:line_end].split(b";", 1)[0].strip()
        try:
            size = int(size_text, 16)
        except ValueError:
            return None
        position = line_end + 2
        if size == 0:
            return bytes(result)
        if size < 0 or position + size + 2 > len(body):
            return None
        result += body[position : position + size]
        position += size + 2
        if len(result) > HTTP_MAX_BODY_BYTES:
            return None


def _read_response(host: str, port: int, target: str, timeout: float) -> bytes:
    deadline = time.monotonic() + timeout
    request = (
        f"GET {target} HTTP/1.0\r\nHost: {host}:{port}\r\n"
        "Accept: application/json\r\nUser-Agent: dgx-spark-controller-discovery\r\n"
        "Connection: close\r\n\r\n"
    ).encode("ascii")
    limit = HTTP_MAX_BODY_BYTES + HTTP_MAX_HEADER_BYTES
    buffer = bytearray()
    with socket.create_connection((host, port), timeout=timeout) as conn:
        conn.settimeout(max(0.001, deadline - time.monotonic()))
        conn.sendall(request)
        while not _response_complete(bytes(buffer)):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("HTTP probe deadline exceeded")
            conn.settimeout(remaining)
            chunk = conn.recv(16 * 1024)
            if not chunk:
                break
            buffer += chunk
            if len(buffer) > limit:
                raise ValueError("HTTP response exceeds the size cap")
    return bytes(buffer)


def _http_get_body(host: str, port: int, target: str, timeout: float) -> bytes | None:
    """Return the body of a 200 response from a bounded HTTP/1.0 GET.

    A raw socket is used instead of ``urllib`` so proxy environment variables
    never route LAN probes elsewhere and a slow-drip server cannot hold a worker
    past one overall deadline.
    """
    try:
        raw = _read_response(host, port, target, timeout)
    except (OSError, ValueError):
        return None
    head, separator, body = raw.partition(b"\r\n\r\n")
    status = _STATUS_LINE_RE.fullmatch(head.split(b"\r\n", 1)[0])
    if not separator or len(head) > HTTP_MAX_HEADER_BYTES or status is None:
        return None
    if status.group(1) != b"200":
        return None
    encoding = _header_value(head, b"transfer-encoding") or b""
    length = _header_value(head, b"content-length")
    if b"chunked" in encoding.lower():
        return _decode_chunked(body)
    if length is not None:
        if not length.isdigit() or len(body) < int(length):
            return None
        body = body[: int(length)]
    return body if len(body) <= HTTP_MAX_BODY_BYTES else None


def fetch_json(url: str, timeout: float) -> Any:
    """Return the JSON document at ``http://<IP literal>:<port>/<path>``, or None.

    Host names are refused so the probe never triggers a DNS lookup.
    """
    parts = urlsplit(url)
    try:
        port = parts.port
        ipaddress.ip_address(parts.hostname or "")
    except ValueError:
        return None
    if parts.scheme != "http" or parts.hostname is None or port is None:
        return None
    target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    if any(not 0x21 <= ord(char) <= 0x7E for char in target):
        return None
    body = _http_get_body(parts.hostname, port, target, timeout)
    if body is None:
        return None
    try:
        return json.loads(body.decode("utf-8"))
    # ValueError covers UnicodeDecodeError and JSONDecodeError; deep nesting
    # raises RecursionError.
    except (ValueError, RecursionError):
        return None


def model_ids(document: Any) -> tuple[str, ...]:
    """Extract sanitized ``data[].id`` values from a ``/v1/models`` document."""
    entries = document.get("data") if isinstance(document, dict) else None
    if not isinstance(entries, list):
        return ()
    return _clean_model_ids(
        entry.get("id")
        for entry in entries[:MAX_MODELS_PER_PORT]
        if isinstance(entry, dict)
    )


def expand_targets(
    targets: Sequence[ipaddress.IPv4Network | str], exclude: Collection[str] = ()
) -> list[str]:
    """Validate every target and list the unique host addresses in target order."""
    hosts: dict[str, None] = {}  # an ordered set
    for target in targets:
        addresses = (str(ip) for ip in validate_scan_target(str(target)).hosts())
        hosts.update((address, None) for address in addresses if address not in exclude)
        if len(hosts) > MAX_TOTAL_HOSTS:
            raise DiscoveryError(
                "scan_target_too_large",
                f"The selected networks exceed {MAX_TOTAL_HOSTS} addresses.",
                "Scan fewer networks, or enter the DGX Spark address directly.",
            )
    return list(hosts)


def _worker_limit(requested: int) -> int:
    """Cap workers so concurrent sockets stay below the descriptor limit."""
    limit = min(requested, MAX_WORKERS)
    soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft == resource.RLIM_INFINITY:
        return limit
    return max(1, min(limit, (soft - _RESERVED_DESCRIPTORS) // 2))


def _served_models(http_get: HttpGetJsonFn, address: str, port: int) -> tuple[str, ...]:
    return model_ids(
        http_get(f"http://{address}:{port}/v1/models", HTTP_TIMEOUT_SECONDS)
    )


@dataclass
class _Evidence:
    banner: str | bytes | None = None
    reverse_name: str | None = None
    model_ports: list[int] = field(default_factory=list)
    models: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _Probes:
    connect: ConnectFn
    read_banner: BannerFn
    reverse_dns: ReverseDnsFn
    http_get_json: HttpGetJsonFn
    timeout: float


def _find_ssh_hosts(
    pool: ThreadPoolExecutor,
    hosts: Sequence[str],
    probes: _Probes,
    progress: ProgressFn,
    cancel: threading.Event,
) -> list[str]:
    """Return the hosts with an open port 22; a cancel drops the queued probes."""
    futures = {
        pool.submit(probes.connect, host, SSH_PORT, probes.timeout): host
        for host in hosts
    }
    responders: list[str] = []
    for done, future in enumerate(as_completed(futures), start=1):
        if future.result():
            responders.append(futures[future])
        progress(done, len(hosts))
        if cancel.is_set():
            break
    return sorted(responders, key=ipaddress.IPv4Address)


def _collect_evidence(
    pool: ThreadPoolExecutor,
    responders: Sequence[str],
    probes: _Probes,
    cancel: threading.Event,
) -> dict[str, _Evidence]:
    """Read banner, PTR name, open model ports and served models of each responder."""
    evidence = {host: _Evidence() for host in responders}
    rdns_pool = ThreadPoolExecutor(
        max_workers=min(REVERSE_DNS_WORKERS, len(responders)),
        thread_name_prefix="discovery-rdns",
    )
    try:
        rdns = {host: rdns_pool.submit(probes.reverse_dns, host) for host in responders}
        banners = {
            host: pool.submit(
                probes.read_banner, host, SSH_PORT, BANNER_TIMEOUT_SECONDS
            )
            for host in responders
        }
        ports = {
            (host, port): pool.submit(probes.connect, host, port, probes.timeout)
            for host in responders
            for port in MODEL_PORTS
        }
        for (host, port), port_open in ports.items():
            if port_open.result():
                evidence[host].model_ports.append(port)
        if not cancel.is_set():
            listings = [
                (host, pool.submit(_served_models, probes.http_get_json, host, port))
                for host in responders
                for port in evidence[host].model_ports
            ]
            for host, listing in listings:
                evidence[host].models.extend(listing.result())
        for host, banner in banners.items():
            evidence[host].banner = banner.result()
        deadline = time.monotonic() + REVERSE_DNS_TIMEOUT_SECONDS
        for host, name in rdns.items():
            remaining = max(0.0, deadline - time.monotonic())
            with contextlib.suppress(TimeoutError):
                evidence[host].reverse_name = name.result(timeout=remaining)
    finally:
        # A stuck resolver call must never hold the scan open.
        rdns_pool.shutdown(wait=False, cancel_futures=True)
    return evidence


def _start_mdns_browse(browse: MdnsBrowseFn) -> Future[list[mdns.MdnsService]]:
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="discovery-mdns")
    services = pool.submit(browse)
    pool.shutdown(wait=False)
    return services


def _mdns_names_by_address(
    services: Iterable[mdns.MdnsService],
) -> dict[str, list[str]]:
    names: dict[str, list[str]] = {}
    for service in services:
        if service.host and service.host.strip(". "):
            for address in service.addresses:
                names.setdefault(address, []).append(service.host)
    return names


def _validate_scan_options(timeout: float, workers: int) -> None:
    if (
        type(timeout) not in (int, float)
        or not 0 < timeout <= MAX_CONNECT_TIMEOUT_SECONDS
    ):
        raise DiscoveryError(
            "invalid_scan_options",
            f"Timeout must be in (0, {MAX_CONNECT_TIMEOUT_SECONDS:g}] s.",
        )
    if type(workers) is not int or workers < 1:
        raise DiscoveryError("invalid_scan_options", "Workers must be positive.")


def scan(
    targets: Sequence[ipaddress.IPv4Network],
    *,
    exclude: Collection[str] = (),
    timeout: float = 0.4,
    workers: int = 128,
    connect: ConnectFn = tcp_connect,
    read_banner: BannerFn = read_ssh_banner,
    reverse_dns: ReverseDnsFn = reverse_dns_lookup,
    http_get_json: HttpGetJsonFn = fetch_json,
    mdns_browse: MdnsBrowseFn = mdns.browse,
    progress: ProgressFn = lambda done, total: None,
    cancel: threading.Event | None = None,
) -> list[Candidate]:
    """Probe private targets for SSH responders and return ranked candidates.

    Hosts with an open port 22 are probed further; mDNS only adds names to them.
    ``progress`` is called from the calling thread after each port-22 probe. After
    a cancel the candidates learned so far are returned.
    """
    _validate_scan_options(timeout, workers)
    cancel = cancel or threading.Event()
    hosts = expand_targets(targets, exclude)
    progress(0, len(hosts))
    if not hosts or cancel.is_set():
        return []
    probes = _Probes(connect, read_banner, reverse_dns, http_get_json, float(timeout))
    mdns_deadline = time.monotonic() + MDNS_WAIT_SECONDS
    mdns_services = _start_mdns_browse(mdns_browse)

    pool = ThreadPoolExecutor(
        _worker_limit(workers), thread_name_prefix="discovery-scan"
    )
    try:
        responders = _find_ssh_hosts(pool, hosts, probes, progress, cancel)
        evidence = {host: _Evidence() for host in responders}
        if responders and not cancel.is_set():
            evidence = _collect_evidence(pool, responders, probes, cancel)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    names: dict[str, list[str]] = {}
    if evidence and not cancel.is_set():
        remaining = max(0.0, mdns_deadline - time.monotonic())
        with contextlib.suppress(TimeoutError):
            names = _mdns_names_by_address(mdns_services.result(timeout=remaining))
    candidates = [
        classify(
            host,
            hostname=found.reverse_name,
            ssh_banner=found.banner,
            open_ports=[SSH_PORT, *found.model_ports],
            served_models=found.models,
            mdns_names=names.get(host, ()),
            ssh_open=True,
        )
        for host, found in evidence.items()
    ]
    candidates.sort(
        key=lambda c: (not c.likely_spark, ipaddress.IPv4Address(c.address))
    )
    return candidates
