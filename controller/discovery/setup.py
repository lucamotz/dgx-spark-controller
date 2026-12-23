# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Onboarding wizard backend: scan, trust, identify, and save Spark nodes.

The wizard only reads from the network and the nodes. It writes the local
``known_hosts`` with keys the operator confirmed, a new SSH key pair on request, and
``nodes.json``, built exclusively from nodes identified in this session.
"""

from __future__ import annotations

import getpass
import ipaddress
import json
import os
import re
import secrets
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from controller.config import ConfigError, nodes_file_exists, parse_nodes_document
from controller.discovery import hostkeys, network, scanner, sshkeys
from controller.discovery.identify import (
    NetworkInterface,
    NodeIdentity,
    SSHTarget,
    check_cluster_links,
    probe_identity,
)
from controller.discovery.network import DiscoveryError
from controller.domain import DEFAULT_SSH_PORT, ID_RE
from controller.paths import AppPaths, write_private_json

MODEL_ROOT_RE = re.compile(r"/[A-Za-z0-9._/-]{1,200}\Z")
IDENTITY_TTL_SECONDS = 30 * 60
SCAN_RETENTION_SECONDS = 60 * 60
MAX_REQUESTED_TARGETS = 8
SAVE_NODE_KEYS = frozenset(
    {
        "host",
        "user",
        "key_id",
        "port",
        "node_id",
        "display_name",
        "model_root",
        "cluster_addresses",
    }
)


class DiscoveryBackend(Protocol):
    """Network-facing operations, swappable for the deterministic fake mode."""

    def local_networks(self) -> list[network.LocalNetwork]: ...

    def scan(
        self,
        targets: Sequence[ipaddress.IPv4Network],
        *,
        exclude: Sequence[str],
        progress: Callable[[int, int], None],
        cancel: threading.Event,
    ) -> list[scanner.Candidate]: ...

    def host_keys(self, host: str, *, port: int) -> list[hostkeys.HostKey]: ...

    def user_known_hosts(
        self, host: str, port: int
    ) -> list[hostkeys.KnownHostEntry] | None: ...

    def identify(
        self, target: SSHTarget, *, known_hosts_options: Sequence[str]
    ) -> NodeIdentity: ...

    def cluster_links(
        self,
        target: SSHTarget,
        peers: Sequence[str],
        *,
        known_hosts_options: Sequence[str],
    ) -> dict[str, bool]: ...


class RealDiscoveryBackend:
    """Discovery against the real local network and nodes."""

    local_networks = staticmethod(network.local_ipv4_networks)
    scan = staticmethod(scanner.scan)
    host_keys = staticmethod(hostkeys.scan_host_keys)
    identify = staticmethod(probe_identity)
    cluster_links = staticmethod(check_cluster_links)

    def __init__(self, *, user_known_hosts_path: Path | None = None) -> None:
        self._user_known_hosts_path = user_known_hosts_path

    def user_known_hosts(
        self, host: str, port: int
    ) -> list[hostkeys.KnownHostEntry] | None:
        # Informational only: an unusual home directory never blocks the wizard.
        try:
            path = self._user_known_hosts_path or Path.home() / ".ssh" / "known_hosts"
            return hostkeys.user_known_host_keys(host, port, known_hosts_path=path)
        except (DiscoveryError, RuntimeError):
            return None


@dataclass
class ScanJob:
    job_id: str
    targets: tuple[str, ...]
    state: str = "running"
    done: int = 0
    total: int = 0
    candidates: list[dict[str, Any]] = field(default_factory=list)
    error: dict[str, str] | None = None
    started_at: float = field(default_factory=time.time)
    cancel: threading.Event = field(default_factory=threading.Event)

    def resource(self) -> dict[str, Any]:
        return {
            "id": self.job_id,
            "state": self.state,
            "targets": list(self.targets),
            "progress": {"done": self.done, "total": self.total},
            "candidates": list(self.candidates),
            "error": self.error,
        }


@dataclass(frozen=True)
class _IdentifiedNode:
    target: SSHTarget
    identity: NodeIdentity
    identified_at: float


class SetupService:
    """State and validation for the browser onboarding wizard."""

    def __init__(
        self,
        *,
        paths: AppPaths,
        backend: DiscoveryBackend,
        on_nodes_saved: Callable[[], None] = lambda: None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.paths = paths
        self.backend = backend
        self._on_nodes_saved = on_nodes_saved
        self._clock = clock
        self._mutex = threading.RLock()
        self._jobs: dict[str, ScanJob] = {}
        self._identified: dict[tuple[str, int], _IdentifiedNode] = {}

    def known_hosts_options(self) -> tuple[str, ...]:
        return hostkeys.ssh_known_hosts_options(self.paths.known_hosts_file)

    def overview(self) -> dict[str, Any]:
        """Local facts the wizard needs before the first scan."""
        networks = self.backend.local_networks()
        try:
            may_exist = nodes_file_exists(self.paths.nodes_file)
        except ConfigError:
            may_exist = True
        return {
            "networks": [item.to_dict() for item in networks],
            "default_targets": [
                str(target) for target in network.default_scan_targets(networks)
            ],
            "ssh_keys": self.ssh_keys(),
            "nodes_file_exists": may_exist,
            "default_ssh_user": local_user_name(),
        }

    def ssh_keys(self) -> list[dict[str, Any]]:
        return [candidate.to_dict() for candidate in self._key_candidates()]

    def generate_key(self) -> dict[str, Any]:
        candidate = sshkeys.generate_key(self.paths.ssh_dir)
        return {
            "key": candidate.to_dict(),
            "public_key": sshkeys.public_key_text(Path(candidate.path)),
        }

    def start_scan(self, body: Mapping[str, Any]) -> dict[str, Any]:
        _reject_unknown_fields(body, {"targets"})
        targets, exclude = self._scan_scope(body.get("targets"))
        job = ScanJob(
            job_id="scan-" + secrets.token_hex(6),
            targets=tuple(str(target) for target in targets),
            total=sum(max(target.num_addresses - 2, 1) for target in targets),
        )
        with self._mutex:
            if any(item.state == "running" for item in self._jobs.values()):
                raise DiscoveryError(
                    "scan_in_progress",
                    "A network scan is already running.",
                    "Wait for it to finish or cancel it.",
                )
            self._jobs = {
                key: value
                for key, value in self._jobs.items()
                if self._clock() - value.started_at < SCAN_RETENTION_SECONDS
            }
            self._jobs[job.job_id] = job
        thread = threading.Thread(
            target=self._run_scan,
            args=(job, targets, exclude),
            name="dgx-controller-scan",
            daemon=True,
        )
        thread.start()
        return job.resource()

    def _scan_scope(
        self, requested: Any
    ) -> tuple[list[ipaddress.IPv4Network], list[str]]:
        """Return the scan targets and this computer's own addresses to skip."""
        if requested is None:
            local_networks = self.backend.local_networks()
            targets = _require_targets(network.default_scan_targets(local_networks))
        else:
            # Validated first, so a refused request runs no local command.
            targets = _require_targets(_parse_targets(requested))
            local_networks = self.backend.local_networks()
        return targets, [item.address for item in local_networks]

    def _run_scan(
        self,
        job: ScanJob,
        targets: Sequence[ipaddress.IPv4Network],
        exclude: Sequence[str],
    ) -> None:
        def progress(done: int, total: int) -> None:
            job.done, job.total = done, total

        try:
            candidates = self.backend.scan(
                targets, exclude=exclude, progress=progress, cancel=job.cancel
            )
            job.candidates = [candidate.to_dict() for candidate in candidates]
            job.state = "cancelled" if job.cancel.is_set() else "succeeded"
        except DiscoveryError as error:
            job.error = {"code": error.code, "message": error.message}
            job.state = "failed"
        except Exception:
            job.error = {"code": "scan_failed", "message": "The network scan failed."}
            job.state = "failed"

    def get_scan(self, job_id: str) -> dict[str, Any]:
        return self._scan_job(job_id).resource()

    def cancel_scan(self, job_id: str) -> dict[str, Any]:
        job = self._scan_job(job_id)
        job.cancel.set()
        return job.resource()

    def _scan_job(self, job_id: str) -> ScanJob:
        with self._mutex:
            job = self._jobs.get(job_id)
        if job is None:
            raise DiscoveryError("scan_not_found", "The scan does not exist.")
        return job

    def host_keys(self, body: Mapping[str, Any]) -> dict[str, Any]:
        _reject_unknown_fields(body, {"host", "port"})
        host, port = _request_host(body), _request_port(body)
        store = hostkeys.KnownHostsStore(self.paths.known_hosts_file)
        keys = self.backend.host_keys(host, port=port)
        recorded = self.backend.user_known_hosts(host, port)
        return {
            "host": host,
            "port": port,
            "keys": [
                {
                    "key_type": key.key_type,
                    "fingerprint_sha256": key.fingerprint_sha256,
                    "trusted": store.is_trusted(key),
                    "user_known_hosts": hostkeys.known_hosts_status(key, recorded),
                }
                for key in keys
            ],
        }

    def trust_host_key(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Pin host keys whose fingerprints the operator confirmed.

        The keys are fetched again and only those matching a confirmed
        fingerprint are stored, so a key that changed between display and
        confirmation is never trusted.
        """
        _reject_unknown_fields(body, {"host", "port", "fingerprints"})
        host, port = _request_host(body), _request_port(body)
        fingerprints = body.get("fingerprints")
        if not isinstance(fingerprints, list) or not fingerprints:
            raise DiscoveryError(
                "invalid_fingerprints", "Confirm at least one host key fingerprint."
            )
        confirmed = {item for item in fingerprints if isinstance(item, str)}
        keys = [
            key
            for key in self.backend.host_keys(host, port=port)
            if key.fingerprint_sha256 in confirmed
        ]
        if not keys:
            raise DiscoveryError(
                "host_key_mismatch",
                "The node's current host key does not match the confirmed fingerprint.",
                "Rescan the host key and compare it on the node's console.",
            )
        hostkeys.KnownHostsStore(self.paths.known_hosts_file).trust(keys)
        return {"host": host, "port": port, "trusted": len(keys)}

    def identify(self, body: Mapping[str, Any]) -> dict[str, Any]:
        _reject_unknown_fields(body, {"host", "user", "key_id", "port"})
        host = _request_host(body)
        user = sshkeys.validate_username(_required_text(body, "user"))
        port = _request_port(body)
        key = self._selected_key(body)
        target = SSHTarget(host=host, user=user, key_path=key.path, port=port)
        identity = self.backend.identify(
            target, known_hosts_options=self.known_hosts_options()
        )
        result = identity.to_dict()
        if identity.ok:
            with self._mutex:
                self._identified[(host, port)] = _IdentifiedNode(
                    target, identity, self._clock()
                )
            result["suggested"] = _suggested_node(identity, target, key)
        elif identity.error_code == "auth_failed":
            result["copy_id_command"] = sshkeys.copy_id_command(
                user, host, Path(key.path), port=port
            )
        return result

    def check_links(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Ping every other identified node's cluster addresses from one node."""
        _reject_unknown_fields(body, {"host", "port"})
        host, port = _request_host(body), _request_port(body)
        with self._mutex:
            source = self._fresh_identity(host, port)
            peers = [
                address
                for other, node in self._identified.items()
                if other != (host, port)
                for address in node.identity.cluster_addresses
            ]
        results = self.backend.cluster_links(
            source.target, peers, known_hosts_options=self.known_hosts_options()
        )
        return {"host": host, "links": results}

    def save_nodes(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Write ``nodes.json`` from nodes identified during this session."""
        if not isinstance(body, Mapping) or set(body) - {"nodes", "replace"}:
            raise DiscoveryError(
                "invalid_request", "Send only 'nodes' and optional 'replace'."
            )
        raw_nodes = body.get("nodes")
        if not isinstance(raw_nodes, list) or not 1 <= len(raw_nodes) <= 16:
            raise DiscoveryError("invalid_request", "Select between 1 and 16 nodes.")
        replace = body.get("replace", False)
        if not isinstance(replace, bool):
            raise DiscoveryError("invalid_request", "'replace' must be true or false.")
        new_entries = [self._node_entry(item) for item in raw_nodes]
        addresses = {entry["management_address"] for entry in new_entries}
        if len(addresses) != len(new_entries):
            raise DiscoveryError(
                "invalid_node_config",
                "Two nodes in this save have the same address.",
                "Save one node per address. Model endpoints use the address without "
                "the SSH port.",
            )
        merged = _merge_nodes([] if replace else self._saved_nodes(), new_entries)
        document = {"schema_version": 1, "nodes": merged}
        try:
            parse_nodes_document(document)
        except ValueError as error:
            raise DiscoveryError(
                "invalid_node_config",
                f"The resulting configuration is invalid: {error}",
                "If the existing nodes.json holds that entry, correct it there or save "
                "with 'replace'. Otherwise correct the request.",
            ) from error
        self._write_nodes(document)
        self._on_nodes_saved()
        return {"nodes": merged, "path": str(self.paths.nodes_file)}

    def _read_nodes_file(self) -> bytes | None:
        """The existing ``nodes.json``, or None.

        One that cannot be read may be a good configuration, so it is never replaced.
        """
        path = self.paths.nodes_file
        try:
            return path.read_bytes() if nodes_file_exists(path) else None
        except (ConfigError, OSError) as error:
            raise DiscoveryError(
                "nodes_file_unreadable",
                "The existing nodes.json or its folder cannot be read.",
                "Give your user account access to both. If nodes.json is a link, "
                "make sure that its target is there. Then save again.",
            ) from error

    def _saved_nodes(self) -> list[dict[str, Any]]:
        raw = self._read_nodes_file()
        if raw is None:
            return []
        unreadable = DiscoveryError(
            "nodes_file_unreadable",
            "The existing nodes.json cannot be merged.",
            "Save with 'replace' to start a fresh configuration.",
        )
        try:
            document = json.loads(raw.decode("utf-8-sig"))
            nodes = document.get("nodes", [])
        except (ValueError, AttributeError) as error:
            raise unreadable from error
        if not isinstance(nodes, list) or not all(
            isinstance(node, dict) for node in nodes
        ):
            raise unreadable
        return nodes

    def _node_entry(self, raw: Any) -> dict[str, Any]:
        """Build one ``nodes.json`` entry: the suggested one with valid overrides."""
        if not isinstance(raw, Mapping) or set(raw) - SAVE_NODE_KEYS:
            raise DiscoveryError(
                "invalid_request", "A node entry has unsupported fields."
            )
        host, port = _request_host(raw), _request_port(raw)
        with self._mutex:
            identified = self._fresh_identity(host, port)
        identity = identified.identity
        entry = _suggested_node(identity, identified.target, self._selected_key(raw))
        node_id = raw.get("node_id") or entry["id"]
        if not isinstance(node_id, str) or not ID_RE.fullmatch(node_id):
            raise DiscoveryError(
                "invalid_node_id",
                "Node ids use lowercase letters, digits, '.', '_' and '-'.",
            )
        display_name = raw.get("display_name") or entry["display_name"]
        if not isinstance(display_name, str) or not 1 <= len(display_name) <= 80:
            raise DiscoveryError(
                "invalid_display_name", "Display names are 1-80 characters."
            )
        model_root = raw.get("model_root") or entry["model_roots"][0]
        if not isinstance(model_root, str) or not MODEL_ROOT_RE.fullmatch(model_root):
            raise DiscoveryError(
                "invalid_model_root", "The model root must be an absolute plain path."
            )
        cluster_addresses = raw.get("cluster_addresses", entry["cluster_addresses"])
        reported = _reported_addresses(identity)
        if not isinstance(cluster_addresses, list) or not all(
            isinstance(address, str) and address in reported
            for address in cluster_addresses
        ):
            raise DiscoveryError(
                "invalid_cluster_address",
                "Cluster addresses must be addresses the node itself reported.",
            )
        entry.update(
            id=node_id,
            display_name=display_name.strip(),
            model_roots=[model_root],
            cluster_addresses=cluster_addresses,
        )
        return entry

    def _fresh_identity(self, host: str, port: int) -> _IdentifiedNode:
        identified = self._identified.get((host, port))
        if identified is None or self._clock() - identified.identified_at > (
            IDENTITY_TTL_SECONDS
        ):
            raise DiscoveryError(
                "node_not_identified",
                f"{host} has not been identified in this session.",
                "Run the read-only identification step for this node again.",
            )
        return identified

    def _key_candidates(self) -> list[sshkeys.KeyCandidate]:
        return sshkeys.find_key_candidates(controller_key_dir=self.paths.ssh_dir)

    def _selected_key(self, body: Mapping[str, Any]) -> sshkeys.KeyCandidate:
        key_id = _required_text(body, "key_id")
        for candidate in self._key_candidates():
            if candidate.id == key_id:
                return candidate
        raise DiscoveryError(
            "ssh_key_not_found",
            "The selected SSH key is no longer available.",
            "Refresh the key list and choose again.",
        )

    def _write_nodes(self, document: Mapping[str, Any]) -> None:
        target = self.paths.nodes_file
        existing = self._read_nodes_file()
        if existing is not None:
            backup = target.with_name(f"nodes.json.bak-{int(self._clock())}")
            backup.write_bytes(existing)
            os.chmod(backup, 0o600)
        write_private_json(target, document)


def _parse_targets(requested: Any) -> list[ipaddress.IPv4Network]:
    if not isinstance(requested, list) or not all(
        isinstance(item, str) for item in requested
    ):
        raise DiscoveryError(
            "invalid_scan_target", "targets must be a list of CIDR strings."
        )
    if len(requested) > MAX_REQUESTED_TARGETS:
        raise DiscoveryError(
            "invalid_scan_target",
            f"One scan takes at most {MAX_REQUESTED_TARGETS} targets, "
            f"but {len(requested)} were requested.",
            "Clear the list to scan all local networks, or remove some networks and "
            "scan them separately.",
        )
    return [network.validate_scan_target(item) for item in requested]


def _require_targets(
    targets: list[ipaddress.IPv4Network],
) -> list[ipaddress.IPv4Network]:
    if not targets:
        raise DiscoveryError(
            "no_scan_target",
            "No private local network was found to scan.",
            "Enter the subnet your Sparks are on, for example 192.168.1.0/24.",
        )
    return targets


def _suggested_node(
    identity: NodeIdentity, target: SSHTarget, key: sshkeys.KeyCandidate
) -> dict[str, Any]:
    """Return the ``nodes.json`` entry the wizard proposes for an identified node."""
    hostname = identity.hostname or target.host
    node_id = re.sub(r"[^a-z0-9-]+", "-", hostname.lower()).strip("-") or "spark"
    capabilities = ["openai-compatible-http"]
    if identity.gpus:
        capabilities.append("cuda")
    if identity.docker_version:
        capabilities.append("docker")
        if identity.gpus:
            capabilities.append("vllm")
    if identity.rdma_devices:
        capabilities.append("roce")
    home = identity.home_dir if identity.home_dir.startswith("/") else "/home"
    ssh = {
        "address": target.host,
        "user": target.user,
        "key_path": key.display_path,
        "connect_timeout_s": 10,
    }
    if target.port != DEFAULT_SSH_PORT:
        ssh["port"] = target.port
    return {
        "id": node_id[:63],
        "display_name": hostname[:80],
        "ssh": ssh,
        "management_address": target.host,
        "cluster_addresses": list(identity.cluster_addresses),
        "labels": ["spark", "gb10"] if identity.is_dgx_spark else ["linux-gpu"],
        "capabilities": sorted(capabilities),
        "model_roots": [f"{home.rstrip('/')}/models"],
        "endpoint_ports": {"start": 8000, "end": 8999},
    }


def _reported_addresses(identity: NodeIdentity) -> set[str]:
    return set(identity.cluster_addresses) | {
        cidr.split("/")[0]
        for interface in identity.interfaces
        for cidr in interface.addresses
    }


def _merge_nodes(
    saved: list[dict[str, Any]], new: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Append the new entries; each replaces a saved one with its id or address.

    A saved id or address can be any JSON value, also an unhashable one, so the
    values are compared in lists; the caller validates the merged entries.
    """
    new_ids = [entry["id"] for entry in new]
    new_addresses = [entry["management_address"] for entry in new]
    merged = [
        entry
        for entry in saved
        if entry.get("id") not in new_ids
        and entry.get("management_address") not in new_addresses
    ] + new
    ids = [entry["id"] for entry in merged if "id" in entry]
    if any(ids.count(node_id) > 1 for node_id in ids):
        raise DiscoveryError("duplicate_node_id", "Node ids must be unique.")
    return merged


class FakeDiscoveryBackend:
    """Deterministic two-Spark lab used by fake mode and tests."""

    NODES = {
        "192.168.50.10": ("spark-1a2b", "10.10.10.1"),
        "192.168.50.11": ("spark-3c4d", "10.10.10.2"),
    }

    def __init__(
        self,
        *,
        user_known_hosts: Mapping[str, list[hostkeys.KnownHostEntry] | None]
        | None = None,
    ) -> None:
        # Never the operator's real ~/.ssh/known_hosts: tests inject entries.
        self._user_known_hosts = dict(user_known_hosts or {})

    def local_networks(self) -> list[network.LocalNetwork]:
        return [network.LocalNetwork("eth0", "192.168.50.2", "192.168.50.0/24")]

    def scan(
        self,
        targets: Sequence[ipaddress.IPv4Network],
        *,
        exclude: Sequence[str],
        progress: Callable[[int, int], None],
        cancel: threading.Event,
    ) -> list[scanner.Candidate]:
        progress(254, 254)
        results = []
        for address, (hostname, _cluster) in self.NODES.items():
            if not any(ipaddress.IPv4Address(address) in target for target in targets):
                continue
            results.append(
                scanner.classify(
                    address,
                    hostname=hostname,
                    ssh_banner="SSH-2.0-OpenSSH_9.6p1 Ubuntu-3ubuntu13.5",
                    open_ports=(22,),
                    served_models=(),
                )
            )
        return results

    def host_keys(self, host: str, *, port: int) -> list[hostkeys.HostKey]:
        blob = "AAAAC3NzaC1lZDI1NTE5AAAAI" + "A" * 43
        return [hostkeys.HostKey.create(host, port, "ssh-ed25519", blob)]

    def user_known_hosts(
        self, host: str, port: int
    ) -> list[hostkeys.KnownHostEntry] | None:
        return self._user_known_hosts.get(host, [])

    def identify(
        self, target: SSHTarget, *, known_hosts_options: Sequence[str]
    ) -> NodeIdentity:
        hostname, cluster = self.NODES.get(target.host, ("", ""))
        if not hostname:
            return NodeIdentity.failed(target, "unreachable", "No fake node here.")
        return NodeIdentity(
            host=target.host,
            user=target.user,
            ok=True,
            hostname=hostname,
            os_pretty="Ubuntu 24.04.3 LTS (DGX OS)",
            arch="aarch64",
            product_name="NVIDIA DGX Spark",
            gpus=("NVIDIA GB10",),
            gpu_driver="580.95.05",
            cuda_version="13.0",
            memory_total_bytes=128 * 1024**3,
            home_dir=f"/home/{target.user}",
            disk_free_bytes=3 * 1024**4,
            docker_version="28.3.3",
            nvidia_runtime=True,
            gpu_container_support="runtime",
            systemd_user_state="running",
            linger=True,
            interfaces=(
                NetworkInterface("enP7s7", "r8127", 10000, (f"{target.host}/24",)),
                NetworkInterface(
                    "enp1s0f1np1", "mlx5_core", 200000, (f"{cluster}/24",)
                ),
            ),
            rdma_devices=("rocep1s0f1",),
            is_dgx_spark=True,
            spark_evidence=("GPU reports NVIDIA GB10", "aarch64 (Grace CPU)"),
            cluster_addresses=(cluster,),
        )

    def cluster_links(
        self,
        target: SSHTarget,
        peers: Sequence[str],
        *,
        known_hosts_options: Sequence[str],
    ) -> dict[str, bool]:
        return dict.fromkeys(peers, True)


def local_user_name() -> str:
    """Return the local login name as the default SSH user, empty if unusable."""
    try:
        return sshkeys.validate_username(getpass.getuser())
    except (OSError, KeyError, DiscoveryError):
        return ""


def _reject_unknown_fields(body: Mapping[str, Any], allowed: set[str]) -> None:
    if not isinstance(body, Mapping):
        raise DiscoveryError(
            "invalid_request", "The request body must be a JSON object."
        )
    unknown = sorted(set(body) - allowed)
    if unknown:
        raise DiscoveryError("invalid_request", f"Unsupported field {unknown[0]!r}.")


def _required_text(body: Mapping[str, Any], name: str) -> str:
    value = body.get(name)
    if not isinstance(value, str) or not value.strip() or len(value) > 300:
        raise DiscoveryError("invalid_request", f"'{name}' is required.")
    return value.strip()


def _request_host(body: Mapping[str, Any]) -> str:
    return hostkeys.validate_host(_required_text(body, "host"))


def _request_port(body: Mapping[str, Any]) -> int:
    return hostkeys.validate_port(body.get("port", DEFAULT_SSH_PORT))
