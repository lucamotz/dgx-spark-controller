# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""SSH host-key discovery and the controller's trusted ``known_hosts`` store.

Safety boundary: only the operator's explicit approval of a fingerprint leads to
``KnownHostsStore.trust``. Every later SSH call uses ``ssh_known_hosts_options``,
so an unknown or changed key fails closed instead of being accepted on first use.
The operator's own ``~/.ssh/known_hosts`` is read, never written.

``validate_host`` runs before a host reaches argv or a ``known_hosts`` line, so
neither option injection (a leading ``-``) nor line injection (whitespace,
newlines, or ``,``) is possible.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import ipaddress
import re
import struct
import subprocess
import threading
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from controller.discovery.commands import Runner, run_captured
from controller.discovery.network import DiscoveryError
from controller.domain import DEFAULT_SSH_PORT
from controller.paths import write_private_file

SUPPORTED_HOST_KEY_TYPES: tuple[str, ...] = (
    "ssh-ed25519",
    "ecdsa-sha2-nistp256",
    "ecdsa-sha2-nistp384",
    "ecdsa-sha2-nistp521",
    "ssh-rsa",
)
KEYSCAN_KEY_TYPES = "ed25519,ecdsa,rsa"
MAX_KEY_BLOB_BYTES = 16 * 1024
MAX_KNOWN_HOSTS_BYTES = 1024 * 1024
MAX_KEYSCAN_TIMEOUT_SECONDS = 60
MAX_KNOWN_HOSTS_LOOKUP_BYTES = 256 * 1024
KNOWN_HOSTS_LOOKUP_TIMEOUT_SECONDS = 5
USER_KNOWN_HOSTS_FILE = "~/.ssh/known_hosts"

_LABEL_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
# A final label such as "1" or "0x7f" makes inet_aton()/getaddrinfo() read the
# whole name as a numeric IPv4 address ("10.1" -> 10.0.0.1).
_NUMERIC_LABEL_RE = re.compile(r"[0-9]+|0x[0-9a-f]*")
_DOTTED_NUMERIC_RE = re.compile(r"[0-9.]+")
_BASE64_RE = re.compile(r"[A-Za-z0-9+/]+={0,2}")
_PLAIN_CONFIG_PATH_RE = re.compile(r"[A-Za-z0-9_./,:@+=-]+")
_STORE_LOCK = threading.Lock()
_HOST_HINT = "Enter an IPv4/IPv6 address or a host name such as spark-1a2b.local."


def _invalid_host(message: str) -> DiscoveryError:
    return DiscoveryError("invalid_host", message, _HOST_HINT)


def validate_host(value: str) -> str:
    """Return the canonical form of an IP literal or RFC 1123 host name.

    IPv6 may be written in brackets, and a name may end with a dot. The result is
    a compressed IP literal or a lowercase name without the trailing dot.
    """
    if not isinstance(value, str) or not value:
        raise _invalid_host("Host must not be empty.")
    if len(value) > 255 or any(char.isspace() for char in value):
        raise _invalid_host("Host must not contain spaces.")
    if value.startswith("-"):
        raise _invalid_host("Host must not start with '-'.")
    bracketed = value.startswith("[") and value.endswith("]")
    literal = value[1:-1] if bracketed else value
    if ":" in literal or "%" in literal or _DOTTED_NUMERIC_RE.fullmatch(literal):
        return _canonical_ip_address(literal)
    if bracketed:
        raise _invalid_host("Only IPv6 addresses may be written in brackets.")
    return _canonical_host_name(value)


def _canonical_ip_address(literal: str) -> str:
    try:
        address = ipaddress.ip_address(literal)
    except ValueError as exc:
        raise _invalid_host("Host is not a valid IP address.") from exc
    if isinstance(address, ipaddress.IPv6Address) and address.scope_id:
        raise _invalid_host("IPv6 zone identifiers are not supported.")
    return str(address)


def _canonical_host_name(value: str) -> str:
    name = value.removesuffix(".").lower()
    if not name or len(name) > 253:
        raise _invalid_host("Host names must be 1-253 characters.")
    labels = name.split(".")
    if any(not _LABEL_RE.fullmatch(label) for label in labels):
        raise _invalid_host("Host name labels allow letters, digits, inner hyphens.")
    if _NUMERIC_LABEL_RE.fullmatch(labels[-1]):
        raise _invalid_host("Host names must not end in a numeric label.")
    return name


def validate_port(port: int) -> int:
    """Return ``port`` if it is an integer from 1 to 65535."""
    if type(port) is not int or not 1 <= port <= 65535:
        raise DiscoveryError(
            "invalid_port", "The SSH port must be an integer from 1 to 65535."
        )
    return port


def known_hosts_host(host: str, port: int = DEFAULT_SSH_PORT) -> str:
    """Return OpenSSH's ``known_hosts`` token; a port other than 22 is part of it."""
    canonical = validate_host(host)
    if validate_port(port) == DEFAULT_SSH_PORT:
        return canonical
    return f"[{canonical}]:{port}"


def decode_public_key_blob(
    public_key_b64: str, expected_type: str | None = None
) -> bytes:
    """Strictly decode the base64 key blob of a ``known_hosts`` or ``.pub`` line.

    The blob embeds its own key type, which must equal ``expected_type`` if given.
    """
    max_chars = (MAX_KEY_BLOB_BYTES * 4) // 3 + 4
    if (
        not isinstance(public_key_b64, str)
        or len(public_key_b64) > max_chars
        or not _BASE64_RE.fullmatch(public_key_b64)
    ):
        raise DiscoveryError("invalid_host_key", "Public key is not valid base64.")
    try:
        blob = base64.b64decode(public_key_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise DiscoveryError("invalid_host_key", "Public key is not base64.") from exc
    name_length = struct.unpack_from("!I", blob, 0)[0] if len(blob) >= 4 else 0
    if name_length == 0 or 4 + name_length > len(blob):
        raise DiscoveryError("invalid_host_key", "Public key blob is truncated.")
    embedded = blob[4 : 4 + name_length]
    if expected_type is not None and embedded != expected_type.encode("utf-8"):
        raise DiscoveryError("invalid_host_key", "Public key type does not match.")
    return blob


def fingerprint(public_key_b64: str) -> str:
    """Return ``SHA256:<unpadded base64>`` exactly as ``ssh-keygen -lf`` prints it.

    The operator compares it with the output on the node's console.
    """
    digest = hashlib.sha256(decode_public_key_blob(public_key_b64)).digest()
    return "SHA256:" + base64.b64encode(digest).decode("ascii").rstrip("=")


@dataclass(frozen=True)
class HostKey:
    """One SSH host public key of ``host:port``, validated and self-consistent."""

    host: str
    port: int
    key_type: str
    public_key: str  # base64 blob
    fingerprint_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "host", validate_host(self.host))
        validate_port(self.port)
        if self.key_type not in SUPPORTED_HOST_KEY_TYPES:
            raise DiscoveryError("invalid_host_key", "Unsupported host key type.")
        decode_public_key_blob(self.public_key, self.key_type)
        if self.fingerprint_sha256 != fingerprint(self.public_key):
            raise DiscoveryError("invalid_host_key", "Fingerprint does not match key.")

    @classmethod
    def create(cls, host: str, port: int, key_type: str, public_key: str) -> HostKey:
        return cls(host, port, key_type, public_key, fingerprint(public_key))

    def known_hosts_line(self) -> str:
        token = known_hosts_host(self.host, self.port)
        return f"{token} {self.key_type} {self.public_key}"


def _host_key_entry(fields: Sequence[str]) -> tuple[str, str, str] | None:
    """Return ``(hosts, key type, blob)`` of one split ``known_hosts`` line.

    None for a comment, an ``@`` marker, an unsupported type or a bad blob.
    """
    if len(fields) < 3 or fields[0].startswith(("#", "@")):
        return None
    hosts, key_type, blob = fields[:3]
    if key_type not in SUPPORTED_HOST_KEY_TYPES:
        return None
    try:
        decode_public_key_blob(blob, key_type)
    except DiscoveryError:
        return None
    return hosts, key_type, blob


def parse_keyscan_output(text: str, host: str, port: int) -> list[HostKey]:
    """Return the distinct keys in ``ssh-keyscan`` output: ed25519, ECDSA, then RSA.

    The printed host field is ignored: the keys belong to the validated
    ``host:port`` the caller asked about.
    """
    keys: list[HostKey] = []
    for line in text.splitlines():
        entry = _host_key_entry(line.split())
        if entry is not None:
            _hosts, key_type, blob = entry
            keys.append(HostKey.create(host, port, key_type, blob))
    return sorted(
        dict.fromkeys(keys),
        key=lambda key: SUPPORTED_HOST_KEY_TYPES.index(key.key_type),
    )


def keyscan_command(
    host: str, *, port: int = DEFAULT_SSH_PORT, timeout: int = 5
) -> list[str]:
    """Return the ``ssh-keyscan`` argv for a validated host.

    ``--`` ends option parsing (checked with OpenSSH_10.3p1): defense in depth on
    top of ``validate_host`` refusing a leading ``-``.
    """
    canonical = validate_host(host)
    validate_port(port)
    if type(timeout) is not int or not 1 <= timeout <= MAX_KEYSCAN_TIMEOUT_SECONDS:
        raise DiscoveryError(
            "invalid_scan_options",
            f"Host-key scan timeout must be 1-{MAX_KEYSCAN_TIMEOUT_SECONDS} seconds.",
        )
    return [
        "ssh-keyscan",
        "-T",
        str(timeout),
        "-p",
        str(port),
        "-t",
        KEYSCAN_KEY_TYPES,
        "--",
        canonical,
    ]


def _scan_failed(message: str, remediation: str) -> DiscoveryError:
    return DiscoveryError("host_key_scan_failed", message, remediation)


def scan_host_keys(
    host: str,
    *,
    port: int = DEFAULT_SSH_PORT,
    timeout: int = 5,
    runner: Runner = subprocess.run,
) -> list[HostKey]:
    """Fetch at least one SSH host key of a node with ``ssh-keyscan``.

    Errors never quote the command output, which the remote host controls.
    """
    argv = keyscan_command(host, port=port, timeout=timeout)
    target = known_hosts_host(host, port)
    try:
        # ssh-keyscan opens one connection per key type, so its cap exceeds -T.
        completed = run_captured(runner, argv, timeout=timeout * 4 + 5)
    except FileNotFoundError as exc:
        raise _scan_failed(
            "The ssh-keyscan tool was not found on this computer.",
            "Install the OpenSSH client tools and try again.",
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise _scan_failed(
            f"Timed out reading SSH host keys from {target}.",
            "Check that the node is powered on and reachable, then retry.",
        ) from exc
    except OSError as exc:
        raise _scan_failed(
            "The ssh-keyscan tool could not be started.",
            "Check the local OpenSSH installation and try again.",
        ) from exc
    keys = parse_keyscan_output(completed.stdout, host, port)
    if not keys:
        raise _scan_failed(
            f"No supported SSH host keys were received from {target}.",
            f"Check that the node is reachable and sshd listens on port {port}.",
        )
    return keys


@dataclass(frozen=True)
class KnownHostEntry:
    """One key recorded for a host in the operator's own ``known_hosts``."""

    key_type: str
    fingerprint_sha256: str
    revoked: bool = False


def known_hosts_lookup_command(
    host: str, port: int, known_hosts_path: Path
) -> list[str]:
    """Return the read-only ``ssh-keygen -F`` argv, which also matches hashed names."""
    if not known_hosts_path.is_absolute():
        raise DiscoveryError(
            "invalid_known_hosts_path", "The known_hosts path must be absolute."
        )
    token = known_hosts_host(host, port)
    return ["ssh-keygen", "-F", token, "-f", str(known_hosts_path)]


def parse_known_hosts_lookup(text: str) -> list[KnownHostEntry]:
    """Return the distinct keys in ``ssh-keygen -F`` output.

    The host field, possibly hashed, is ignored: ``ssh-keygen`` matched it.
    """
    entries: list[KnownHostEntry] = []
    for line in text.splitlines():
        fields = line.split()
        revoked = fields[:1] == ["@revoked"]
        entry = _host_key_entry(fields[1:] if revoked else fields)
        if entry is not None:
            _hosts, key_type, blob = entry
            entries.append(KnownHostEntry(key_type, fingerprint(blob), revoked))
    return list(dict.fromkeys(entries))


def user_known_host_keys(
    host: str,
    port: int = DEFAULT_SSH_PORT,
    *,
    known_hosts_path: Path,
    runner: Runner = subprocess.run,
) -> list[KnownHostEntry] | None:
    """Read the keys the operator's ``known_hosts`` records for ``host:port``.

    Empty when the file or the host is absent, None when the lookup could not run.
    """
    argv = known_hosts_lookup_command(host, port, known_hosts_path)
    if not known_hosts_path.is_file():
        return []
    try:
        completed = run_captured(
            runner, argv, timeout=KNOWN_HOSTS_LOOKUP_TIMEOUT_SECONDS
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode == 1:  # host not found
        return []
    if completed.returncode != 0:
        return None
    return parse_known_hosts_lookup(completed.stdout[:MAX_KNOWN_HOSTS_LOOKUP_BYTES])


def known_hosts_status(key: HostKey, recorded: Sequence[KnownHostEntry] | None) -> str:
    """Compare a scanned key with the operator's recorded keys for that host.

    ``mismatch`` means a different key of the same type is recorded, ``absent``
    that none of that type is, and ``unknown`` that the file could not be read.
    """
    if recorded is None:
        return "unknown"
    if any(
        entry.revoked and entry.fingerprint_sha256 == key.fingerprint_sha256
        for entry in recorded
    ):
        return "revoked"
    same_type = [
        entry
        for entry in recorded
        if entry.key_type == key.key_type and not entry.revoked
    ]
    if any(entry.fingerprint_sha256 == key.fingerprint_sha256 for entry in same_type):
        return "match"
    return "mismatch" if same_type else "absent"


def _iter_stored_keys(lines: Iterable[str]) -> Iterator[tuple[str, str, str]]:
    """Yield ``(host token, key type, blob)`` for every host of every unmarked entry.

    A hashed entry yields its ``|1|`` hash, which no validated host can equal.
    """
    for line in lines:
        entry = _host_key_entry(line.split())
        if entry is not None:
            hosts, key_type, blob = entry
            for host in hosts.lower().split(","):
                yield host, key_type, blob


class KnownHostsStore:
    """The controller's own ``known_hosts`` file of approved host keys.

    Lines this class does not understand are preserved. A process-wide lock
    serializes read-modify-write.
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    def _read_lines(self) -> list[str]:
        try:
            with self.path.open("r", encoding="utf-8", errors="replace") as handle:
                data = handle.read(MAX_KNOWN_HOSTS_BYTES + 1)
        except OSError as error:
            if isinstance(error, FileNotFoundError) and not self.path.is_symlink():
                return []
            raise DiscoveryError(
                "invalid_known_hosts_path",
                "The controller known_hosts file or its folder cannot be read.",
                "Give your user account access to both. If known_hosts is a link, "
                "make sure that its target is there.",
            ) from error
        if len(data) > MAX_KNOWN_HOSTS_BYTES:
            raise DiscoveryError(
                "known_hosts_too_large",
                "The controller known_hosts file is unexpectedly large.",
                "Inspect the file and remove stale entries.",
            )
        return data.splitlines()

    def trust(self, keys: Iterable[HostKey]) -> None:
        """Append the keys, which the operator explicitly approved, once each."""
        approved = dict.fromkeys(key.known_hosts_line() for key in keys)
        if not approved:
            return
        with _STORE_LOCK:
            lines = self._read_lines()
            stored = set(_iter_stored_keys(lines))
            additions = [line for line in approved if tuple(line.split()) not in stored]
            if additions:
                write_private_file(
                    self.path,
                    "".join(f"{line}\n" for line in [*lines, *additions]),
                )

    def trusted_keys(self, host: str, port: int = DEFAULT_SSH_PORT) -> list[HostKey]:
        """Return the stored keys whose host token exactly matches ``host:port``."""
        token = known_hosts_host(host, port)
        with _STORE_LOCK:
            lines = self._read_lines()
        keys = [
            HostKey.create(host, port, key_type, blob)
            for stored_host, key_type, blob in _iter_stored_keys(lines)
            if stored_host == token
        ]
        return list(dict.fromkeys(keys))

    def is_trusted(self, key: HostKey) -> bool:
        return key in self.trusted_keys(key.host, key.port)


def ssh_config_path_value(path: str) -> str:
    r"""Encode one file path for a multi-path ``ssh_config`` value.

    Verified with OpenSSH_10.3p1 via ``ssh -G`` (which never connects):

    * ``UserKnownHostsFile`` splits on unquoted whitespace, so a path such as
      ``.../Application Support/...`` must be double-quoted. Unquoted, each part
      counts as a file, and ssh refuses more than 32 (``too many
      userknownhostsfile entries``).
    * Inside double quotes, ``\"`` and ``\\`` are escapes; ``#`` and ``'`` are
      literal.
    * ``%`` starts a TOKENS expansion and must be written ``%%``; an unknown
      ``%x`` aborts ssh.
    * ``${NAME}`` is always expanded from the environment and has no escape, so
      such a path is refused.
    """
    if not path or "${" in path or any(ord(c) < 0x20 or ord(c) == 0x7F for c in path):
        raise DiscoveryError(
            "invalid_known_hosts_path",
            "The known_hosts path cannot be passed safely to ssh.",
            "Use a path without control characters or '${'.",
        )
    escaped = path.replace("%", "%%")
    if _PLAIN_CONFIG_PATH_RE.fullmatch(path):
        return escaped
    return '"' + escaped.replace("\\", "\\\\").replace('"', '\\"') + '"'


def ssh_known_hosts_options(store_path: Path) -> tuple[str, ...]:
    """Return ssh ``-o`` argv pairs for strict checking against approved keys.

    With ``StrictHostKeyChecking=yes`` ssh never adds or accepts an unknown or
    changed key; overriding ``UserKnownHostsFile`` also disables OpenSSH's
    automatic ``UpdateHostKeys``.
    """
    if not store_path.is_absolute():
        raise DiscoveryError(
            "invalid_known_hosts_path", "The known_hosts store path must be absolute."
        )
    return (
        "-o",
        f"UserKnownHostsFile={USER_KNOWN_HOSTS_FILE} "
        + ssh_config_path_value(str(store_path)),
        "-o",
        "StrictHostKeyChecking=yes",
    )
