# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Locate, validate, or generate the SSH client key used to reach a node.

Safety boundary: this module never opens a private key. It inspects private keys
only through ``stat`` and reads the sibling ``.pub`` file. Passwords stay with the
human: the operator authorizes a key on a node by running ``copy_id_command`` in
their own terminal.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import shlex
import stat
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from controller.discovery.commands import Runner, run_captured
from controller.discovery.hostkeys import (
    decode_public_key_blob,
    validate_host,
    validate_port,
)
from controller.discovery.network import DiscoveryError
from controller.domain import DEFAULT_SSH_PORT
from controller.paths import xdg_base_dir

NVIDIA_SYNC_KEY_NAME = "nvsync.key"
CONTROLLER_KEY_NAME = "id_ed25519"
SOURCE_NVIDIA_SYNC = "nvidia-sync"
SOURCE_SSH_DIR = "ssh-dir"
SOURCE_CONTROLLER = "controller"
MAX_PUBLIC_KEY_BYTES = 16 * 1024
KEYGEN_TIMEOUT_SECONDS = 30

_USERNAME_RE = re.compile(r"[a-z_][a-z0-9_-]{0,31}")
_KEY_TYPE_RE = re.compile(r"[a-z0-9][a-z0-9@.+-]{0,63}")
_PUBLIC_KEY_LINE_RE = re.compile(
    r"(?P<type>[a-z0-9][a-z0-9@.+-]{0,63}) (?P<blob>[A-Za-z0-9+/]+={0,2})"
    r"(?: (?P<comment>[^\x00-\x1f\x7f]*))?"
)
_SKIPPED_SSH_PREFIXES = ("known_hosts", "authorized_keys")
_SKIPPED_SSH_NAMES = frozenset({"config", "environment", "rc"})


@dataclass(frozen=True)
class KeyCandidate:
    """A private key file the operator may select; never holds key material."""

    id: str
    path: str
    display_path: str
    source: str
    has_public_key: bool
    key_type: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _display_path(path: Path, home: Path) -> str:
    """Return ``~/...`` for paths inside ``home``, else the absolute path."""
    pairs = [(path, home)]
    with contextlib.suppress(OSError, RuntimeError):
        pairs.append((path.resolve(), home.resolve()))
    for candidate, base in pairs:
        if candidate.is_relative_to(base):
            return "~/" + candidate.relative_to(base).as_posix()
    return str(path)


def _public_key_path(private_key_path: Path) -> Path:
    return Path(f"{private_key_path}.pub")


def _read_public_key_type(public_path: Path) -> str | None:
    try:
        with public_path.open("rb") as handle:
            data = handle.read(MAX_PUBLIC_KEY_BYTES)
    except OSError:
        return None
    fields = data.decode("utf-8", errors="replace").split(maxsplit=1)
    if not fields or not _KEY_TYPE_RE.fullmatch(fields[0]):
        return None
    return fields[0]


def _key_candidate(path: Path, source: str, home: Path) -> KeyCandidate | None:
    """Describe a private key file using only ``stat`` and its ``.pub`` sibling.

    ``path`` keeps the location as found (as ``ssh -i`` would use it); the id
    and deduplication use the fully resolved path.
    """
    absolute = Path(os.path.abspath(path))
    try:
        resolved = absolute.resolve()
        status = resolved.stat()
    except (OSError, RuntimeError):
        return None
    if not stat.S_ISREG(status.st_mode):
        return None
    public_path = _public_key_path(absolute)
    has_public_key = public_path.is_file()
    return KeyCandidate(
        id=hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:12],
        path=str(absolute),
        display_path=_display_path(absolute, home),
        source=source,
        has_public_key=has_public_key,
        key_type=_read_public_key_type(public_path) if has_public_key else None,
    )


def nvidia_sync_key_paths(
    *,
    home: Path | None = None,
    platform: str | None = None,
    env: Mapping[str, str] | None = None,
) -> list[Path]:
    """Return where NVIDIA Sync may keep the key it generates when it pairs a Spark.

    The paths are in preference order and need not exist.
    """
    user_home = home or Path.home()
    system = sys.platform if platform is None else platform
    environment = os.environ if env is None else env
    suffix = Path("NVIDIA", "Sync", "config", NVIDIA_SYNC_KEY_NAME)
    if system == "darwin":
        return [user_home / "Library" / "Application Support" / suffix]

    bases = [
        xdg_base_dir(environment, "XDG_CONFIG_HOME"),
        user_home / ".config",
        xdg_base_dir(environment, "XDG_DATA_HOME"),
        user_home / ".local" / "share",
    ]
    return [base / suffix for base in dict.fromkeys(bases) if base is not None]


def _ssh_dir_keys(ssh_dir: Path, home_resolved: Path) -> list[Path]:
    """Return the files in ``ssh_dir`` that have a ``.pub`` sibling, by name.

    A symlink that leaves the home directory is skipped.
    """
    try:
        names = sorted(os.listdir(ssh_dir))
    except OSError:
        return []
    available = set(names)
    keys: list[Path] = []
    for name in names:
        if (
            name.endswith(".pub")
            or name.startswith(_SKIPPED_SSH_PREFIXES)
            or name in _SKIPPED_SSH_NAMES
            or f"{name}.pub" not in available
        ):
            continue
        path = ssh_dir / name
        try:
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                if not path.resolve().is_relative_to(home_resolved):
                    continue
            elif not stat.S_ISREG(mode):
                continue
        except (OSError, RuntimeError):
            continue
        keys.append(path)
    return keys


def find_key_candidates(
    *,
    home: Path | None = None,
    platform: str | None = None,
    env: Mapping[str, str] | None = None,
    controller_key_dir: Path | None = None,
) -> list[KeyCandidate]:
    """List selectable private keys without reading any private key contents.

    NVIDIA Sync keys come first, then ``~/.ssh``, then the controller's own key.
    """
    user_home = home or Path.home()
    try:
        home_resolved = user_home.resolve()
    except (OSError, RuntimeError):
        return []
    sources: list[tuple[Path, str]] = [
        (path, SOURCE_NVIDIA_SYNC)
        for path in nvidia_sync_key_paths(home=user_home, platform=platform, env=env)
    ]
    sources += [
        (path, SOURCE_SSH_DIR)
        for path in _ssh_dir_keys(user_home / ".ssh", home_resolved)
    ]
    if controller_key_dir is not None:
        sources.append((controller_key_dir / CONTROLLER_KEY_NAME, SOURCE_CONTROLLER))
    found: dict[str, KeyCandidate] = {}
    for path, source in sources:
        candidate = _key_candidate(path, source, user_home)
        if candidate is not None:
            # The id hashes the resolved path, so one file is listed once.
            found.setdefault(candidate.id, candidate)
    return list(found.values())


def _generation_failed(message: str, remediation: str = "") -> DiscoveryError:
    return DiscoveryError("ssh_key_generation_failed", message, remediation)


def _run_keygen(runner: Runner, private_path: Path) -> None:
    argv = ["ssh-keygen", "-q", "-t", "ed25519", "-N", ""]
    argv += ["-C", "dgx-spark-controller", "-f", str(private_path)]
    try:
        # With stdin at EOF, ssh-keygen answers "no" to any overwrite prompt.
        completed = run_captured(runner, argv, timeout=KEYGEN_TIMEOUT_SECONDS)
    except FileNotFoundError as exc:
        raise _generation_failed(
            "The ssh-keygen tool was not found on this computer.",
            "Install the OpenSSH client tools and try again.",
        ) from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise _generation_failed("The ssh-keygen tool did not complete.") from exc
    if completed.returncode != 0:
        raise _generation_failed(
            f"The ssh-keygen tool exited with status {completed.returncode}."
        )


def _check_generated_pair(private_path: Path) -> None:
    """Require both key files, and mode 0600 on the private one."""
    try:
        status = os.lstat(private_path)
    except OSError as exc:
        raise _generation_failed("The ssh-keygen tool did not create the key.") from exc
    if not stat.S_ISREG(status.st_mode) or not _public_key_path(private_path).is_file():
        raise _generation_failed("The ssh-keygen tool did not create the key pair.")
    if stat.S_IMODE(status.st_mode) != 0o600:
        raise DiscoveryError(
            "ssh_key_permissions",
            f"{private_path} was created with unexpected permissions.",
            f"Run: chmod 600 {shlex.quote(str(private_path))}",
        )


def generate_key(
    directory: Path,
    *,
    runner: Runner = subprocess.run,
    home: Path | None = None,
) -> KeyCandidate:
    """Create a passphrase-less ed25519 key pair; an existing file is never replaced.

    ``home`` only shortens the ``display_path``.
    """
    if not directory.is_absolute():
        raise DiscoveryError(
            "invalid_ssh_key_path", "The key directory must be absolute."
        )
    private_path = directory / CONTROLLER_KEY_NAME
    if os.path.lexists(private_path) or os.path.lexists(_public_key_path(private_path)):
        raise DiscoveryError(
            "ssh_key_exists",
            f"{private_path} already exists and will not be overwritten.",
            "Select the existing key instead.",
        )
    if not directory.exists():
        directory.mkdir(mode=0o700, parents=True)
        os.chmod(directory, 0o700)
    elif not directory.is_dir():
        raise DiscoveryError("invalid_ssh_key_path", f"{directory} is not a directory.")
    _run_keygen(runner, private_path)
    _check_generated_pair(private_path)
    candidate = _key_candidate(private_path, SOURCE_CONTROLLER, home or Path.home())
    if candidate is None:
        raise _generation_failed("The generated key cannot be inspected.")
    return candidate


def public_key_text(private_key_path: Path) -> str:
    """Return the validated line in ``<private_key_path>.pub``, the only file read."""
    public_path = _public_key_path(private_key_path)
    try:
        status = public_path.stat()
    except OSError as exc:
        raise DiscoveryError(
            "public_key_missing",
            f"{public_path.name} was not found next to the private key.",
            "Recreate it with: ssh-keygen -y -f <private key> > <private key>.pub",
        ) from exc
    if not stat.S_ISREG(status.st_mode):
        raise DiscoveryError(
            "public_key_missing", f"{public_path.name} is not a regular file."
        )
    invalid = DiscoveryError(
        "public_key_invalid", f"{public_path.name} is not a valid public key."
    )
    if status.st_size > MAX_PUBLIC_KEY_BYTES:
        raise invalid
    try:
        with public_path.open("rb") as handle:
            line = handle.read(MAX_PUBLIC_KEY_BYTES + 1).decode("utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise invalid from exc
    match = _PUBLIC_KEY_LINE_RE.fullmatch(line)
    if match is None:
        raise invalid
    try:
        decode_public_key_blob(match.group("blob"), match.group("type"))
    except DiscoveryError as exc:
        raise invalid from exc
    return line


def validate_username(value: str) -> str:
    """Return ``value`` if it is a POSIX-style login name."""
    if not isinstance(value, str) or not _USERNAME_RE.fullmatch(value):
        raise DiscoveryError(
            "invalid_ssh_user",
            "User names use a-z, 0-9, '_' and '-', starting with a letter or '_'.",
        )
    return value


def copy_id_command(
    user: str, host: str, private_key_path: Path, *, port: int = DEFAULT_SSH_PORT
) -> str:
    """Return the shell-quoted ``ssh-copy-id`` command for the operator to run.

    The controller never runs it, because it asks for the account password.
    """
    login = validate_username(user)
    target = validate_host(host)
    argv = ["ssh-copy-id", "-i", str(_public_key_path(private_key_path))]
    if validate_port(port) != DEFAULT_SSH_PORT:
        argv += ["-p", str(port)]
    argv.append(f"{login}@{target}")
    return shlex.join(argv)
