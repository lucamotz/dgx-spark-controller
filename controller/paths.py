# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Where the controller keeps its local files, and how it writes private ones.

Configuration, data and logs follow the XDG specification on Linux and live in the
user's Library on macOS. ``DGX_CONTROLLER_HOME`` puts all three below one directory,
which isolates tests, containers and development checkouts.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

APP_SLUG = "dgx-spark-controller"
MACOS_APP_NAME = "DGXSparkController"


@dataclass(frozen=True)
class AppPaths:
    """The local directories and the well-known files inside them."""

    config_dir: Path
    data_dir: Path
    log_dir: Path
    home_dir: Path | None = None  # DGX_CONTROLLER_HOME as an absolute path, if set

    @property
    def nodes_file(self) -> Path:
        return self.config_dir / "nodes.json"

    @property
    def local_images_file(self) -> Path:
        """Operator-pinned local vLLM images the recipe builder may build."""
        return self.config_dir / "local-images.json"

    @property
    def build_contexts_root(self) -> Path:
        """The directory every local image build context must lie inside."""
        return self.home_dir or self.config_dir

    @property
    def profiles_dir(self) -> Path:
        """Hand-reviewed profiles, placed here by an operator."""
        return self.config_dir / "profiles"

    @property
    def generated_profiles_dir(self) -> Path:
        """Profiles the recipe builder wrote after a verified prepare."""
        return self.data_dir / "profiles"

    @property
    def recipe_drafts_dir(self) -> Path:
        return self.data_dir / "recipes"

    @property
    def database_path(self) -> Path:
        return self.data_dir / "controller.sqlite3"

    @property
    def known_hosts_file(self) -> Path:
        """Host keys the operator explicitly trusted during onboarding."""
        return self.config_dir / "known_hosts"

    @property
    def ssh_dir(self) -> Path:
        """The key pair the setup wizard generates on request."""
        return self.config_dir / "ssh"

    @property
    def app_log_file(self) -> Path:
        return self.log_dir / "controller-app.log"

    def ensure(self) -> AppPaths:
        """Create the missing directories, private to this user."""
        for directory in (
            self.config_dir,
            self.data_dir,
            self.log_dir,
            self.profiles_dir,
            self.generated_profiles_dir,
            self.recipe_drafts_dir,
        ):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        return self


def list_json_files(directory: Path) -> list[Path]:
    """The JSON files in ``directory``, sorted.

    Hidden files are left out: a process killed in ``write_private_file`` leaves
    one. Raises ``OSError`` if the directory is missing or cannot be listed, which
    ``Path.glob`` would hide.
    """
    return [
        directory / name
        for name in sorted(os.listdir(directory))
        if name.endswith(".json") and not name.startswith(".")
    ]


def is_listed(path: Path) -> bool:
    """Whether ``path``, from ``list_json_files``, was not deleted since.

    Also true for a link to a missing file and if the directory cannot be listed
    any more, which ``Path.exists`` would call missing.
    """
    try:
        return path in list_json_files(path.parent)
    except OSError:
        return True


def write_private_file(path: Path, payload: str) -> None:
    """Atomically replace ``path`` with ``payload``, readable only by this user.

    The data reaches the disk before the rename, and a failed write leaves neither
    a partial nor a temporary file behind.
    """
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=f".{path.stem}-", suffix=path.suffix, dir=path.parent
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)
        raise


def write_private_json(path: Path, document: object) -> None:
    """Write ``document`` as indented JSON with :func:`write_private_file`."""
    write_private_file(path, json.dumps(document, indent=2) + "\n")


def xdg_base_dir(environment: Mapping[str, str], name: str) -> Path | None:
    """Return ``$name``, or None if empty or relative, which XDG says to ignore."""
    raw = environment.get(name, "").strip()
    return Path(raw) if raw and Path(raw).is_absolute() else None


def resolve_app_paths(
    *,
    env: Mapping[str, str] | None = None,
    platform: str | None = None,
    home: Path | None = None,
) -> AppPaths:
    """Return the local storage layout for this user and operating system."""
    environment = os.environ if env is None else env
    system = sys.platform if platform is None else platform
    user_home = Path.home() if home is None else home

    override = environment.get("DGX_CONTROLLER_HOME", "").strip()
    if override:
        root = Path(override).expanduser().absolute()
        return AppPaths(
            config_dir=root / "config",
            data_dir=root / "data",
            log_dir=root / "logs",
            home_dir=root,
        )

    if system == "darwin":
        support = user_home / "Library" / "Application Support" / MACOS_APP_NAME
        return AppPaths(
            config_dir=support / "config",
            data_dir=support / "data",
            log_dir=user_home / "Library" / "Logs" / MACOS_APP_NAME,
        )

    local = user_home / ".local"
    config_home = xdg_base_dir(environment, "XDG_CONFIG_HOME") or user_home / ".config"
    data_home = xdg_base_dir(environment, "XDG_DATA_HOME") or local / "share"
    state_home = xdg_base_dir(environment, "XDG_STATE_HOME") or local / "state"
    return AppPaths(
        config_dir=config_home / APP_SLUG,
        data_dir=data_home / APP_SLUG,
        log_dir=state_home / APP_SLUG / "logs",
    )
