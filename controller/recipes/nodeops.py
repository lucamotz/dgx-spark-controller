# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Remote primitives used to prepare and delete generated recipes on nodes.

Preparation never touches a running model: it installs controller-owned files
into a per-recipe directory, runs the pinned ``prepare.sh`` in a named
``systemd --user`` unit, and reads back a ``KEY=value`` status file. All remote
scripts are fixed templates whose interpolated values are shell-quoted and come
from a validated draft. :mod:`controller.recipes.removal_scripts` holds those
that delete.

A local image is built only on the head, from the pinned archive streamed into
``docker build`` on top of the digest-pinned base, and reaches each worker as
``docker save`` streamed into ``docker load`` over the controller's two SSH
sessions. Both stop as soon as the prepare is cancelled.
"""

from __future__ import annotations

import base64
import hashlib
import re
import shlex
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from controller.domain import DIGEST_RE
from controller.recipes.removal_scripts import (
    RemovalResult,
    parse_removal,
    remove_cache_volume_script,
    remove_image_script,
    remove_model_directory_script,
    remove_recipe_directory_script,
)
from controller.recipes.render import prepare_unit_name
from controller.transport.base import CommandResult
from controller.transport.script_output import decode_b64, parse_fields
from controller.transport.ssh import (
    MAX_REMOTE_SCRIPT_BYTES,
    SSHExecutionError,
    SSHExecutor,
)

# Leaves time for a slow last "docker rm" within the script's SSH limit of 60 seconds.
PREPARE_STOP_SECONDS = 30
# Pulling the base release and copying the built image move many gigabytes.
IMAGE_TRANSFER_TIMEOUT_SECONDS = 2 * 3600
USER_RE = re.compile(r"[a-z_][a-z0-9_.-]{0,31}\Z")
FILE_NAME_RE = re.compile(r"[A-Za-z0-9._-]{1,80}\Z")
STATUS_KEYS = frozenset(
    {
        "STATE",
        "STEP",
        "MESSAGE",
        "MEM_TOTAL",
        "HOME_DIR",
        "IMAGE_ID",
        "VLLM_VERSION",
        "MANIFEST_PATH",
        "MANIFEST_SHA256",
    }
)


@dataclass(frozen=True)
class PrepareStatus:
    """Latest reported state of one node's prepare unit."""

    state: str  # running | succeeded | failed | absent | unknown
    step: str = ""
    message: str = ""
    facts: Mapping[str, str] = field(default_factory=dict)
    downloaded_bytes: int | None = None


@dataclass(frozen=True)
class LingerStatus:
    """Whether a node's ``systemd --user`` manager outlives SSH sessions."""

    user: str
    value: str  # "yes", "no", or "" when loginctl could not tell

    @property
    def enabled(self) -> bool:
        return self.value == "yes"


class RecipeNodeOps(Protocol):
    def remote_home(self, node_id: str) -> str: ...

    def check_linger(self, node_id: str) -> LingerStatus: ...

    def install_files(
        self, node_id: str, directory: str, files: Mapping[str, tuple[bytes, int]]
    ) -> CommandResult: ...

    def start_prepare(
        self, node_id: str, directory: str, prepare_id: str
    ) -> CommandResult: ...

    def prepare_status(
        self, node_id: str, directory: str, prepare_id: str, model_path: str
    ) -> PrepareStatus: ...

    def stop_prepare(self, node_id: str, prepare_id: str) -> CommandResult: ...

    def build_image(
        self,
        node_id: str,
        base_image: str,
        image: str,
        dockerfile: str,
        archive: bytes,
        stop: Callable[[], bool],
    ) -> CommandResult: ...

    def image_content(self, node_id: str, image: str) -> str | None: ...

    def copy_image(
        self,
        source_node_id: str,
        target_node_id: str,
        image: str,
        stop: Callable[[], bool],
    ) -> CommandResult: ...

    def remove_recipe_directory(
        self,
        node_id: str,
        home: str,
        profile_id: str,
        *,
        prepare_id: str | None = None,
    ) -> RemovalResult: ...

    def remove_model_directory(
        self,
        node_id: str,
        model_root: str,
        model_dir: str,
        needed_paths: Iterable[str],
    ) -> RemovalResult: ...

    def remove_image(self, node_id: str, image: str) -> RemovalResult: ...

    def remove_cache_volume(self, node_id: str) -> RemovalResult: ...


def parse_linger(text: str) -> LingerStatus:
    """Read ``USER=`` and ``LINGER=`` lines; unknown values become empty."""
    values = parse_fields(text)
    user = values.get("USER", "").strip()
    linger = values.get("LINGER", "").strip().lower()
    return LingerStatus(
        user=user if USER_RE.fullmatch(user) else "",
        value=linger if linger in {"yes", "no"} else "",
    )


def parse_status(text: str) -> tuple[dict[str, str], str]:
    """Return the last value per allowlisted key and the last state."""
    values = {
        key: value[:500]
        for key, value in parse_fields(text).items()
        if key in STATUS_KEYS
    }
    return values, values.get("STATE", "")


class SSHRecipeNodeOps:
    """Runs the fixed scripts over the configured SSH executor."""

    def __init__(self, executor: SSHExecutor) -> None:
        self._executor = executor

    def remote_home(self, node_id: str) -> str:
        result = self._executor.run_script(
            node_id, 'printf "%s\\n" "$HOME"\n', timeout_seconds=15, check=True
        )
        home = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
        if not re.fullmatch(r"/[A-Za-z0-9._/-]{0,200}", home):
            raise SSHExecutionError(
                f"node {node_id} reported an unsupported home directory"
            )
        return home

    def check_linger(self, node_id: str) -> LingerStatus:
        script = """set -u
user=$(id -un)
printf 'USER=%s\\n' "$user"
printf 'LINGER=%s\\n' "$(loginctl show-user "$user" -p Linger --value 2>/dev/null)"
"""
        result = self._executor.run_script(
            node_id, script, timeout_seconds=15, check=True
        )
        return parse_linger(result.stdout)

    def install_files(
        self, node_id: str, directory: str, files: Mapping[str, tuple[bytes, int]]
    ) -> CommandResult:
        require_recipe_directory(directory)
        lines = [
            "set -eu",
            "umask 077",
            f"directory={shlex.quote(directory)}",
            'install -d -m 700 "$directory"',
        ]
        for name, (content, mode) in sorted(files.items()):
            if not FILE_NAME_RE.fullmatch(name) or name in {".", ".."}:
                raise ValueError(f"invalid recipe file name {name!r}")
            digest = hashlib.sha256(content).hexdigest()
            payload = base64.b64encode(content).decode("ascii")
            lines.extend(
                [
                    f'tmp=$(mktemp "$directory/.{name}.XXXXXX")',
                    f"printf '%s' {shlex.quote(payload)} | base64 -d > \"$tmp\"",
                    'test "$(sha256sum "$tmp" | awk \'{print $1}\')" = '
                    f"{shlex.quote(digest)}",
                    f'chmod {mode:o} "$tmp"',
                    f'mv -f "$tmp" "$directory/{name}"',
                ]
            )
        return self._command(
            node_id,
            "\n".join(lines) + "\n",
            timeout_seconds=60,
            code="recipe_install_failed",
            failure="recipe files could not be installed",
            success=f"installed {len(files)} recipe files",
            errors=(SSHExecutionError, ValueError),
        )

    def start_prepare(
        self, node_id: str, directory: str, prepare_id: str
    ) -> CommandResult:
        require_recipe_directory(directory)
        unit = prepare_unit_name(prepare_id)
        script = f"""set -eu
directory={shlex.quote(directory)}
unit={shlex.quote(unit)}
test -r "$directory/prepare.sh"
bash -n "$directory/prepare.sh"
test -r "$directory/prepare-{prepare_id}.env"
systemctl --user reset-failed "$unit" >/dev/null 2>&1 || true
systemd-run --user --unit "$unit" --collect \\
  --setenv=PREPARE_ENV="$directory/prepare-{prepare_id}.env" \\
  /bin/bash "$directory/prepare.sh"
"""
        return self._command(
            node_id,
            script,
            timeout_seconds=30,
            code="prepare_start_failed",
            failure="prepare unit did not start",
            success="prepare unit started",
        )

    def prepare_status(
        self, node_id: str, directory: str, prepare_id: str, model_path: str
    ) -> PrepareStatus:
        require_recipe_directory(directory)
        require_recipe_directory(model_path)
        unit = prepare_unit_name(prepare_id)
        script = f"""set -u
status={shlex.quote(f"{directory}/prepare-{prepare_id}.status")}
active=$(systemctl --user show {shlex.quote(unit)} -p ActiveState --value 2>/dev/null)
printf 'UNIT_ACTIVE=%s\\n' "$active"
printf 'DOWNLOADED=%s\\n' \\
  "$(du -sb {shlex.quote(model_path)} 2>/dev/null | awk '{{print $1}}')"
if [ -r "$status" ]; then
  printf 'STATUS_B64=%s\\n' "$(tail -c 16384 "$status" | base64 -w0)"
fi
"""
        try:
            result = self._executor.run_script(
                node_id, script, timeout_seconds=30, check=True
            )
        except SSHExecutionError as error:
            return PrepareStatus("unknown", message=str(error))
        fields = parse_fields(result.stdout)
        status_text = decode_b64(fields.get("STATUS_B64", ""))
        values, state = parse_status(status_text)
        unit_state = fields.get("UNIT_ACTIVE", "")
        unit_active = unit_state in {"active", "activating"}
        if not unit_state and state not in {"succeeded", "failed"}:
            state = "unknown"  # systemd did not answer, so the unit may still run
        elif not status_text:
            state = "running" if unit_active else "absent"
        elif state == "running" and not unit_active:
            state = "failed"
            values.setdefault(
                "MESSAGE", "prepare unit exited without reporting a result"
            )
        downloaded = fields.get("DOWNLOADED", "")
        return PrepareStatus(
            state=state or "unknown",
            step=values.get("STEP", ""),
            message=values.get("MESSAGE", ""),
            facts=values,
            downloaded_bytes=int(downloaded) if downloaded.isdecimal() else None,
        )

    def stop_prepare(self, node_id: str, prepare_id: str) -> CommandResult:
        unit = prepare_unit_name(prepare_id)
        # The download ignores SIGTERM and "docker run" waits for it, so a blocking
        # stop would last until systemd kills the unit after 90 seconds. Removing
        # the container ends both. Look twice: a "docker run" that was just killed
        # may have asked Docker for a container that appears a moment later. Docker or
        # systemd not answering is no proof that anything is gone.
        script = f"""set -u
unit={shlex.quote(unit)}
container={shlex.quote(f"dgxc-prepare-{prepare_id}")}
systemctl --user stop --no-block "$unit" >/dev/null 2>&1 || true
deadline=$((SECONDS + {PREPARE_STOP_SECONDS}))
gone=0
while [ "$SECONDS" -lt "$deadline" ]; do
  docker rm --force "$container" >/dev/null 2>&1 || true
  active=$(systemctl --user show "$unit" -p ActiveState --value 2>/dev/null)
  case "$active" in
    inactive|failed) gone=$((gone + 1)) ;;
    *) gone=0 ;;
  esac
  found=$(docker ps --all --quiet --filter "name=^/$container\\$" 2>/dev/null) \\
    || gone=0
  if [ -n "$found" ]; then gone=0; fi
  if [ "$gone" -ge 2 ]; then exit 0; fi
  sleep 1
done
exit 1
"""
        return self._command(
            node_id,
            script,
            timeout_seconds=60,
            code="prepare_stop_failed",
            failure="prepare unit or its container is still present",
            success="prepare unit stopped",
            report_stderr=False,
        )

    def build_image(
        self,
        node_id: str,
        base_image: str,
        image: str,
        dockerfile: str,
        archive: bytes,
        stop: Callable[[], bool],
    ) -> CommandResult:
        """Build ``image`` from ``archive`` unless the tag exists.

        A tag names its pinned inputs, and profiles of earlier prepares pin its
        image ID, so it is never rebuilt.
        """
        script = f"""set -eu
image={shlex.quote(image)}
if docker image inspect "$image" >/dev/null 2>&1; then exit 0; fi
docker pull --quiet {shlex.quote(base_image)} >/dev/null
docker build --quiet --tag "$image" --file {shlex.quote(dockerfile)} - >/dev/null
"""
        return self._stream(
            [(node_id, f"bash -c {shlex.quote(script)}")],
            archive,
            stop,
            code="image_build_failed",
            failure="the local image did not build",
            success="local image built",
        )

    def image_content(self, node_id: str, image: str) -> str | None:
        """Digest of ``image``'s layer diff IDs, environment and user, or None.

        Unlike the image ID, it is the same in the containerd and the overlay2
        image store. The whole config is not hashed, because its JSON form
        differs between Docker CLI versions.
        """
        script = f"""content=$(docker image inspect --format \\
  '{{{{json .RootFS.Layers}}}} {{{{json .Config.Env}}}} {{{{json .Config.User}}}}' \\
  {shlex.quote(image)} 2>/dev/null) || exit 0
printf '%s' "$content" | sha256sum
"""
        result = self._executor.run_script(
            node_id, script, timeout_seconds=30, check=True
        )
        value = "sha256:" + result.stdout.split(" ", 1)[0]
        return value if DIGEST_RE.fullmatch(value) else None

    def copy_image(
        self,
        source_node_id: str,
        target_node_id: str,
        image: str,
        stop: Callable[[], bool],
    ) -> CommandResult:
        return self._stream(
            [
                (source_node_id, f"docker save {shlex.quote(image)}"),
                (target_node_id, "docker load --quiet >/dev/null"),
            ],
            b"",
            stop,
            code="image_copy_failed",
            failure="the local image could not be copied",
            success="local image copied",
        )

    def remove_recipe_directory(
        self,
        node_id: str,
        home: str,
        profile_id: str,
        *,
        prepare_id: str | None = None,
    ) -> RemovalResult:
        script = remove_recipe_directory_script(home, profile_id, prepare_id)
        return self._remove(node_id, script, timeout_seconds=120)

    def remove_model_directory(
        self,
        node_id: str,
        model_root: str,
        model_dir: str,
        needed_paths: Iterable[str],
    ) -> RemovalResult:
        script = remove_model_directory_script(model_root, model_dir, needed_paths)
        if len(script.encode()) > MAX_REMOTE_SCRIPT_BYTES:
            return RemovalResult("refused", "too-many-paths")
        return self._remove(node_id, script, timeout_seconds=600)

    def remove_image(self, node_id: str, image: str) -> RemovalResult:
        return self._remove(node_id, remove_image_script(image), timeout_seconds=300)

    def remove_cache_volume(self, node_id: str) -> RemovalResult:
        return self._remove(node_id, remove_cache_volume_script(), timeout_seconds=60)

    def _command(
        self,
        node_id: str,
        script: str,
        *,
        timeout_seconds: float,
        code: str,
        failure: str,
        success: str,
        errors: tuple[type[Exception], ...] = (SSHExecutionError,),
        report_stderr: bool = True,
    ) -> CommandResult:
        """Run one fixed script and reduce its outcome to a redacted result."""
        try:
            result = self._executor.run_script(
                node_id, script, timeout_seconds=timeout_seconds, check=False
            )
        except errors as error:
            return CommandResult(False, str(error), code)
        if not result.ok:
            message = result.stderr.strip() if report_stderr else ""
            return CommandResult(False, message or failure, code)
        return CommandResult(True, success)

    def _stream(
        self,
        stages: list[tuple[str, str]],
        data: bytes,
        stop: Callable[[], bool],
        *,
        code: str,
        failure: str,
        success: str,
    ) -> CommandResult:
        """Run one fixed SSH pipeline and reduce its outcome to a result."""
        try:
            result = self._executor.pipeline(
                stages,
                data=data,
                timeout_seconds=IMAGE_TRANSFER_TIMEOUT_SECONDS,
                stop=stop,
            )
        except SSHExecutionError as error:
            return CommandResult(False, str(error), code)
        if not result.ok:
            return CommandResult(False, failure, code)
        return CommandResult(True, success)

    def _remove(
        self, node_id: str, script: str, *, timeout_seconds: float
    ) -> RemovalResult:
        try:
            result = self._executor.run_script(
                node_id, script, timeout_seconds=timeout_seconds, check=False
            )
        except (SSHExecutionError, ValueError):
            return RemovalResult("failed", "unreachable")
        if not result.ok:
            return RemovalResult("failed", "script-failed")
        return parse_removal(result.stdout)


def require_recipe_directory(path: str) -> None:
    if not re.fullmatch(r"/[A-Za-z0-9._/-]{1,400}", path) or "/../" in f"{path}/":
        raise ValueError("recipe directories must be absolute, plain paths")
