# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""The fixed scripts that remove recipe files and artifacts from a node.

The checks here cover only the shape of a target: a recipe directory is a home
plus the controller subdirectory and a generated profile id, weights are a
model root plus a name :func:`~controller.recipes.render.model_dir_for` could
produce, and an image is a digest-pinned ``vllm/vllm-openai`` reference. That
the model root is configured for the node is checked elsewhere, in
:meth:`controller.recipes.artifacts.ArtifactCandidates.add`; a caller that
removes weights needs both. Each script holds its target as a literal, quoted
path, refuses symlinks, requires the physical path to match, and refuses while
a prepare unit, a container or another profile could still use the target. A
container of the recipe itself that does not run, such as one that a crash left,
does not count: it is removed with the recipe directory.
"""

from __future__ import annotations

import posixpath
import re
import shlex
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from controller.projection import shared_deployment_id
from controller.recipes.render import (
    CACHE_VOLUME,
    MODEL_DIR_RE,
    REMOTE_RECIPES_SUBDIR,
    container_name_for,
    is_generated_profile_id,
    prepare_unit_name,
    working_directory_for,
)
from controller.recipes.spec import IMAGE_REFERENCE_RE
from controller.transport.managed_config import launcher_unit_name
from controller.transport.script_output import parse_fields

DEPLOYMENT_LABEL_KEY = "io.github.dgx-spark-controller.deployment"  # as in start.sh
REMOVAL_STATES = frozenset({"removed", "absent", "refused", "failed"})
_REASON_RE = re.compile(r"[a-z][a-z-]{0,31}\Z")
_PLAIN_ABSOLUTE_RE = re.compile(r"(?:/[A-Za-z0-9._-]+)+\Z")
# ``result`` ends a script with its one machine-readable outcome;
# ``check_target`` refuses a symlink and requires the target's physical path to
# equal the exact expected location.
_PRELUDE = r"""set -u
result() { printf 'RESULT=%s\nREASON=%s\n' "$1" "${2:-}"; exit 0; }
physical() { (cd -P -- "$1" 2>/dev/null && pwd -P); }
check_target() {
  if [ -L "$1" ]; then result refused symlink; fi
  if [ ! -e "$1" ]; then result absent; fi
  if [ ! -d "$1" ]; then result refused not-a-directory; fi
  if [ "$(physical "$1")" != "$2" ]; then result refused symlink; fi
}
no_container() {
  command -v docker >/dev/null 2>&1 || return 0
  names=$(docker ps --all --format '{{.Names}}') || result refused docker-unavailable
  for name in "$@"; do
    if printf '%s\n' "$names" | grep -Fxq -- "$name"; then
      result refused container-exists
    fi
  done
}
docker_ready() {
  command -v docker >/dev/null 2>&1 || result absent no-docker
  docker version --format '{{.Server.Version}}' >/dev/null 2>&1 \
    || result refused docker-unavailable
}
"""


@dataclass(frozen=True)
class RemovalResult:
    """Outcome of one bounded remote removal."""

    state: str  # removed | absent | refused | failed; delete reports add in-use
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.state in {"removed", "absent"}

    @property
    def detail(self) -> str:
        """The reason if the node gave one, otherwise the state."""
        return self.reason or self.state


def parse_removal(text: str) -> RemovalResult:
    """Read the one outcome a removal script reports; anything else is a failure."""
    values = parse_fields(text)
    state = values.get("RESULT", "").strip()
    reason = values.get("REASON", "").strip()
    if state not in REMOVAL_STATES:
        return RemovalResult("failed", "no-result")
    return RemovalResult(state, reason if _REASON_RE.fullmatch(reason) else "")


def _require_plain_path(path: str) -> None:
    if (
        len(path) > 400
        or not _PLAIN_ABSOLUTE_RE.fullmatch(path)
        or any(part in {".", ".."} for part in path.split("/"))
    ):
        raise ValueError("home and model roots must be absolute, plain paths")


def require_recipe_target(home: str, profile_id: str) -> None:
    """Raise ``ValueError`` for anything but a generated recipe directory."""
    _require_plain_path(home)
    if not is_generated_profile_id(profile_id):
        raise ValueError("only generated recipe directories can be removed")


def require_model_target(model_root: str, model_dir: str) -> None:
    """Raise ``ValueError`` for anything but the shape of a model directory.

    ``ArtifactCandidates.add`` checks that the node is configured with
    ``model_root``.
    """
    _require_plain_path(model_root)
    if not MODEL_DIR_RE.fullmatch(model_dir) or ".." in model_dir:
        raise ValueError("only generated model directories can be removed")


def require_image_target(image: str) -> None:
    """Raise ``ValueError`` for anything but a digest-pinned vLLM image."""
    if not IMAGE_REFERENCE_RE.fullmatch(image):
        raise ValueError("only digest-pinned vLLM images can be removed")


def remove_recipe_directory_script(
    home: str, profile_id: str, prepare_id: str | None
) -> str:
    """Remove a recipe directory unless its container runs or its prepare unit exists.

    A container of this deployment that does not run goes too, and so does the unit
    that started it: once the profile is deleted, nothing else would remove them.
    """
    require_recipe_target(home, profile_id)
    directory = working_directory_for(home, profile_id)
    target = shlex.quote(directory)
    relative = shlex.quote(f"{REMOTE_RECIPES_SUBDIR}/{profile_id}")
    deployment = shared_deployment_id(profile_id)
    launcher = shlex.quote(launcher_unit_name(deployment))
    containers = [container_name_for(profile_id)]
    lines = [
        'case "$HOME" in /?*) ;; *) result refused home ;; esac',
        'home=$(physical "$HOME")',
        f'if [ -z "$home" ] || [ "$home" != "$(physical {shlex.quote(home)})" ]; '
        "then result refused home-mismatch; fi",
        f'check_target {target} "$home"/{relative}',
    ]
    if prepare_id:
        unit = shlex.quote(prepare_unit_name(prepare_id))
        containers.append(f"dgxc-prepare-{prepare_id}")
        lines.append(
            f'case "$(systemctl --user show {unit} -p ActiveState --value '
            '2>/dev/null)" in inactive|failed) ;; '
            "'') result refused systemd-unavailable ;; "
            "*) result refused prepare-active ;; esac"
        )
    recipes_root = posixpath.dirname(directory)
    lines += [
        "dead=$(docker ps --all --quiet --no-trunc "
        f"--filter {shlex.quote(f'name=^/{containers[0]}$')} "
        f"--filter {shlex.quote(f'label={DEPLOYMENT_LABEL_KEY}={deployment}')} "
        "--filter status=exited --filter status=created --filter status=dead "
        "2>/dev/null)",
        # Without --force, Docker refuses if it was started in the meantime. The
        # next check then finds it, and also refuses if Docker does not answer.
        'if [ -n "$dead" ]; then docker rm -- "$dead" >/dev/null 2>&1; fi',
        "no_container " + " ".join(shlex.quote(name) for name in containers),
        f"systemctl --user stop --no-block {launcher} >/dev/null 2>&1 || true",
        f"rm -rf -- {target} || result failed rm",
        # Leave no empty controller directories behind the last recipe.
        f"rmdir -- {shlex.quote(recipes_root)} "
        f"{shlex.quote(posixpath.dirname(recipes_root))} 2>/dev/null || true",
        "result removed",
    ]
    return _script(lines)


def remove_model_directory_script(
    model_root: str, model_dir: str, needed_paths: Iterable[str]
) -> str:
    """Remove weights unless something may use them.

    That is a prepare, a running container, or one of ``needed_paths`` that leads
    into the directory under another name, such as through a symlinked model root.
    """
    require_model_target(model_root, model_dir)
    target = shlex.quote(f"{model_root}/{model_dir}")
    name = shlex.quote(model_dir)
    argument = shlex.quote(f"/{model_dir}")
    return _script(
        [
            f"root=$(physical {shlex.quote(model_root)})",
            'if [ -z "$root" ]; then result absent; fi',
            f'check_target {target} "$root"/{name}',
            "refuse_if_needed() {",
            '  for path in "$1" "$(readlink -f -- "$1")"; do',
            '    while [ "$path" != "${path%/*}" ]; do',
            f'      if [ "$path" -ef {target} ]; then result refused in-use; fi',
            "      path=${path%/*}",
            "    done",
            "  done",
            "}",
            *(f"refuse_if_needed {shlex.quote(path)}" for path in sorted(needed_paths)),
            # A prepare may be downloading into this model root right now.
            "prepares=$(systemctl --user list-units --all --no-legend --plain "
            "--state=active,activating 'dgx-prepare-*.service' 2>/dev/null) "
            "|| result refused systemd-unavailable",
            'if [ -n "$prepares" ]; then result refused prepare-active; fi',
            "if command -v docker >/dev/null 2>&1; then",
            "  running=$(docker ps --no-trunc --format '{{.Names}} {{.Command}}') "
            "|| result refused docker-unavailable",
            "  if printf '%s\\n' \"$running\" | grep -q '^dgxc-prepare-'; then "
            "result refused prepare-active; fi",
            # A hand-started container serving these weights also blocks removal.
            f"  if printf '%s\\n' \"$running\" | grep -Fq -- {argument}; then "
            "result refused in-use; fi",
            "fi",
            f"rm -rf -- {target} || result failed rm",
            "result removed",
        ]
    )


def remove_image_script(image: str) -> str:
    """Remove a release image unless a container was created from it."""
    require_image_target(image)
    reference = shlex.quote(image)
    return _script(
        [
            "docker_ready",
            f"docker image inspect {reference} >/dev/null 2>&1 || result absent",
            f"id=$(docker image inspect --format '{{{{.Id}}}}' {reference}) "
            "|| result refused docker-unavailable",
            'users=$(docker ps --all --quiet --filter "ancestor=$id") '
            "|| result refused docker-unavailable",
            'if [ -n "$users" ]; then result refused in-use; fi',
            f"docker image rm -- {reference} >/dev/null 2>&1 || result failed image-rm",
            "result removed",
        ]
    )


def remove_cache_volume_script() -> str:
    """Remove the shared cache volume unless a container uses it."""
    volume = shlex.quote(CACHE_VOLUME)
    return _script(
        [
            "docker_ready",
            f"docker volume inspect {volume} >/dev/null 2>&1 || result absent",
            f"users=$(docker ps --all --quiet --filter volume={volume}) "
            "|| result refused docker-unavailable",
            'if [ -n "$users" ]; then result refused in-use; fi',
            f"docker volume rm -- {volume} >/dev/null 2>&1 || result failed volume-rm",
            "result removed",
        ]
    )


def _script(lines: Sequence[str]) -> str:
    return _PRELUDE + "\n".join(lines) + "\n"
