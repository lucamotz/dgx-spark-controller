# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Exact process ownership through named, transient ``systemd --user`` units."""

from __future__ import annotations

import re
import shlex
from collections.abc import Mapping
from dataclasses import dataclass

from controller.domain import SHA256_RE
from controller.transport.base import CommandResult, LogChunk, clamp_log_lines
from controller.transport.cluster_scripts import verified_script_prologue
from controller.transport.ssh import SSH_FAILED, SSHExecutionError, SSHExecutor

UNIT_RE = re.compile(r"dgx-model-[a-z0-9][a-z0-9-]{0,62}\Z")
RECIPE_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,95}\Z")

# systemd kills a unit that ignores a stop at the stop timeout. The script waits
# longer, so that it sees the unit end.
_STOP_GRACE_SECONDS = 3


@dataclass(frozen=True)
class ScriptUnitRecipe:
    """One reviewed launch script and its pinned hash."""

    id: str
    script_path: str
    sha256: str
    timeout_stop_seconds: int

    def __post_init__(self) -> None:
        if not RECIPE_RE.fullmatch(self.id):
            raise ValueError(f"invalid recipe id: {self.id!r}")
        if not self.script_path.startswith("/"):
            raise ValueError("remote script path must be absolute")
        if not SHA256_RE.fullmatch(self.sha256):
            raise ValueError(
                "recipe sha256 must be 64 lowercase hexadecimal characters"
            )
        if self.timeout_stop_seconds <= 0:
            raise ValueError("recipe stop timeout must be positive")


class SystemdUserRunner:
    def __init__(
        self, executor: SSHExecutor, recipes: Mapping[str, ScriptUnitRecipe]
    ) -> None:
        self._executor = executor
        self._recipes = dict(recipes)
        if any(key != recipe.id for key, recipe in self._recipes.items()):
            raise ValueError("recipe registry keys must equal ScriptUnitRecipe.id")

    def _recipe(self, recipe_id: str) -> ScriptUnitRecipe:
        try:
            return self._recipes[recipe_id]
        except KeyError as exc:
            raise ValueError(f"unknown allowlisted recipe: {recipe_id}") from exc

    def start_unit(self, node_id: str, unit_name: str, recipe_id: str) -> CommandResult:
        service = _service_name(unit_name)
        recipe = self._recipe(recipe_id)
        prologue = verified_script_prologue(recipe.script_path, recipe.sha256)
        script = f"""{prologue}unit={shlex.quote(service)}
if systemctl --user is-active --quiet "$unit"; then
  printf '%s\\n' 'already-running'
  exit 0
fi
systemctl --user reset-failed "$unit" 2>/dev/null || true
systemd-run --user --unit={shlex.quote(unit_name)} --collect \\
  --property=KillMode=control-group \\
  --property=Restart=no \\
  --property=TimeoutStopSec={recipe.timeout_stop_seconds} \\
  /bin/bash "$script_path"
"""
        try:
            result = self._executor.run_script(
                node_id, script, timeout_seconds=30, check=False
            )
        except SSHExecutionError as exc:
            return CommandResult(
                False, str(exc), "ssh_execution_failed", answer_lost=True
            )
        if not result.ok:
            return CommandResult(
                False,
                result.detail,
                "unit_start_failed",
                answer_lost=result.returncode == SSH_FAILED,
            )
        return CommandResult(True, result.stdout.strip() or "unit start accepted")

    def stop_unit(
        self,
        node_id: str,
        unit_name: str,
        *,
        timeout_seconds: float,
        force: bool = False,
    ) -> CommandResult:
        service = shlex.quote(_service_name(unit_name))
        request = f"systemctl --user stop --no-block {service}"
        if force:
            request += (
                " && systemctl --user kill --kill-whom=all --signal=KILL " + service
            )
        # `show` prints a state also for a missing unit, and nothing if systemd does
        # not answer. A request that systemd did not accept is sent again.
        script = f"""set -eu
deadline=$((SECONDS + {int(timeout_seconds) + _STOP_GRACE_SECONDS}))
accepted=
while :; do
  if [ -z "$accepted" ]; then
    error=$({{ {request}; }} 2>&1) && accepted=yes
  fi
  state=$(systemctl --user show {service} -p ActiveState --value 2>/dev/null) || true
  case "$state" in inactive|failed) break ;; esac
  if [ "$SECONDS" -ge "$deadline" ]; then
    if [ -z "$state" ]; then
      printf '%s\\n' 'systemd did not answer, so the unit may still run' >&2
      exit 1
    fi
    printf '%s\\n' "$error" 'stop-timeout' >&2
    exit 75
  fi
  sleep 0.2
done
printf '%s\\n' 'stopped'
"""
        try:
            result = self._executor.run_script(
                node_id,
                script,
                timeout_seconds=max(10, timeout_seconds + 5),
                check=False,
            )
        except SSHExecutionError as exc:
            return CommandResult(
                False, str(exc), "ssh_execution_failed", answer_lost=True
            )
        if not result.ok:
            code = (
                "unit_stop_timeout" if result.returncode == 75 else "unit_stop_failed"
            )
            return CommandResult(
                False, result.detail, code, answer_lost=result.returncode == SSH_FAILED
            )
        return CommandResult(True, result.stdout.strip() or "unit stopped")

    def unit_logs(self, node_id: str, unit_name: str, limit: int) -> LogChunk:
        service = shlex.quote(_service_name(unit_name))
        script = (
            "set -eu\n"
            f"journalctl --user --unit={service} --no-pager "
            f"--output=short-iso --lines={clamp_log_lines(limit)} 2>/dev/null || true\n"
        )
        try:
            result = self._executor.run_script(
                node_id, script, timeout_seconds=15, check=False
            )
        except SSHExecutionError as exc:
            return LogChunk((f"log retrieval failed: {exc}",), None)
        return LogChunk(tuple(result.stdout.splitlines()), None)


def _service_name(unit_name: str) -> str:
    if not UNIT_RE.fullmatch(unit_name):
        raise ValueError(f"invalid controller unit name: {unit_name!r}")
    return unit_name + ".service"
