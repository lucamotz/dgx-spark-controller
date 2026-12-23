# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""The two read-only observation probes of a node and the parsers of their output.

The unit probe covers the node: the controller's ``dgx-model-*`` unit, a legacy
model process, its endpoint, memory, and GPU workloads no recipe owns. The
cluster probe covers one recipe's container, ownership marker and launcher
unit. Ownership is never inferred from a port or a process name alone.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from controller.transport.base import NodeObservation, UnitState
from controller.transport.cluster_scripts import LEGACY_MARKER_ROOT, MARKER_ROOT
from controller.transport.managed_config import (
    DEPLOYMENT_ID_RE,
    ClusterScriptRecipe,
    ManagedSSHNode,
)
from controller.transport.script_output import (
    decode_b64,
    parse_fields,
    parse_int,
    require_tool_answers,
    required_flag,
    required_int,
    required_text,
)
from controller.transport.vllm_identity import (
    command_has_exact_tokens,
    container_environment,
    environment_identity,
)

# One docker or systemd call of a probe. Two slow docker calls still fit the 15
# seconds of its SSH session, and a tool that hangs is named instead of using
# them up.
TOOL_TIMEOUT_SECONDS = 6
DOCKER_SOCKET = "/var/run/docker.sock"

# Runs a query of two docker calls and keeps its output in $answer; fails unless
# docker answered. A container that ends between the calls fails the second one
# (status 1), so the query runs again. A call that timed out (124) does not.
_ASK_DOCKER = """ask_docker() {
  answer=
  command -v docker >/dev/null 2>&1 || return 0
  answer=$("$1") && return 0
  [ $? = 1 ] && answer=$("$1")
}"""
# One line per container for `running_containers`.
_GPU_FORMAT = "|".join(
    [
        "{{.Name}}",
        "{{json .HostConfig.DeviceRequests}}",
        "{{json .HostConfig.Devices}}",
    ]
)
# One value per line, in the order in which `container_details` is read.
_DETAILS_FORMAT = "\n".join(
    [
        "{{.State.Running}}",
        "{{.State.Status}}",
        "{{.State.ExitCode}}",
        "{{.Config.Image}}",
        "{{.Image}}",
        "{{json .Config.Cmd}}",
        "{{json .Config.Env}}",
    ]
)


def unit_observe_script(
    node: ManagedSSHNode, recipes: Sequence[ClusterScriptRecipe]
) -> str:
    """Render the unit probe; ``recipes`` are the cluster recipes on ``node``."""
    root = node.endpoint_root
    known_containers = " ".join(recipe.container_name for recipe in recipes)
    known_ports = " ".join(
        str(port)
        for port in sorted(
            {node.endpoint_port, *(recipe.endpoint_port for recipe in recipes)}
        )
    )
    probe_low, probe_high = node.probe_port_range or (0, 0)
    return f"""set -u
export LC_ALL=C
no_answer=
units=$(timeout {TOOL_TIMEOUT_SECONDS} systemctl --user list-units 'dgx-model-*' \\
  --type=service --all --no-legend --plain 2>/dev/null) || no_answer=systemd
unit=$(printf '%s\\n' "$units" | awk '$3 != "inactive" {{print $1; exit}}')
active=inactive
sub=dead
pid=0
if [ -n "$unit" ]; then
  state=$(timeout {TOOL_TIMEOUT_SECONDS} systemctl --user show "$unit" \\
    -p ActiveState -p SubState -p MainPID 2>/dev/null) || no_answer=systemd
  active=$(printf '%s\\n' "$state" | sed -n 's/^ActiveState=//p')
  sub=$(printf '%s\\n' "$state" | sed -n 's/^SubState=//p')
  pid=$(printf '%s\\n' "$state" | sed -n 's/^MainPID=//p')
fi
legacy_pid=0
if [ "$pid" = 0 ]; then
  legacy_pid=$(pgrep -f {shlex.quote(node.legacy_process_pattern)} 2>/dev/null \\
    | head -1 || true)
  legacy_pid=${{legacy_pid:-0}}
fi
observed_pid=$pid
if [ "$observed_pid" = 0 ]; then observed_pid=$legacy_pid; fi
cmdline=
if [ "$observed_pid" != 0 ] && [ -r "/proc/$observed_pid/cmdline" ]; then
  cmdline=$(tr '\\000' ' ' < "/proc/$observed_pid/cmdline" | base64 -w0)
fi
health=$(curl -sS -o /dev/null -w '%{{http_code}}' --max-time 3 \\
  {shlex.quote(root + node.health_path)} 2>/dev/null || true)
models=$(curl -fsS --max-time 3 {shlex.quote(root + node.models_path)} \\
  2>/dev/null || true)
models_b64=$(printf '%s' "$models" | base64 -w0)
# Foreign GPU workloads: containers with GPU access that no configured recipe
# owns, and host GPU processes outside any container when no unit is observed.
known_containers={shlex.quote(known_containers)}
{_ASK_DOCKER}
running_containers() {{
  ids=$(timeout {TOOL_TIMEOUT_SECONDS} docker ps -q 2>/dev/null) || return
  [ -z "$ids" ] || timeout {TOOL_TIMEOUT_SECONDS} docker inspect \\
    --format {shlex.quote(_GPU_FORMAT)} $ids 2>/dev/null
}}
docker_denied=
if ! ask_docker running_containers; then
  # A node user without access to docker can still run llama.cpp.
  if [ -e {DOCKER_SOCKET} ] && [ ! -w {DOCKER_SOCKET} ]; then
    docker_denied=1
  else
    no_answer="$no_answer docker"
  fi
fi
foreign_containers=$(printf '%s\\n' "$answer" | awk -v known=" $known_containers " '
  /"gpu"|nvidia\\.com\\/gpu|\\/dev\\/nvidia/ {{
    name = $0; sub(/\\|.*/, "", name); sub(/^\\//, "", name)
    if (!index(known, " " name " ")) printf " %s", name
  }}')
host_gpu=
if [ "$observed_pid" = 0 ] && command -v nvidia-smi >/dev/null 2>&1; then
  for gpid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader \\
      2>/dev/null | head -16); do
    case "$gpid" in ''|*[!0-9]*) continue ;; esac
    # A container was judged above, unless docker does not let this user see it.
    if [ -z "$docker_denied" ] \\
      && grep -qsE 'docker|containerd|libpod' "/proc/$gpid/cgroup"; then continue; fi
    comm=$(tr -cd 'A-Za-z0-9._:-' < "/proc/$gpid/comm" 2>/dev/null || true)
    host_gpu="$host_gpu ${{comm:-process}}:$gpid"
  done
fi
foreign_endpoints=
# Observation has a 15 second SSH budget: probe at most six ports, one second
# each, so ports that accept but never answer cannot time the whole call out.
if [ {probe_low} -gt 0 ]; then
  for port in $(ss -ltnH 2>/dev/null | awk -v lo={probe_low} -v hi={probe_high} \\
      '{{n = split($4, a, ":"); p = a[n] + 0; if (p >= lo && p <= hi) print p}}' \\
      | sort -nu | head -6); do
    case " {known_ports} " in *" $port "*) continue ;; esac
    body=$(curl -fsS --connect-timeout 1 --max-time 1 \\
      "http://127.0.0.1:$port/v1/models" 2>/dev/null || true)
    if [ -n "$body" ]; then
      foreign_endpoints="$foreign_endpoints $port=$(printf '%s' "$body" | base64 -w0)"
    fi
  done
fi
mem_total=$(awk '/^MemTotal:/ {{print $2 * 1024}}' /proc/meminfo)
mem_available=$(awk '/^MemAvailable:/ {{print $2 * 1024}}' /proc/meminfo)
swap_total=$(awk '/^SwapTotal:/ {{print $2 * 1024}}' /proc/meminfo)
swap_free=$(awk '/^SwapFree:/ {{print $2 * 1024}}' /proc/meminfo)
printf '%s\\n' \\
  "HOSTNAME=$(hostname)" "UNIT=$unit" "ACTIVE=$active" "SUB=$sub" \\
  "PID=$pid" "LEGACY_PID=$legacy_pid" "CMDLINE_B64=$cmdline" \\
  "HEALTH_CODE=$health" "MODELS_B64=$models_b64" \\
  "MEM_TOTAL=$mem_total" "MEM_AVAILABLE=$mem_available" \\
  "SWAP_TOTAL=$swap_total" "SWAP_FREE=$swap_free" \\
  "FOREIGN_CONTAINERS=$foreign_containers" "HOST_GPU_PROCESSES=$host_gpu" \\
  "FOREIGN_ENDPOINTS=$foreign_endpoints" \\
  "UPTIME_SECONDS=$(cut -d. -f1 /proc/uptime)" "NO_ANSWER=$no_answer"
"""


def parse_unit_observation(node: ManagedSSHNode, output: str) -> NodeObservation:
    """Build the observation of the unit probe; only a live named unit is managed.

    Raises:
        UnreadableOutput: The output lacks a value that a decision rests on.

    """
    fields = parse_fields(output)
    require_tool_answers(fields)
    unit = required_text(fields, "UNIT", may_be_empty=True)
    deployment_id = _deployment_from_unit(unit)
    pid = required_int(fields, "PID")
    legacy_pid = required_int(fields, "LEGACY_PID")
    state = _unit_state(required_text(fields, "ACTIVE"), required_text(fields, "SUB"))
    aliases = _served_aliases(fields)
    managed = bool(
        unit
        and deployment_id
        and pid
        and state in {UnitState.STARTING, UnitState.RUNNING}
    )
    free_memory = required_int(fields, "MEM_AVAILABLE")
    swap_total = parse_int(fields.get("SWAP_TOTAL"))
    swap_free = parse_int(fields.get("SWAP_FREE"))
    foreign_containers = tuple(
        required_text(fields, "FOREIGN_CONTAINERS", may_be_empty=True).split()
    )
    host_gpu_processes = tuple(
        entry.rpartition(":")[0] or entry
        for entry in required_text(
            fields, "HOST_GPU_PROCESSES", may_be_empty=True
        ).split()
    )
    foreign_endpoints = _foreign_endpoints(fields.get("FOREIGN_ENDPOINTS", ""))
    foreign_workload = not managed and bool(
        legacy_pid or foreign_containers or host_gpu_processes
    )
    if foreign_workload and state in {UnitState.STOPPED, UnitState.FAILED}:
        # Report a workload this controller did not start as a running
        # unmanaged process, so that every lifecycle gate refuses to start
        # beside it or to stop it. A failed unit must not hide it.
        state = UnitState.RUNNING
    message = ""
    if foreign_workload and legacy_pid:
        message = "unmanaged model process observed"
    elif foreign_workload:
        message = _foreign_workload_message(
            foreign_containers, host_gpu_processes, foreign_endpoints
        )
    return NodeObservation(
        node_id=node.id,
        reachable=True,
        free_memory_bytes=free_memory,
        unit_state=state,
        deployment_id=deployment_id if managed else None,
        active_alias=aliases[0] if aliases else None,
        served_aliases=aliases,
        endpoint_healthy=required_int(fields, "HEALTH_CODE") == 200,
        managed=managed,
        message=message,
        facts={
            "hostname": fields.get("HOSTNAME", ""),
            "foreign_gpu_containers": foreign_containers,
            "foreign_gpu_processes": host_gpu_processes,
            "foreign_endpoints": {
                str(port): list(served) for port, served in foreign_endpoints.items()
            },
            "unit": unit or None,
            "pid": pid or legacy_pid or None,
            "legacy_pid": legacy_pid or None,
            "process_command": decode_b64(fields.get("CMDLINE_B64", "")) or None,
            "memory_total_bytes": parse_int(fields.get("MEM_TOTAL")),
            "memory_available_bytes": free_memory,
            "swap_total_bytes": swap_total,
            "swap_used_bytes": None
            if swap_total is None or swap_free is None
            else max(0, swap_total - swap_free),
            "uptime_seconds": parse_int(fields.get("UPTIME_SECONDS")),
            "endpoint": node.endpoint_root,
        },
    )


def combine_observations(
    unit: NodeObservation, clusters: Sequence[NodeObservation]
) -> NodeObservation:
    """Return the observation that decides what may happen on the node.

    A failed probe comes first, because it could hide anything. Then comes the
    live runtime; two of them are refused. Then comes any other trace of a
    workload, one of nobody first. A stopped container never hides any of them.
    The ``evidence`` fact keeps what every deployment left on the node.
    """
    for cluster in clusters:
        if not cluster.reachable:
            return cluster
    observations = (*clusters, unit)
    live = _live_runtimes(observations)
    traces = [item for item in observations if item.shows_workload]
    traces.sort(key=lambda item: item.managed)
    shown = (live or traces or observations)[0]
    if len(live) > 1:
        shown = NodeObservation(
            node_id=unit.node_id,
            reachable=True,
            free_memory_bytes=min(item.free_memory_bytes for item in live),
            unit_state=UnitState.RUNNING,
            endpoint_healthy=any(item.endpoint_healthy for item in live),
            managed=False,
            message="multiple model runtimes are active, so ownership is ambiguous",
            facts={"runtimes": [item.facts for item in live]},
        )
    evidence: dict[str, Any] = {}
    for cluster in clusters:
        evidence |= cluster.facts["evidence"]
    return replace(shown, facts={**shown.facts, "evidence": evidence})


def _live_runtimes(observations: Sequence[NodeObservation]) -> list[NodeObservation]:
    """The observations of running processes, one for each container.

    Profiles can share a container name, and then each of them describes the
    same container. The one that owns it speaks for it.
    """
    runtimes: dict[Any, NodeObservation] = {}
    for item in observations:
        # A failed launcher is no process, but its container can still run.
        if item.is_process_running or item.facts.get("container_running"):
            key = item.facts.get("container", id(item))
            known = runtimes.get(key)
            if known is None or (item.managed and not known.managed):
                runtimes[key] = item
    return list(runtimes.values())


def cluster_observe_script(
    recipe: ClusterScriptRecipe, *, is_head: bool, reads_launcher: bool
) -> str:
    """Render the probe of one recipe container and, optionally, its launcher."""
    health_url = f"http://127.0.0.1:{recipe.endpoint_port}{recipe.health_path}"
    models_url = f"http://127.0.0.1:{recipe.endpoint_port}{recipe.models_path}"
    return f"""set -u
export LC_ALL=C
container={shlex.quote(recipe.container_name)}
marker_root={MARKER_ROOT}
owner=$(cat "$marker_root/{recipe.marker_name}" 2>/dev/null || true)
if [ ! -e "$marker_root/{recipe.marker_name}" ]; then
  legacy_root={LEGACY_MARKER_ROOT}
  owner=$(cat "$legacy_root/{recipe.marker_name}" 2>/dev/null || true)
fi
no_answer=
launcher_active=inactive
launcher_sub=dead
launcher_result=
if [ {"1" if reads_launcher else "0"} = 1 ]; then
  launcher=$(timeout {TOOL_TIMEOUT_SECONDS} systemctl --user show \\
    {shlex.quote(recipe.launcher_unit_name)} \\
    -p ActiveState -p SubState -p Result 2>/dev/null) || no_answer=systemd
  launcher_active=$(printf '%s\\n' "$launcher" | sed -n 's/^ActiveState=//p')
  launcher_sub=$(printf '%s\\n' "$launcher" | sed -n 's/^SubState=//p')
  launcher_result=$(printf '%s\\n' "$launcher" | sed -n 's/^Result=//p')
fi
{_ASK_DOCKER}
container_details() {{
  id=$(timeout {TOOL_TIMEOUT_SECONDS} docker ps --all --quiet \\
    --filter "name=^/$container\\$" 2>/dev/null) || return
  [ -z "$id" ] || timeout {TOOL_TIMEOUT_SECONDS} docker inspect \\
    --format {shlex.quote(_DETAILS_FORMAT)} "$id" 2>/dev/null
}}
ask_docker container_details || no_answer="$no_answer docker"
detail() {{ printf '%s\\n' "$answer" | sed -n "$1p"; }}
if [ -z "$answer" ]; then
  printf '%s\\n' 'CONTAINER_PRESENT=0' "OWNER=$owner" \\
    "LAUNCHER_ACTIVE=$launcher_active" "LAUNCHER_SUB=$launcher_sub" \\
    "LAUNCHER_RESULT=$launcher_result" "NO_ANSWER=$no_answer"
  exit 0
fi
health=000
models=
if [ {"1" if is_head else "0"} = 1 ]; then
  health=$(curl -sS -o /dev/null -w '%{{http_code}}' --max-time 3 \
    {shlex.quote(health_url)} 2>/dev/null || true)
  models=$(curl -fsS --max-time 3 {shlex.quote(models_url)} 2>/dev/null || true)
fi
printf '%s\\n' 'CONTAINER_PRESENT=1' "RUNNING=$(detail 1)" \\
  "CONTAINER_STATUS=$(detail 2)" "CONTAINER_EXIT_CODE=$(detail 3)" \\
  "IMAGE=$(detail 4)" "IMAGE_ID=$(detail 5)" \\
  "CMD_B64=$(detail 6 | base64 -w0)" "ENV_B64=$(detail 7 | base64 -w0)" \\
  "OWNER=$owner" "HEALTH_CODE=$health" "NO_ANSWER=$no_answer" \\
  "LAUNCHER_ACTIVE=$launcher_active" "LAUNCHER_SUB=$launcher_sub" \\
  "LAUNCHER_RESULT=$launcher_result" \\
  "MODELS_B64=$(printf '%s' \"$models\" | base64 -w0)" \
  "MEM_AVAILABLE=$(awk '/^MemAvailable:/ {{print $2 * 1024}}' /proc/meminfo)" \
  "SWAP_USED=$(awk '/^SwapTotal:/ {{total=$2}} \
    /^SwapFree:/ {{print (total-$2) * 1024}}' /proc/meminfo)"
"""


def parse_cluster_observation(
    node_id: str,
    recipe: ClusterScriptRecipe,
    output: str,
    *,
    is_head: bool,
    reads_launcher: bool,
) -> NodeObservation | None:
    """Build the observation of a cluster probe; ``None`` when nothing is there.

    Raises:
        UnreadableOutput: The output lacks a value that a decision rests on.

    """
    fields = parse_fields(output)
    require_tool_answers(fields)
    launcher = _launcher_state(fields) if reads_launcher else UnitState.UNKNOWN
    owned = required_text(fields, "OWNER", may_be_empty=True) == recipe.deployment_id
    if not required_flag(fields, "CONTAINER_PRESENT"):
        return _launcher_only_observation(node_id, recipe, launcher) if owned else None
    running = required_flag(fields, "RUNNING")
    aliases = _served_aliases(fields)
    command = decode_b64(fields.get("CMD_B64", ""))
    environment = environment_identity(
        recipe.required_environment,
        container_environment(decode_b64(required_text(fields, "ENV_B64"))),
        command,
    )
    expected_image_id = recipe.required_environment.get(
        "VLLM_HEAD_IMAGE_ID" if is_head else "WORKER_VLLM_IMAGE_ID"
    )
    static_identity_matches = (
        fields.get("IMAGE") == recipe.image_digest
        and (not expected_image_id or fields.get("IMAGE_ID") == expected_image_id)
        and command_has_exact_tokens(command, recipe.required_command_fragments)
    )
    identity_matches = static_identity_matches and environment.matches
    managed = running and owned and identity_matches
    # The launcher can succeed and its detached container exit later. The rank
    # stays STOPPED and unmanaged; only readiness reads this evidence. An absent
    # container proves no exit, so the branch above reports none.
    exited = (
        launcher is UnitState.STOPPED
        and not running
        and fields.get("CONTAINER_STATUS") in {"exited", "dead"}
        and owned
        and identity_matches
    )
    if launcher in {UnitState.FAILED, UnitState.STARTING}:
        unit_state = launcher
    else:
        unit_state = UnitState.RUNNING if running else UnitState.STOPPED
    if managed:
        message = ""
    elif running and identity_matches:
        message = (
            "reviewed cluster identity matches but the controller ownership "
            "marker is missing or mismatched"
        )
    else:
        message = (
            "recognized cluster container ownership or identity does not match "
            "the reviewed recipe"
        )
    # A worker rank serves no model list that could name its alias.
    worker_alias = recipe.expected_alias if running and not is_head else None
    return NodeObservation(
        node_id=node_id,
        reachable=True,
        free_memory_bytes=required_int(fields, "MEM_AVAILABLE"),
        unit_state=unit_state,
        deployment_id=recipe.deployment_id if managed else None,
        active_alias=aliases[0] if aliases else worker_alias,
        served_aliases=aliases,
        endpoint_healthy=required_int(fields, "HEALTH_CODE") == 200,
        managed=managed,
        message=message,
        facts={
            "container": recipe.container_name,
            "evidence": {
                recipe.deployment_id: {
                    "status": fields.get("CONTAINER_STATUS"),
                    "exit_code": parse_int(fields.get("CONTAINER_EXIT_CODE")),
                    "exited": exited,
                    "launcher_failed": launcher is UnitState.FAILED,
                }
            },
            "container_running": running,
            "image": fields.get("IMAGE"),
            "image_id": fields.get("IMAGE_ID"),
            "expected_image_id": expected_image_id,
            "environment_identity_matches": not environment.mismatch_keys,
            "environment_mismatch_keys": environment.mismatch_keys,
            "command_substituted_environment_keys": (
                environment.command_substituted_keys
            ),
            "command_flag_mismatch_keys": environment.command_flag_mismatch_keys,
            "static_identity_matches": static_identity_matches,
            "process_command": command,
            "identity_matches": identity_matches,
            "ownership_matches": owned,
            "launcher_unit": recipe.launcher_unit_name if reads_launcher else None,
            "swap_used_bytes": parse_int(fields.get("SWAP_USED")),
        },
    )


def _launcher_state(fields: Mapping[str, str]) -> UnitState:
    """State of the oneshot launcher unit; ``STOPPED`` means that it succeeded."""
    active = required_text(fields, "LAUNCHER_ACTIVE")
    sub = required_text(fields, "LAUNCHER_SUB")
    result = required_text(fields, "LAUNCHER_RESULT", may_be_empty=True)
    if active == "failed" or result not in {"", "success"}:
        return UnitState.FAILED
    if active != "active":
        return UnitState.UNKNOWN
    if sub != "exited":
        return UnitState.STARTING
    return UnitState.STOPPED if result == "success" else UnitState.UNKNOWN


def _launcher_only_observation(
    node_id: str, recipe: ClusterScriptRecipe, launcher: UnitState
) -> NodeObservation | None:
    """Build the observation of an owned rank with a launcher but no container."""
    if launcher not in {UnitState.FAILED, UnitState.STARTING}:
        return None
    failed = launcher is UnitState.FAILED
    return NodeObservation(
        node_id=node_id,
        reachable=True,
        free_memory_bytes=0,
        unit_state=launcher,
        deployment_id=recipe.deployment_id,
        managed=True,
        message="cluster launcher failed before containers became ready"
        if failed
        else "cluster launcher is starting",
        facts={
            "evidence": {recipe.deployment_id: {"launcher_failed": failed}},
            "launcher_unit": recipe.launcher_unit_name,
        },
    )


def _unit_state(active: str, sub: str) -> UnitState:
    if active == "active" and sub == "running":
        return UnitState.RUNNING
    if active == "activating":
        return UnitState.STARTING
    if active == "deactivating":
        # A stopping process remains live until systemd reports it inactive.
        return UnitState.RUNNING
    if active == "failed":
        return UnitState.FAILED
    return UnitState.STOPPED


def _served_aliases(fields: Mapping[str, str]) -> tuple[str, ...]:
    """The model ids of the observed endpoint; no answer is an empty value."""
    return _model_aliases(
        decode_b64(required_text(fields, "MODELS_B64", may_be_empty=True))
    )


def _model_aliases(payload: str) -> tuple[str, ...]:
    """Return the model ids of a ``/v1/models`` body, which any server may send."""
    try:
        value = json.loads(payload)
    except (ValueError, RecursionError):
        return ()
    rows = value.get("data") if isinstance(value, dict) else None
    if not isinstance(rows, list):
        return ()
    return tuple(
        row["id"]
        for row in rows
        if isinstance(row, dict) and isinstance(row.get("id"), str)
    )


def _foreign_endpoints(raw: str) -> dict[int, tuple[str, ...]]:
    """Parse the ``port=<base64 /v1/models body>`` pairs of the unit probe."""
    endpoints: dict[int, tuple[str, ...]] = {}
    for item in raw.split():
        port, _, payload = item.partition("=")
        aliases = _model_aliases(decode_b64(payload))
        if port.isdecimal() and aliases:
            endpoints[int(port)] = aliases
    return endpoints


def _foreign_workload_message(
    containers: Sequence[str],
    processes: Sequence[str],
    endpoints: Mapping[int, Sequence[str]],
) -> str:
    """Name a GPU workload the controller does not own, without command text."""
    details = []
    if containers:
        details.append("container " + ", ".join(containers[:3]))
    if processes:
        details.append("host process " + ", ".join(processes[:3]))
    details.extend(
        f"serving {', '.join(aliases[:3])} on port {port}"
        for port, aliases in sorted(endpoints.items())[:3]
    )
    return "unmanaged GPU workload observed: " + " · ".join(details)


def _deployment_from_unit(unit: str) -> str | None:
    prefix, suffix = "dgx-model-", ".service"
    if not (unit.startswith(prefix) and unit.endswith(suffix)):
        return None
    value = unit[len(prefix) : -len(suffix)]
    return value if DEPLOYMENT_ID_RE.fullmatch(value) else None
