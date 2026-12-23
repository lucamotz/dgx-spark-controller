# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Read-only launch gates for single-unit and cluster-recipe profiles.

Each gate is one shell test whose result the remote script prints as
``CHECK_<name>=ok|failed``. The memory gate is deferred while a resident
deployment occupies the node: the orchestrator proves the memory release after
its targeted stop instead.
"""

from __future__ import annotations

import shlex
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from controller.operations import DeploymentSpec, NodeAssignment
from controller.transport.base import NodeObservation, PreflightCheck
from controller.transport.managed_config import (
    ClusterScriptRecipe,
    required_mapping,
    required_string,
)
from controller.transport.script_output import (
    UnreadableOutput,
    decode_b64,
    parse_fields,
    required_int,
)
from controller.transport.ssh import SSHExecutionError, SSHExecutor

# Written by the recipe renderer for a working directory that is no git checkout.
RECIPE_COMMIT_FILE = ".dgx-controller-recipe-commit"

# "degraded" only means that some unrelated user unit failed; the manager can
# still start and track transient units.
USER_MANAGER_CHECK = (
    'case "$(systemctl --user is-system-running 2>/dev/null)" in '
    "running|degraded) true ;; *) false ;; esac"
)
_SWAP_USED_REPORT = (
    "awk '/^SwapTotal:/ {total=$2} "
    '/^SwapFree:/ {print "SWAP_USED=" (total-$2) * 1024}\' /proc/meminfo'
)

Observe = Callable[[str], NodeObservation]
# The URL root of a deployment, by node and deployment ID.
EndpointRoot = Callable[[str, str], str]
_Checks = list[tuple[str, str]]


def unit_preflight(
    executor: SSHExecutor, observe: Observe, node_id: str, spec: DeploymentSpec
) -> tuple[PreflightCheck, ...]:
    """Check the pinned launch script, runtime build and model files of a unit."""
    runner = required_mapping(spec.profile, "runner")
    artifact = required_mapping(spec.profile, "artifact")
    runtime = required_mapping(spec.profile, "runtime")
    safety = required_mapping(spec.profile, "safety")
    checks = _unit_checks(runner, artifact, runtime)
    max_swap = int(safety.get("maximum_swap_used_bytes") or 0)
    executable = shlex.quote(required_string(runtime, "executable_path"))
    fields = _run_checks(
        executor,
        node_id,
        [
            "set +e",
            "export LC_ALL=C",
            f"runtime_version=$({executable} --version 2>&1 | head -3)",
            *_check_lines(checks),
            "printf '%s\\n' "
            '"RUNTIME_VERSION_B64=$(printf \'%s\' "$runtime_version" | base64 -w0)"',
            _SWAP_USED_REPORT,
        ],
        timeout_seconds=30,
    )
    if isinstance(fields, PreflightCheck):
        return (fields,)
    results = _check_results(
        checks,
        fields,
        "Correct the reviewed profile or remote installation before retrying.",
    )
    version_text = decode_b64(fields.get("RUNTIME_VERSION_B64", ""))
    for check_name, profile_key, kind in (
        ("runtime_revision", "build_revision", "revision"),
        ("runtime_commit", "build_commit", "commit"),
    ):
        expected = str(runtime.get(profile_key) or "")
        if expected:
            results.append(
                PreflightCheck(
                    check_name,
                    expected in version_text,
                    f"runtime reports {version_text or 'no version'}",
                    f"Install the profile-pinned llama.cpp {kind} or "
                    "intentionally revise the profile.",
                )
            )
    results.append(
        _memory_check(
            observe(node_id),
            spec.minimum_free_memory_bytes,
            "Stop the resident deployment and verify memory recovery before launch.",
        )
    )
    if max_swap:
        results.append(
            _swap_check(
                fields,
                max_swap,
                "Allow the node to recover or reboot it before loading "
                "another large model.",
            )
        )
    return tuple(results)


def cluster_preflight(
    executor: SSHExecutor,
    observe: Observe,
    endpoint_root: EndpointRoot,
    node_id: str,
    spec: DeploymentSpec,
    assignment: NodeAssignment,
    recipe: ClusterScriptRecipe,
) -> tuple[PreflightCheck, ...]:
    """Check a cluster rank's recipe revision, image pin, model files and port."""
    artifact = required_mapping(spec.profile, "artifact")
    safety = required_mapping(spec.profile, "safety")
    checks = _cluster_checks(recipe, assignment, artifact)
    port = recipe.endpoint_port if assignment.role == "head" else None
    port_is_free = f"test -z \"$(ss -ltnH 'sport = :{port}' 2>/dev/null)\""
    fields = _run_checks(
        executor,
        node_id,
        [
            "set +e",
            "export LC_ALL=C",
            *_check_lines(checks),
            *_check_lines([("port_free", port_is_free)] if port else []),
            "printf 'RECIPE_COMMIT_B64=%s\\n' "
            "\"$(printf '%s' \"${revision:-}\" | base64 | tr -d '\\n')\"",
            _SWAP_USED_REPORT,
        ],
        timeout_seconds=45,
    )
    if isinstance(fields, PreflightCheck):
        return (fields,)
    observed_commit = decode_b64(fields.get("RECIPE_COMMIT_B64", "")) or "unavailable"
    results = _check_results(
        checks,
        fields,
        "Restore the exact reviewed recipe, model files, environment, "
        "or image pin before retrying.",
        messages={
            "recipe_commit": f"recipe commit observed {observed_commit}, "
            f"expected {recipe.expected_recipe_commit}"
        },
    )
    observation = observe(node_id)
    if port:
        results.append(_port_check(fields, observation, endpoint_root, port))
    results.append(
        _memory_check(
            observation,
            spec.minimum_free_memory_bytes,
            "Recover the profile-required memory on both nodes before launch.",
        )
    )
    results.append(
        _swap_check(
            fields,
            int(safety.get("maximum_swap_used_bytes") or 0),
            "Allow swap to recover before launch.",
        )
    )
    return tuple(results)


def _unit_checks(
    runner: Mapping[str, Any], artifact: Mapping[str, Any], runtime: Mapping[str, Any]
) -> _Checks:
    script_path = required_string(runner, "script_path")
    expected_hash = required_string(runner, "expected_sha256")
    expected_mode = str(runner.get("expected_mode") or "0644").lstrip("0") or "0"
    script_size = int(runner.get("expected_size_bytes") or 0)
    runtime_path = required_string(runtime, "executable_path")
    primary_path = required_string(artifact, "primary_path")
    primary_size = int(artifact.get("primary_size_bytes") or 0)
    checks = [
        *_pinned_script_checks("script", script_path, expected_hash),
        ("script_mode", _stat_check("%a", script_path, expected_mode)),
        ("runtime_executable", f"test -x {shlex.quote(runtime_path)}"),
        ("primary_model", f"test -r {shlex.quote(primary_path)}"),
        ("user_manager", USER_MANAGER_CHECK),
    ]
    if script_size:
        checks.append(("script_size", _stat_check("%s", script_path, script_size)))
    if primary_size:
        checks.append(
            ("primary_model_size", _stat_check("%s", primary_path, primary_size))
        )
    return checks + _readable_file_checks(_required_files(artifact))


def _cluster_checks(
    recipe: ClusterScriptRecipe, assignment: NodeAssignment, artifact: Mapping[str, Any]
) -> _Checks:
    """The gates of one rank.

    A node that launches (the head, or every rank of a per-node recipe) also
    needs the pinned scripts, the operator environment and a user manager.
    """
    working_directory = shlex.quote(recipe.working_directory)
    commit_file = shlex.quote(f"{recipe.working_directory}/{RECIPE_COMMIT_FILE}")
    required_files = _required_files(artifact)
    checks = [
        (
            "recipe_commit",
            f"revision=$(git -C {working_directory} rev-parse HEAD "
            f'2>/dev/null || true); if [ -z "$revision" ] && [ -r {commit_file} ]; '
            f"then revision=$(cat {commit_file}); fi; "
            f'test "$revision" = {shlex.quote(recipe.expected_recipe_commit)}',
        ),
        (
            "image_digest",
            f"docker image inspect {shlex.quote(recipe.image_digest)} >/dev/null",
        ),
        *_readable_file_checks(required_files),
    ]
    manifest_sha256 = str(artifact.get("manifest_sha256") or "")
    if manifest_sha256 and required_files:
        checks.append(
            ("manifest_hash", _sha256_check(required_files[-1], manifest_sha256))
        )
    if assignment.role == "head" or recipe.per_node:
        environment_path = shlex.quote(recipe.environment_path)
        checks += [
            *_pinned_script_checks(
                "start_script", recipe.start_script_path, recipe.start_sha256
            ),
            *_pinned_script_checks(
                "stop_script", recipe.stop_script_path, recipe.stop_sha256
            ),
            ("environment_source", f"test -r {environment_path}"),
            ("environment_overlay_directory", f"test -w {working_directory}"),
            ("user_manager", USER_MANAGER_CHECK),
        ]
    return checks


def _required_files(artifact: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(str(path) for path in artifact.get("required_files") or ())


def _stat_check(field: str, path: str, expected: str | int) -> str:
    return (
        f'test "$(stat -c {field} {shlex.quote(path)})" = {shlex.quote(str(expected))}'
    )


def _sha256_check(path: str, expected: str) -> str:
    return (
        f'test "$(sha256sum {shlex.quote(path)} | '
        f"awk '{{print $1}}')\" = {shlex.quote(expected)}"
    )


def _pinned_script_checks(prefix: str, path: str, sha256: str) -> _Checks:
    """A script must be readable, parse as Bash and carry its reviewed hash."""
    return [
        (f"{prefix}_readable", f"test -r {shlex.quote(path)}"),
        (f"{prefix}_syntax", f"bash -n {shlex.quote(path)}"),
        (f"{prefix}_hash", _sha256_check(path, sha256)),
    ]


def _readable_file_checks(paths: Sequence[str]) -> _Checks:
    return [
        (f"model_file_{index + 1}", f"test -r {shlex.quote(path)}")
        for index, path in enumerate(paths)
    ]


def _check_lines(checks: _Checks) -> list[str]:
    lines: list[str] = []
    for name, command in checks:
        lines.extend(
            [
                f"if {command}; then",
                f"  printf '%s\\n' {shlex.quote('CHECK_' + name + '=ok')}",
                "else",
                f"  printf '%s\\n' {shlex.quote('CHECK_' + name + '=failed')}",
                "fi",
            ]
        )
    return lines


def _run_checks(
    executor: SSHExecutor,
    node_id: str,
    lines: Sequence[str],
    *,
    timeout_seconds: float,
) -> dict[str, str] | PreflightCheck:
    """Run the gate script; an SSH failure becomes the one failed gate."""
    script = "\n".join(lines) + "\n"
    try:
        result = executor.run_script(
            node_id, script, timeout_seconds=timeout_seconds, check=True
        )
    except SSHExecutionError as exc:
        return PreflightCheck(
            "ssh_reachable",
            False,
            str(exc),
            "Restore SSH connectivity before changing the active model.",
        )
    return parse_fields(result.stdout)


def _check_results(
    checks: _Checks,
    fields: Mapping[str, str],
    remediation: str,
    *,
    messages: Mapping[str, str] | None = None,
) -> list[PreflightCheck]:
    results: list[PreflightCheck] = []
    for name, _command in checks:
        passed = fields.get("CHECK_" + name) == "ok"
        default = f"{name.replace('_', ' ')} {'verified' if passed else 'failed'}"
        results.append(
            PreflightCheck(
                name, passed, (messages or {}).get(name, default), remediation
            )
        )
    return results


def _memory_check(
    observation: NodeObservation, required_free_bytes: int, remediation: str
) -> PreflightCheck:
    deferred = observation.is_process_running and (
        observation.managed or bool(observation.active_alias)
    )
    if not observation.reachable:
        return PreflightCheck("memory", False, observation.message, remediation)
    return PreflightCheck(
        "memory",
        deferred or observation.free_memory_bytes >= required_free_bytes,
        "memory check deferred until resident deployment stops"
        if deferred
        else f"available memory is {observation.free_memory_bytes} bytes",
        remediation,
    )


def _port_check(
    fields: Mapping[str, str],
    observation: NodeObservation,
    endpoint_root: EndpointRoot,
    port: int,
) -> PreflightCheck:
    """Find a server that the observations do not show, such as one without a GPU.

    This is an early warning, not a gate: vLLM cannot start on a port in use.
    """
    # A resident deployment on this port stops first, and the conflict check
    # names a workload that is not managed. Without an observation it could be
    # either, and the memory check already says why there is none.
    deferred = not observation.reachable or (
        observation.is_process_running
        and (
            not observation.deployment_id
            or endpoint_root(observation.node_id, observation.deployment_id).endswith(
                f":{port}"
            )
        )
    )
    free = fields.get("CHECK_port_free") == "ok"
    return PreflightCheck(
        "port_free",
        deferred or free,
        "port check deferred while another workload may hold the port"
        if deferred
        else f"port {port} is {'free' if free else 'in use by another server'}",
        f"Stop the server that listens on port {port} of the node, then retry.",
    )


def _swap_check(
    fields: Mapping[str, str], max_swap_bytes: int, remediation: str
) -> PreflightCheck:
    try:
        swap_used = required_int(fields, "SWAP_USED")
    except UnreadableOutput as error:
        return PreflightCheck("swap_bound", False, str(error), remediation)
    return PreflightCheck(
        "swap_bound",
        swap_used <= max_swap_bytes,
        f"swap used is {swap_used} bytes",
        remediation,
    )
