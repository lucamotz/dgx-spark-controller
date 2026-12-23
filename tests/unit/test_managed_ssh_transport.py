# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

import base64
import contextlib
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import unittest
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from harness import BashExecutor, install_stubs
from transport_specs import (
    HEAD,
    NO_CONTAINER,
    NO_UNIT,
    SINGLE,
    WORKER,
    cluster_recipe,
    cluster_spec,
    per_node_recipe,
    unit_spec,
)

from controller.orchestrator import PreflightFailed
from controller.resources import safe_text
from controller.runners.systemd_user import ScriptUnitRecipe, SystemdUserRunner
from controller.transport.base import (
    CanaryRequest,
    CommandResult,
    NodeObservation,
    UnitState,
    canary_request_for,
    copy_prompt,
    evaluate_canary_response,
)
from controller.transport.managed_ssh import (
    ClusterScriptRecipe,
    ManagedSSHNode,
    ManagedSSHTransport,
)
from controller.transport.preflight_checks import USER_MANAGER_CHECK
from controller.transport.script_output import parse_fields
from controller.transport.ssh import SSHExecution, SSHExecutionError


class StubExecutor:
    def __init__(self, *outputs: str) -> None:
        self.outputs = list(outputs)
        self.scripts: list[str] = []
        self.calls: list[tuple[str, str]] = []

    def run_script(self, node_id, script, *, timeout_seconds, check=False):
        self.scripts.append(script)
        self.calls.append((node_id, script))
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        if isinstance(output, SSHExecution):
            return output
        return SSHExecution(0, output, "")


class StubRunner:
    def __init__(self) -> None:
        self.calls = []

    def start_unit(self, node_id, unit_name, recipe_id):
        self.calls.append(("start", node_id, unit_name, recipe_id))
        return CommandResult(True, "started")

    def stop_unit(self, node_id, unit_name, *, timeout_seconds, force=False):
        self.calls.append(("stop", node_id, unit_name, timeout_seconds, force))
        return CommandResult(True, "stopped")


# Records argv and stdin, writes the canned body to the -o file, and prints
# the -w summary like curl does.
_CANARY_CURL_STUB = """capture=$CANARY_CAPTURE
out=
while [ $# -gt 0 ]; do
  printf '%s\\n' "$1" >> "$capture/argv"
  case "$1" in
    -o) out=$2; printf '%s\\n' "$2" >> "$capture/argv"; shift ;;
  esac
  shift
done
cat > "$capture/stdin"
if [ "$CANARY_STATUS" = 000 ]; then printf '000 0.001'; exit 7; fi
printf '%s' "$CANARY_BODY" > "$out"
printf '%s 0.512' "$CANARY_STATUS"
"""


def _b64(value: str) -> str:
    return base64.b64encode(value.encode()).decode()


def _models_b64(alias: str) -> str:
    return _b64(json.dumps({"data": [{"id": alias}]}))


_CLUSTER_ENVIRONMENT = ["MAX_MODEL_LEN=1048576", "MAX_NUM_SEQS=2"]
# GNU base64 takes -w0; BSD base64 does not, so the stub normalises both.
_BASE64_STUB = (
    'if [ "${1:-}" = -w0 ]; then shift; fi\n/usr/bin/base64 "$@" | tr -d "\\n"'
)


def _observation(*, managed=True, health=200, alias="example-model") -> str:
    models = json.dumps({"data": [{"id": alias}]}) if alias else ""
    unit = "dgx-model-production.service" if managed else ""
    pid = 42 if managed else 0
    legacy = 0 if managed else 99
    return "\n".join(
        [
            "HOSTNAME=spark-a1b2",
            f"UNIT={unit}",
            "ACTIVE=active" if managed else "ACTIVE=inactive",
            "SUB=running" if managed else "SUB=dead",
            f"PID={pid}",
            f"LEGACY_PID={legacy}",
            f"CMDLINE_B64={_b64('/opt/llama-server --alias ' + alias)}",
            f"HEALTH_CODE={health}",
            f"MODELS_B64={_b64(models)}",
            "MEM_TOTAL=130000000000",
            "MEM_AVAILABLE=14000000000",
            "SWAP_TOTAL=17000000000",
            "SWAP_FREE=16500000000",
            "FOREIGN_CONTAINERS=",
            "HOST_GPU_PROCESSES=",
            "FOREIGN_ENDPOINTS=",
            "UPTIME_SECONDS=1234",
            "NO_ANSWER=",
        ]
    )


def _idle_observation(*, health=200, alias="example-model") -> str:
    """Unit probe output of a node without a controller unit or legacy process."""
    return _observation(managed=False, health=health, alias=alias).replace(
        "LEGACY_PID=99", "LEGACY_PID=0"
    )


def _vllm_command(text: str) -> str:
    return json.dumps(["bash", "-lc", text])


_VLLM_COMMAND = _vllm_command(
    "exec /usr/local/bin/vllm --max-model-len 1048576 --max-num-seqs 2"
)


def _cluster_output(
    *,
    command: str = _VLLM_COMMAND,
    environment: Sequence[str] = _CLUSTER_ENVIRONMENT,
    **fields: str,
) -> str:
    """Cluster probe output of a running, owned and healthy recipe container.

    ``fields`` override single probe values.
    """
    values = {
        "CONTAINER_PRESENT": "1",
        "RUNNING": "true",
        "IMAGE": cluster_recipe().image_digest,
        "CMD_B64": _b64(command),
        "ENV_B64": _b64(json.dumps(environment)),
        "OWNER": "dep-cluster-profile",
        "LAUNCHER_ACTIVE": "active",
        "LAUNCHER_SUB": "exited",
        "LAUNCHER_RESULT": "success",
        "HEALTH_CODE": "200",
        "MODELS_B64": _models_b64("cluster-model"),
        "MEM_AVAILABLE": "20000000000",
        "SWAP_USED": "0",
        "NO_ANSWER": "",
        **fields,
    }
    return "\n".join(f"{key}={value}" for key, value in values.items())


def _exited_cluster_output(**changes) -> str:
    """Cluster probe output after the launcher succeeded and its container exited."""
    return _cluster_output(
        **{
            "RUNNING": "false",
            "CONTAINER_STATUS": "exited",
            "CONTAINER_EXIT_CODE": "137",
            "HEALTH_CODE": "000",
            "MODELS_B64": "",
            **changes,
        }
    )


def _identity_recipe(**changes) -> ClusterScriptRecipe:
    """A recipe whose identity is the environment and command of `_cluster_output`."""
    return cluster_recipe(
        **{
            "required_environment": {"MAX_MODEL_LEN": "1048576", "MAX_NUM_SEQS": "2"},
            "required_command_fragments": (
                "/usr/local/bin/vllm",
                "--max-model-len",
                "1048576",
                "--max-num-seqs",
                "2",
            ),
            **changes,
        }
    )


# A second recipe on the same nodes and port, which serves another model.
_OTHER_RECIPE = _identity_recipe(
    profile_id="other-profile",
    deployment_id="dep-other-profile",
    container_name="other-vllm-1",
    expected_alias="other-model",
)
_OTHER_SERVING = _cluster_output(
    OWNER="dep-other-profile", MODELS_B64=_models_b64("other-model")
)
_OTHER_EXITED = _exited_cluster_output(
    OWNER="dep-other-profile", CONTAINER_EXIT_CODE="1"
)


# Probe output of a deployment whose launcher failed before it made a container.
_FAILED_LAUNCH = {
    "CONTAINER_PRESENT": "0",
    "LAUNCHER_ACTIVE": "failed",
    "LAUNCHER_SUB": "failed",
    "LAUNCHER_RESULT": "exit-code",
}


def _observe_in_both_orders(
    first: str,
    other: str,
    *,
    unit: str | None = None,
    node_id: str = "spark-1",
    recipes: Sequence[ClusterScriptRecipe] | None = None,
):
    """Observe a node with two recipes, once in each order of the catalog.

    ``first`` and ``other`` are the probe outputs of the two ``recipes``, by
    default `_identity_recipe` and `_OTHER_RECIPE`; without ``unit`` no systemd
    unit runs.
    """
    unit = unit or _idle_observation(health=0, alias="")
    recipes = recipes or (_identity_recipe(), _OTHER_RECIPE)
    probes = list(zip(recipes, (first, other), strict=True))
    nodes = {node_id: ManagedSSHNode(node_id, "192.0.2.10")}
    for ordered in (probes, probes[::-1]):
        catalog = [recipe for recipe, _ in ordered]
        executor = StubExecutor(unit, *(output for _, output in ordered))
        transport = ManagedSSHTransport(executor, StubRunner(), nodes, catalog)
        yield catalog[0].profile_id, transport.observe(node_id)


def _unit_transport(executor, **node_options):
    """A one-node transport without cluster recipes, plus its stub runner."""
    runner = StubRunner()
    transport = ManagedSSHTransport(
        executor,
        runner,
        {"spark-1": ManagedSSHNode("spark-1", "192.0.2.10", **node_options)},
    )
    return transport, runner


def _cluster_transport(executor, recipe=None):
    """A two-node transport that knows one cluster recipe."""
    return ManagedSSHTransport(
        executor,
        StubRunner(),
        {
            "spark-1": ManagedSSHNode("spark-1", "192.0.2.10"),
            "spark-2": ManagedSSHNode("spark-2", "192.0.2.11"),
        },
        (recipe or _identity_recipe(),),
    )


def _observe_cluster(output: str, recipe=None) -> NodeObservation:
    """Observe the otherwise idle head with ``output`` as its cluster probe."""
    executor = StubExecutor(_idle_observation(health=0, alias=""), output)
    return _cluster_transport(executor, recipe).observe("spark-1")


def _preflight_output(*passed: str, **fields: str) -> str:
    return "\n".join(
        [
            *(f"CHECK_{name}=ok" for name in passed),
            *(f"{key}={value}" for key, value in fields.items()),
        ]
    )


def _with_field(output: str, key: str, value: str | None) -> str:
    """Replace one ``KEY=`` line of a script's output; ``None`` removes it."""
    lines = output.split("\n")
    index = next(i for i, line in enumerate(lines) if line.startswith(f"{key}="))
    lines[index : index + 1] = [] if value is None else [f"{key}={value}"]
    return "\n".join(lines)


def _unreadable_values(*, numbers=(), words=(), may_be_empty=()):
    """Pair each required key with the values that must not count as an answer."""
    yield from ((key, (None, "", "x", "inf", "nan", "-1", "0.5")) for key in numbers)
    yield from ((key, (None, "")) for key in words)
    yield from ((key, (None,)) for key in may_be_empty)


def _docker_stub(*, inspect: str) -> str:
    """A docker that lists one container and runs ``inspect`` to describe it."""
    return f'if [ "$1" = ps ]; then echo c1; exit 0; fi\n{inspect}'


# Reports each line of $ROOT/states once and then stays at the last one. Only a query
# uses up a line. An empty line answers nothing, and `deaf` only the query.
_SYSTEMCTL_STUB = r"""state=$(head -n 1 "$ROOT/states")
silent() { echo 'Failed to connect to bus: No medium found' >&2; exit 1; }
case $2 in
  show | is-active)
    if [ "$(wc -l < "$ROOT/states")" -gt 1 ]; then
      sed 1d "$ROOT/states" > "$ROOT/rest"; mv "$ROOT/rest" "$ROOT/states"
    fi
    [ -n "$state" ] || silent
    [ "$state" != deaf ] || state=active
    if [ "$2" = is-active ]; then [ "$state" = active ] || exit 3; exit 0; fi
    echo "$state" ;;
  *) case $state in '' | deaf) silent ;; esac; echo "$2" >> "$ROOT/heard" ;;
esac"""


def _observe_stubbed_node(
    stubs: dict[str, str],
    *,
    recipes: Sequence[ClusterScriptRecipe] | None = None,
    prelude: str = "",
    swap: int = 8,
    calls: list[str] | None = None,
) -> NodeObservation:
    """Observe a node by running the real probe scripts locally.

    ``stubs`` replace the tools of an idle node, ``prelude`` runs before each
    script, and ``calls`` receives every docker and systemd call. The stubs are
    shell functions, because a program for each call would take ten times as long.
    """
    recipes = (_identity_recipe(),) if recipes is None else recipes
    nodes = {"spark-1": ManagedSSHNode("spark-1", "192.0.2.10")}
    executor = StubExecutor(NO_UNIT, NO_CONTAINER)
    ManagedSSHTransport(executor, StubRunner(), nodes, recipes).observe("spark-1")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        meminfo, log = root / "meminfo", root / "log"
        meminfo.write_text(
            "MemTotal: 125000000 kB\nMemAvailable: 120000000 kB\n"
            f"SwapTotal: {swap} kB\nSwapFree: {swap} kB\n"
        )
        tools = {
            "awk": f"""for arg in "$@"; do last=$arg; done
if [ "$last" = /proc/meminfo ]; then
  # Another locale could print a decimal comma. A child sees only an exported one.
  if [ "$(printenv LC_ALL)" != C ]; then echo 1,28e+11; exit; fi
  set -- "$1" {meminfo}
fi
exec /usr/bin/awk "$@\"""",
            "curl": "for arg; do case $arg in *http_code*) printf 000 ;; esac; done",
            "docker": "",
            "systemctl": """case "$*" in *list-units*) exit 0 ;; esac
printf '%s\\n' ActiveState=inactive SubState=dead MainPID=0 Result=success""",
            "nvidia-smi": "",
            "pgrep": "exit 1",
            "base64": _BASE64_STUB,
            # A stub that exits with 124 stands for a call that ran out of time.
            "timeout": 'shift\n"$@"',
            **stubs,
        }
        for name in ("docker", "systemctl"):
            tools[name] = f'echo "{name} $*" >> {log}\n{tools[name]}'
        functions = "".join(
            f"{name}() (\n{body or ':'}\n)\n" for name, body in tools.items()
        )
        outputs = [
            _run_with_stubs(root, {}, functions + prelude + script)
            for script in executor.scripts
        ]
        if calls is not None:
            calls.extend(log.read_text().splitlines())
    return ManagedSSHTransport(
        StubExecutor(*outputs), StubRunner(), nodes, recipes
    ).observe("spark-1")


def _run_with_stubs(bin_dir: Path, stubs: dict[str, str], script: str) -> str:
    """Run a remote script locally with ``stubs`` in place of the node's tools."""
    # macOS has no timeout command; a stub that exits with 124 stands for a hang.
    install_stubs(bin_dir, {"timeout": 'shift\nexec "$@"', **stubs})
    executor = BashExecutor({"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(bin_dir)})
    return executor.run_script("spark-1", script, timeout_seconds=30).stdout


class ManagedSSHTransportTests(unittest.TestCase):
    def test_observe_requires_named_unit_for_managed_identity(self) -> None:
        transport, _ = _unit_transport(StubExecutor(_observation(managed=True)))
        observed = transport.observe("spark-1")
        self.assertTrue(observed.managed)
        self.assertEqual(observed.deployment_id, "production")
        self.assertEqual(observed.unit_state, UnitState.RUNNING)
        self.assertTrue(observed.ready_for("production", "example-model"))

    def test_unit_without_a_live_process_is_not_managed(self) -> None:
        running = _observation(managed=True)
        for name, output, state in (
            (
                "stopped unit with a stale PID",
                running.replace("=active", "=inactive").replace("=running", "=dead"),
                UnitState.STOPPED,
            ),
            (
                "running unit without a PID",
                running.replace("\nPID=42", "\nPID=0"),
                UnitState.RUNNING,
            ),
        ):
            with self.subTest(name):
                transport, _ = _unit_transport(StubExecutor(output))

                observed = transport.observe("spark-1")

                self.assertEqual(state, observed.unit_state)
                self.assertFalse(observed.managed)
                self.assertIsNone(observed.deployment_id)

    def test_two_active_runtimes_leave_the_node_unmanaged(self) -> None:
        executor = StubExecutor(_observation(managed=True), _cluster_output())

        observed = _cluster_transport(executor).observe("spark-1")

        self.assertEqual(UnitState.RUNNING, observed.unit_state)
        self.assertFalse(observed.managed)
        self.assertIsNone(observed.deployment_id)
        self.assertIn("multiple model runtimes", observed.message)

    def test_an_exited_container_does_not_hide_a_running_recipe(self) -> None:
        other = replace(
            cluster_spec(),
            deployment_id="dep-other-profile",
            expected_alias="other-model",
        )
        for name, exited in (
            ("its port is free", _exited_cluster_output()),
            # Its probe asks the port that the running recipe serves now.
            (
                "its port is in use",
                _exited_cluster_output(
                    HEALTH_CODE="200", MODELS_B64=_models_b64("other-model")
                ),
            ),
        ):
            for order, observed in _observe_in_both_orders(exited, _OTHER_SERVING):
                with self.subTest(name, first=order):
                    self.assertTrue(observed.ready_for_assignment(HEAD, other))
                    self.assertFalse(observed.stopped_for("dep-cluster-profile", 0))

    def test_an_exited_container_does_not_hide_a_model_outside_docker(self) -> None:
        for order, observed in _observe_in_both_orders(
            _exited_cluster_output(), NO_CONTAINER, unit=_observation(managed=True)
        ):
            with self.subTest("a unit of this controller", first=order):
                self.assertTrue(observed.ready_for("production", "example-model"))
        for order, observed in _observe_in_both_orders(
            _exited_cluster_output(), NO_CONTAINER, unit=_idle_observation()
        ):
            with self.subTest("a server without a GPU", first=order):
                self.assertTrue(observed.shows_workload)

    def test_a_failed_probe_of_any_recipe_makes_the_node_unobservable(self) -> None:
        for order, observed in _observe_in_both_orders(_cluster_output(), ""):
            with self.subTest(first=order):
                self.assertFalse(observed.reachable)

    def test_profiles_that_share_a_container_name_see_one_runtime(self) -> None:
        # A candidate and its active profile usually share the name.
        nodes = per_node_recipe().node_environment
        for mode, changes in (
            ("script", {}),
            ("per-node", {"launch_mode": "per-node", "node_environment": nodes}),
        ):
            active = _identity_recipe(**changes)
            candidate = replace(
                active, profile_id="candidate", deployment_id="dep-candidate"
            )
            for rank, output in (
                (HEAD, {}),
                (WORKER, {"HEALTH_CODE": "000", "MODELS_B64": ""}),
            ):
                for order, observed in _observe_in_both_orders(
                    _cluster_output(**output),
                    # The candidate's own marker does not exist.
                    _cluster_output(**{"OWNER": "", **output}),
                    node_id=rank.node_id,
                    recipes=(active, candidate),
                ):
                    with self.subTest(mode, role=rank.role, first=order):
                        self.assertTrue(
                            observed.ready_for_assignment(rank, cluster_spec()),
                            observed.message,
                        )

    def test_one_container_is_one_runtime_whoever_owns_it(self) -> None:
        candidate = _identity_recipe(
            profile_id="candidate", deployment_id="dep-candidate"
        )
        recipes = (_identity_recipe(), candidate)
        both_own = (_cluster_output(), _cluster_output(OWNER="dep-candidate"))
        for order, observed in _observe_in_both_orders(*both_own, recipes=recipes):
            with self.subTest("both own it", first=order):
                self.assertEqual(f"dep-{order}", observed.deployment_id)
        unowned = _cluster_output(OWNER="")
        for order, observed in _observe_in_both_orders(
            unowned, unowned, recipes=recipes
        ):
            with self.subTest("nobody owns it", first=order):
                self.assertTrue(observed.is_process_running)
                self.assertFalse(observed.managed)
                self.assertNotIn("multiple", observed.message)

    def test_a_failed_launch_is_a_runtime_only_with_its_container(self) -> None:
        other = replace(
            cluster_spec(),
            deployment_id="dep-other-profile",
            expected_alias="other-model",
        )
        failed = _cluster_output(**_FAILED_LAUNCH)
        for order, observed in _observe_in_both_orders(failed, _OTHER_SERVING):
            with self.subTest("no container", first=order):
                self.assertTrue(observed.ready_for_assignment(HEAD, other))
        for owner in ("dep-cluster-profile", ""):
            running = _cluster_output(
                **{**_FAILED_LAUNCH, "CONTAINER_PRESENT": "1", "OWNER": owner}
            )
            for order, observed in _observe_in_both_orders(running, _OTHER_SERVING):
                with self.subTest("its container runs", owner=owner, first=order):
                    own = observed.evidence_of("dep-cluster-profile")
                    self.assertTrue(own["launcher_failed"])
                    self.assertFalse(observed.managed)
                    self.assertIn("multiple model runtimes", observed.message)

    def test_a_container_that_loads_after_a_failed_launch_is_a_workload(self) -> None:
        exited = _exited_cluster_output(OWNER="dep-other-profile")
        for owner in ("dep-cluster-profile", ""):
            loading = _cluster_output(
                **{
                    **_FAILED_LAUNCH,
                    "CONTAINER_PRESENT": "1",
                    "OWNER": owner,
                    "HEALTH_CODE": "000",
                    "MODELS_B64": "",
                }
            )
            for order, observed in _observe_in_both_orders(loading, exited):
                with self.subTest(owner=owner, first=order):
                    self.assertTrue(observed.shows_workload)
                    self.assertFalse(observed.stopped_for("another", 0))
                    self.assertEqual(UnitState.FAILED, observed.unit_state)
                    self.assertFalse(
                        observed.ready_for_assignment(HEAD, cluster_spec())
                    )

    def test_a_failed_launch_does_not_hide_a_foreign_server(self) -> None:
        # The exited container's probe finds the server on its own port.
        foreign = _exited_cluster_output(
            OWNER="dep-other-profile",
            HEALTH_CODE="200",
            MODELS_B64=_models_b64("someone"),
        )
        for order, observed in _observe_in_both_orders(
            _cluster_output(**_FAILED_LAUNCH), foreign
        ):
            with self.subTest(first=order):
                self.assertFalse(observed.stopped_for("another", 0))
                self.assertFalse(observed.managed)
                own = observed.evidence_of("dep-cluster-profile")
                self.assertTrue(own["launcher_failed"])

    def test_two_running_recipes_leave_the_node_unmanaged(self) -> None:
        for order, observed in _observe_in_both_orders(
            _cluster_output(), _OTHER_SERVING
        ):
            with self.subTest(first=order):
                self.assertTrue(observed.is_process_running)
                self.assertFalse(observed.managed)
                self.assertIn("multiple model runtimes", observed.message)

    def test_foreign_gpu_container_occupies_an_otherwise_idle_node(self) -> None:
        output = (
            _idle_observation(alias="").replace("HEALTH_CODE=200", "HEALTH_CODE=000")
            + "\nFOREIGN_CONTAINERS= hand-started-vllm"
            + "\nHOST_GPU_PROCESSES="
            + f"\nFOREIGN_ENDPOINTS= 8888={_models_b64('glm-5.3-flash')}"
        )
        transport, _ = _unit_transport(StubExecutor(output))

        observed = transport.observe("spark-1")

        self.assertEqual(UnitState.RUNNING, observed.unit_state)
        self.assertFalse(observed.managed)
        self.assertIsNone(observed.deployment_id)
        # The foreign alias is operator evidence only; it must never defer the
        # memory gate or count toward readiness.
        self.assertIsNone(observed.active_alias)
        self.assertEqual(
            "unmanaged GPU workload observed: container hand-started-vllm · "
            "serving glm-5.3-flash on port 8888",
            observed.message,
        )
        self.assertEqual(
            {"8888": ["glm-5.3-flash"]}, observed.facts["foreign_endpoints"]
        )
        self.assertFalse(observed.stopped_for("anything", 0))

    def test_unreadable_foreign_port_never_frees_the_node(self) -> None:
        for port in ("\u00b2", "9" * 5000):
            with self.subTest(port=port[:3]):
                output = (
                    _idle_observation(health=404, alias="")
                    + "\nFOREIGN_CONTAINERS= hand-started-vllm"
                    + f"\nFOREIGN_ENDPOINTS= {port}={_models_b64('glm-5.3-flash')}"
                )
                transport, _ = _unit_transport(StubExecutor(output))

                observed = transport.observe("spark-1")

                self.assertEqual(UnitState.RUNNING, observed.unit_state)
                self.assertFalse(observed.stopped_for("anything", 0))
                self.assertEqual({}, observed.facts["foreign_endpoints"])

    def test_model_list_that_names_no_model_counts_as_an_empty_one(self) -> None:
        def observe(body: str):
            output = _idle_observation(health=404, alias="").replace(
                "MODELS_B64=", f"MODELS_B64={_b64(body)}"
            )
            output += f"\nFOREIGN_ENDPOINTS= 8001={_b64(body)}"
            transport, _ = _unit_transport(StubExecutor(output))
            return transport.observe("spark-1")

        empty = observe('{"data": []}')
        self.assertEqual((), empty.served_aliases)
        self.assertEqual({}, empty.facts["foreign_endpoints"])
        self.assertFalse(empty.shows_workload)
        for body in (
            '{"object": "list", "data": null}',
            '{"data": 5}',
            '{"data": {"id": "model"}}',
            '{"data": "model"}',
            '{"data": ["model", null, {"id": 3}, {}]}',
            "null",
            "<html></html>",
            "[" * 100_000,
            '{"data": ' + "9" * 5_000 + "}",
        ):
            with self.subTest(body[:40]):
                self.assertEqual(empty, observe(body))

    def test_failed_unit_does_not_hide_a_workload(self) -> None:
        failed = (
            _idle_observation(health=0, alias="")
            .replace("UNIT=", "UNIT=dgx-model-production.service")
            .replace("ACTIVE=inactive", "ACTIVE=failed")
            .replace("SUB=dead", "SUB=failed")
        )
        for key, value, workload in (
            ("LEGACY_PID", "0", False),
            ("LEGACY_PID", "99", True),
            ("FOREIGN_CONTAINERS", " hand-started-vllm", True),
            ("HOST_GPU_PROCESSES", " python3:4242", True),
        ):
            with self.subTest(key=key, value=value):
                output = _with_field(failed, key, value)
                transport, _ = _unit_transport(StubExecutor(output))

                observed = transport.observe("spark-1")

                self.assertFalse(observed.managed)
                self.assertEqual(workload, observed.shows_workload)
                self.assertEqual(not workload, observed.stopped_for("production", 0))
                self.assertEqual(
                    UnitState.RUNNING if workload else UnitState.FAILED,
                    observed.unit_state,
                )

    def test_foreign_container_does_not_change_a_managed_unit(self) -> None:
        output = _with_field(_observation(managed=True), "FOREIGN_CONTAINERS", " glm")
        transport, _ = _unit_transport(StubExecutor(output))

        observed = transport.observe("spark-1")

        self.assertTrue(observed.ready_for("production", "example-model"))
        self.assertEqual("", observed.message)

    def test_host_gpu_process_is_named_without_its_pid(self) -> None:
        output = (
            _idle_observation(alias="")
            + "\nFOREIGN_CONTAINERS="
            + "\nHOST_GPU_PROCESSES= python3:4242"
            + "\nFOREIGN_ENDPOINTS="
        )
        transport, _ = _unit_transport(StubExecutor(output))

        observed = transport.observe("spark-1")

        self.assertEqual(UnitState.RUNNING, observed.unit_state)
        self.assertEqual(("python3",), observed.facts["foreign_gpu_processes"])
        self.assertIn("host process python3", observed.message)

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_user_manager_check_accepts_a_degraded_manager(self) -> None:
        for reported, accepted in (
            ("running", True),
            ("degraded", True),
            ("starting", False),
            ("offline", False),
        ):
            with self.subTest(reported), tempfile.TemporaryDirectory() as directory:
                stub = Path(directory) / "systemctl"
                stub.write_text(f"#!/bin/bash\necho {reported}\nexit 1\n")
                stub.chmod(0o755)
                result = subprocess.run(
                    ["bash", "-c", USER_MANAGER_CHECK],
                    env={"PATH": f"{directory}:/usr/bin:/bin"},
                    check=False,
                )
                self.assertEqual(accepted, result.returncode == 0)

    def test_probe_port_range_must_be_ordered(self) -> None:
        with self.assertRaises(ValueError):
            ManagedSSHNode("spark-1", "192.0.2.10", probe_port_range=(9000, 8000))

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_observe_script_reports_foreign_gpu_workloads(self) -> None:
        executor = StubExecutor(_observation(managed=True))
        transport, _ = _unit_transport(executor, probe_port_range=(8000, 8999))
        transport.observe("spark-1")
        stubs = {
            "docker": """case "$1" in
  ps) printf 'c1\\nc2\\n' ;;
  inspect)
    printf '%s\\n' '/glm|[{"Capabilities":[["gpu"]]}]|[]' '/web|null|[]' \\
      '/cdi|[{"DeviceIDs":["nvidia.com/gpu=all"]}]|[]' \\
      '/raw|null|[{"PathOnHost":"/dev/nvidia0"}]' ;;
esac""",
            "nvidia-smi": "printf '4194301\\n'",
            "ss": "printf '%s\\n' 'LISTEN 0 4096 0.0.0.0:8888 0.0.0.0:*' "
            "'LISTEN 0 4096 0.0.0.0:22 0.0.0.0:*'",
            "curl": """for arg in "$@"; do last=$arg; done
case "$last" in
  *:8888/v1/models) printf '{"data":[{"id":"glm-5.3-flash"}]}' ;;
  *) exit 7 ;;
esac""",
            "systemctl": "exit 0",
            "pgrep": "exit 1",
            "base64": _BASE64_STUB,
        }
        with tempfile.TemporaryDirectory() as directory:
            output = _run_with_stubs(Path(directory), stubs, executor.scripts[0])
        fields = parse_fields(output)
        self.assertEqual(" glm cdi raw", fields["FOREIGN_CONTAINERS"], output)
        self.assertTrue(fields["FOREIGN_ENDPOINTS"].startswith(" 8888="))
        # No container cgroup owns the PID, so it counts as a host GPU process.
        self.assertEqual(" process:4194301", fields["HOST_GPU_PROCESSES"])

    def test_observe_endpoint_probe_is_bounded(self) -> None:
        executor = StubExecutor(_observation(managed=True))
        transport, _ = _unit_transport(executor, probe_port_range=(8000, 8999))
        transport.observe("spark-1")
        listening = " ".join(
            f"'LISTEN 0 4096 0.0.0.0:{port} 0.0.0.0:*'" for port in range(8100, 8110)
        )
        with tempfile.TemporaryDirectory() as directory:
            bin_dir = Path(directory)
            calls = bin_dir / "curl.calls"
            stubs = {
                "ss": f"printf '%s\\n' {listening}",
                "curl": f'printf "%s\\n" "$*" >> {calls}\nexit 28',
                "docker": "exit 1",
                "systemctl": "exit 0",
                "pgrep": "exit 1",
            }
            _run_with_stubs(bin_dir, stubs, executor.scripts[0])
            probes = [call for call in calls.read_text().splitlines() if ":81" in call]
        # Six ports at one second each fit the 15 second observation budget.
        self.assertEqual(6, len(probes))
        for probe in probes:
            self.assertIn("--connect-timeout 1 --max-time 1", probe)

    def test_readiness_rejects_an_extra_served_alias(self) -> None:
        observed = NodeObservation(
            node_id="spark-1",
            reachable=True,
            free_memory_bytes=1,
            unit_state=UnitState.RUNNING,
            deployment_id="production",
            served_aliases=("example-model", "unexpected-model"),
            endpoint_healthy=True,
            managed=True,
        )
        self.assertFalse(observed.ready_for("production", "example-model"))

    def test_legacy_process_is_visible_but_not_adopted(self) -> None:
        transport, _ = _unit_transport(StubExecutor(_observation(managed=False)))
        observed = transport.observe("spark-1")
        self.assertFalse(observed.managed)
        self.assertIsNone(observed.deployment_id)
        self.assertEqual(observed.facts["legacy_pid"], 99)
        self.assertIn("unmanaged", observed.message)

    def test_preflight_defers_memory_when_resident_model_is_observed(self) -> None:
        preflight = _preflight_output(
            "script_readable",
            "script_syntax",
            "script_hash",
            "script_mode",
            "runtime_executable",
            "primary_model",
            "user_manager",
            "script_size",
            "primary_model_size",
            "model_file_1",
            "model_file_2",
            RUNTIME_VERSION_B64=_b64("version: 10036 (3dafb585f)"),
            SWAP_USED="500000000",
        )
        transport, _ = _unit_transport(
            StubExecutor(preflight, _observation(managed=True))
        )
        checks = transport.preflight("spark-1", unit_spec(), SINGLE)
        self.assertTrue(all(check.passed for check in checks))
        memory = next(check for check in checks if check.name == "memory")
        self.assertTrue(memory.message.startswith("memory check deferred"))

    def test_preflight_refuses_a_runtime_of_another_version(self) -> None:
        preflight = _preflight_output(
            RUNTIME_VERSION_B64=_b64("version: 10035 (a1b2c3d4e)")
        )
        transport, _ = _unit_transport(StubExecutor(preflight, _idle_observation()))

        checks = transport.preflight("spark-1", unit_spec(), SINGLE)

        passed = {check.name: check.passed for check in checks}
        self.assertIs(False, passed["runtime_revision"])
        self.assertIs(False, passed["runtime_commit"])

    def test_preflight_enforces_the_swap_limit_of_the_profile(self) -> None:
        for spec, assignment, limit in (
            (unit_spec(), SINGLE, 1024**3),
            (cluster_spec(), WORKER, 1024),
        ):
            for swap_used in (limit, limit + 1):
                with self.subTest(spec.profile_id, swap_used=swap_used):
                    executor = StubExecutor(
                        _preflight_output(SWAP_USED=str(swap_used)),
                        _idle_observation(),
                        NO_CONTAINER,
                    )
                    checks = _cluster_transport(executor).preflight(
                        assignment.node_id, spec, assignment
                    )
                    swap = next(check for check in checks if check.name == "swap_bound")
                    self.assertEqual(swap_used == limit, swap.passed)

    def test_preflight_refuses_swap_and_memory_it_cannot_read(self) -> None:
        spec = replace(unit_spec(), minimum_free_memory_bytes=0)
        for value in (None, "", "inf", "nan", "-1", "x"):
            with self.subTest(value=value):
                report = _with_field(
                    _preflight_output(SWAP_USED="0"), "SWAP_USED", value
                )
                node = _with_field(_idle_observation(), "MEM_AVAILABLE", value)
                transport, _ = _unit_transport(StubExecutor(report, node))
                checks = {
                    check.name: check
                    for check in transport.preflight("spark-1", spec, SINGLE)
                }
                for name, key in (
                    ("swap_bound", "SWAP_USED"),
                    ("memory", "MEM_AVAILABLE"),
                ):
                    self.assertFalse(checks[name].passed)
                    self.assertEqual(
                        f"the node answered without a readable {key}",
                        checks[name].message,
                    )

    def test_start_and_stop_delegate_only_to_derived_named_unit(self) -> None:
        transport, runner = _unit_transport(StubExecutor())
        self.assertTrue(transport.start("spark-1", unit_spec(), SINGLE).ok)
        self.assertTrue(transport.stop("spark-1", "production", timeout_seconds=5).ok)
        self.assertEqual(
            runner.calls,
            [
                ("start", "spark-1", "dgx-model-production", "example"),
                ("stop", "spark-1", "dgx-model-production", 5, False),
            ],
        )

    def test_cluster_observation_requires_marker_image_and_command_identity(
        self,
    ) -> None:
        observed = _observe_cluster(_cluster_output())

        self.assertTrue(observed.managed)
        self.assertTrue(observed.ready_for("dep-cluster-profile", "cluster-model"))

    def test_running_container_without_its_ownership_marker_is_not_adopted(
        self,
    ) -> None:
        for owner in ("", "other-deployment"):
            with self.subTest(owner=owner):
                observed = _observe_cluster(_cluster_output(OWNER=owner))

                self.assertFalse(observed.managed)
                self.assertIsNone(observed.deployment_id)
                self.assertIn("ownership marker is missing", observed.message)

    def test_cluster_observation_rejects_a_misleading_command(self) -> None:
        vllm = "exec /usr/local/bin/vllm"
        for name, command in (
            ("longer value", f"{vllm} --max-model-len 10485760 --max-num-seqs 2"),
            (
                "decoys after the flag and after the command",
                f"{vllm} --max-model-len 4096 --dummy 1048576 --max-num-seqs 2; "
                "echo --max-model-len 1048576",
            ),
            (
                "decoy before the command",
                "echo --max-model-len 1048576; "
                f"{vllm} --max-model-len 4096 --max-num-seqs 2",
            ),
            (
                "decoy in a comment",
                "# --max-model-len 1048576\n"
                f"{vllm} --max-model-len 4096 --max-num-seqs 2",
            ),
            (
                "repeated flag",
                f"{vllm} --max-model-len 1048576 --max-model-len 4096 --max-num-seqs 2",
            ),
        ):
            for environment, mismatch in (
                (_CLUSTER_ENVIRONMENT, ()),
                (["MAX_NUM_SEQS=2"], ("MAX_MODEL_LEN",)),
            ):
                with self.subTest(name, environment=environment):
                    observed = _observe_cluster(
                        _cluster_output(
                            command=_vllm_command(command), environment=environment
                        )
                    )

                    self.assertFalse(observed.managed)
                    self.assertFalse(observed.facts["static_identity_matches"])
                    self.assertEqual(
                        ("MAX_MODEL_LEN",), observed.facts["command_flag_mismatch_keys"]
                    )
                    self.assertEqual(
                        mismatch, observed.facts["environment_mismatch_keys"]
                    )

    def test_cluster_ownership_survives_runtime_directory_loss(self) -> None:
        recipe, spec = cluster_recipe(), cluster_spec()
        executor = StubExecutor(
            *("", "", "", "started"),
            *(_idle_observation(), NO_CONTAINER),
            *("", "stopped", "", ""),
        )
        transport = _cluster_transport(executor, recipe)
        self.assertTrue(transport.start("spark-1", spec, HEAD).ok)
        transport.observe("spark-1")
        self.assertTrue(
            transport.stop("spark-1", spec.deployment_id, timeout_seconds=5).ok
        )
        # Overlay, marker, marker, launch; unit and cluster probe; reset, stop,
        # marker removal on each node.
        write_script, observe_script, remove_script = (
            executor.scripts[index] for index in (1, 5, 8)
        )
        read_owner = (
            observe_script.split("launcher_active=inactive")[0]
            + '\nprintf "%s" "$owner"\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = root / "run"
            runtime.mkdir()
            env = {
                **os.environ,
                "XDG_STATE_HOME": str(root / "state"),
                "XDG_RUNTIME_DIR": str(runtime),
            }

            def run(script):
                return subprocess.run(
                    ["/bin/bash", "-c", script],
                    env=env,
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout

            run(write_script)
            marker = root / "state" / "dgx-controller" / recipe.marker_name
            self.assertTrue(marker.exists())
            self.assertEqual(0o600, marker.stat().st_mode & 0o777)
            shutil.rmtree(runtime)
            runtime.mkdir()
            self.assertEqual(recipe.deployment_id, run(read_owner))
            legacy = runtime / "dgx-controller" / recipe.marker_name
            legacy.parent.mkdir()
            legacy.write_text("legacy-owner")
            self.assertEqual(recipe.deployment_id, run(read_owner))
            marker.unlink()
            self.assertEqual("legacy-owner", run(read_owner))
            run(write_script)
            run(remove_script)
            self.assertFalse(marker.exists())
            self.assertFalse(legacy.exists())
            self.assertEqual("", run(read_owner))

    def test_unreadable_unit_probe_is_neither_free_nor_ready(self) -> None:
        for output in (_idle_observation(health=0, alias=""), _observation()):
            for key, values in _unreadable_values(
                numbers=("PID", "LEGACY_PID", "HEALTH_CODE", "MEM_AVAILABLE"),
                words=("ACTIVE", "SUB"),
                may_be_empty=(
                    "NO_ANSWER",
                    "UNIT",
                    "MODELS_B64",
                    "FOREIGN_CONTAINERS",
                    "HOST_GPU_PROCESSES",
                ),
            ):
                for value in values:
                    with self.subTest(output[:40], key=key, value=value):
                        broken = _with_field(output, key, value)
                        transport, _ = _unit_transport(StubExecutor(broken))
                        self.assert_not_observable(transport.observe("spark-1"), key)
        transport, _ = _unit_transport(StubExecutor(""))
        self.assert_not_observable(transport.observe("spark-1"), "NO_ANSWER")

    def test_unreadable_cluster_probe_is_neither_free_nor_ready(self) -> None:
        launcher = {
            "words": ("CONTAINER_PRESENT", "LAUNCHER_ACTIVE", "LAUNCHER_SUB"),
            "may_be_empty": ("NO_ANSWER", "OWNER", "LAUNCHER_RESULT"),
        }
        container = {
            "numbers": ("HEALTH_CODE", "MEM_AVAILABLE"),
            "words": (*launcher["words"], "RUNNING", "ENV_B64"),
            "may_be_empty": (*launcher["may_be_empty"], "MODELS_B64"),
        }
        for output, keys in (
            (NO_CONTAINER, launcher),
            (_cluster_output(), container),
            (_exited_cluster_output(), container),
        ):
            for key, values in _unreadable_values(**keys):
                for value in values:
                    with self.subTest(output[:40], key=key, value=value):
                        observed = _observe_cluster(_with_field(output, key, value))
                        self.assert_not_observable(observed, key)
                        self.assertTrue(observed.facts["cluster_probe_failed"])
        self.assertFalse(_observe_cluster("").reachable)

    def assert_not_observable(self, observed: NodeObservation, key: str) -> None:
        self.assertFalse(observed.reachable)
        self.assertEqual(
            f"the node answered without a readable {key}", observed.message
        )
        for deployment_id, alias in (
            ("production", "example-model"),
            ("dep-cluster-profile", "cluster-model"),
        ):
            self.assertFalse(observed.stopped_for(deployment_id, 0))
            self.assertFalse(observed.ready_for(deployment_id, alias))

    def test_unreadable_display_values_are_unknown_and_not_zero(self) -> None:
        def observe_unit(output: str) -> NodeObservation:
            return _unit_transport(StubExecutor(output))[0].observe("spark-1")

        for observe, output, key, fact in (
            (observe_unit, _idle_observation(), "MEM_TOTAL", "memory_total_bytes"),
            (observe_unit, _idle_observation(), "SWAP_TOTAL", "swap_total_bytes"),
            (observe_unit, _idle_observation(), "SWAP_TOTAL", "swap_used_bytes"),
            (observe_unit, _idle_observation(), "SWAP_FREE", "swap_used_bytes"),
            (observe_unit, _idle_observation(), "UPTIME_SECONDS", "uptime_seconds"),
            (_observe_cluster, _cluster_output(), "SWAP_USED", "swap_used_bytes"),
        ):
            for value in (None, "", "inf", "x"):
                with self.subTest(key=key, fact=fact, value=value):
                    observed = observe(_with_field(output, key, value))
                    self.assertTrue(observed.reachable)
                    self.assertIsNone(observed.facts[fact])

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_observe_scripts_print_everything_that_an_idle_node_needs(self) -> None:
        for swap in (8, 0):
            with self.subTest(swap=swap):
                observed = _observe_stubbed_node({}, swap=swap)
                self.assertTrue(observed.stopped_for("production", 1), observed)
                self.assertEqual(swap * 1024, observed.facts["swap_total_bytes"])

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_a_tool_that_does_not_answer_is_named_and_the_node_is_not_free(
        self,
    ) -> None:
        unit = "echo 'dgx-model-production.service loaded active running x'"
        for name, tool, stub in (
            ("inspect hangs", "docker", _docker_stub(inspect="exit 124")),
            ("inspect fails", "docker", _docker_stub(inspect="exit 1")),
            ("systemd is down", "systemd", "exit 1"),
            (
                "systemd stops answering",
                "systemd",
                f'case "$*" in *list-units*) {unit} ;; *) exit 1 ;; esac',
            ),
            (
                "the launcher cannot be read",
                "systemd",
                'case "$*" in *list-units*) ;; *) exit 1 ;; esac',
            ),
        ):
            command = "systemctl" if tool == "systemd" else tool
            for recipes in ((_identity_recipe(),), ()):
                if not recipes and "launcher" in name:
                    continue
                with self.subTest(name, recipes=len(recipes)):
                    observed = _observe_stubbed_node({command: stub}, recipes=recipes)
                    self.assertFalse(observed.reachable)
                    self.assertFalse(observed.stopped_for("production", 0))
                    self.assertEqual(
                        f"{tool} did not answer on the node", observed.message
                    )

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_a_node_without_docker_stays_observable(self) -> None:
        hidden = 'command() { [ "$2" != docker ] && builtin command "$@"; }\n'

        observed = _observe_stubbed_node({"docker": "exit 1"}, prelude=hidden)

        self.assertTrue(observed.stopped_for("production", 1), observed)

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_a_docker_that_refuses_matters_only_to_a_vllm_profile(self) -> None:
        gpu_container = {
            "nvidia-smi": "echo 4194301",
            "grep": 'case "$*" in *cgroup) exit 0 ;; esac\nexec /usr/bin/grep "$@"',
        }
        profile = (_identity_recipe(),)
        for name, stub, recipes, observable in (
            ("refuses, no profile", "exit 1", (), True),
            ("refuses, a profile", "exit 1", profile, False),
            ("hangs, no profile", "exit 124", (), False),
            ("hangs, a profile", "exit 124", profile, False),
        ):
            with self.subTest(name):
                idle = _observe_stubbed_node({"docker": stub}, recipes=recipes)
                busy = _observe_stubbed_node(
                    {"docker": stub, **gpu_container}, recipes=recipes
                )
                self.assertEqual(observable, idle.stopped_for("production", 1), idle)
                self.assertEqual(observable, busy.reachable)
                self.assertFalse(busy.stopped_for("production", 1))
                if observable:
                    self.assertEqual(("process",), busy.facts["foreign_gpu_processes"])

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_a_container_that_ends_during_the_probe_is_not_an_outage(self) -> None:
        for ids in ("c1", "c1 c2"):
            with self.subTest(ids=ids):
                # The first query lists a container that is gone when inspected.
                stub = f"""count=$(cat "$HOME/calls" 2>/dev/null || echo 0)
echo $((count + 1)) > "$HOME/calls"
case "$count" in 0) printf '%s\\n' {ids} ;; 1) exit 1 ;; esac"""
                observed = _observe_stubbed_node({"docker": stub})
                self.assertTrue(observed.stopped_for("production", 1), observed)

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_a_probe_asks_docker_at_most_twice(self) -> None:
        details = "\n".join(
            [
                "true",
                "running",
                "0",
                cluster_recipe().image_digest,
                "sha256:1",
                _VLLM_COMMAND,
                json.dumps(_CLUSTER_ENVIRONMENT),
            ]
        )
        for name, stub, expected in (
            ("no container", "", ["ps", "ps"]),
            (
                "a serving recipe",
                _docker_stub(
                    inspect=f"""case "$*" in
  *DeviceRequests*) echo '/cluster-vllm-1|[{{"Capabilities":[["gpu"]]}}]|[]' ;;
  *) printf '%s\\n' {shlex.quote(details)} ;;
esac"""
                ),
                ["ps", "inspect", "ps", "inspect"],
            ),
        ):
            with self.subTest(name):
                calls: list[str] = []
                observed = _observe_stubbed_node({"docker": stub}, calls=calls)
                self.assertTrue(observed.reachable, observed)
                self.assertEqual(name != "no container", observed.is_process_running)
                self.assertNotIn("multiple model runtimes", observed.message)
                calls = [call for call in calls if call.startswith("docker")]
                self.assertEqual(expected, [call.split()[1] for call in calls])
                self.assertIn(
                    "docker ps --quiet --all --filter name=^/cluster-vllm-1$", calls
                )

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_a_docker_that_hangs_is_not_asked_again(self) -> None:
        for name, stub, expected in (
            ("ps", "exit 124", 1),
            ("inspect", _docker_stub(inspect="exit 124"), 2),
        ):
            with self.subTest(name):
                calls: list[str] = []
                _observe_stubbed_node({"docker": stub}, recipes=(), calls=calls)
                self.assertEqual(
                    expected, sum(call.startswith("docker") for call in calls)
                )

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_a_docker_that_fails_in_one_of_the_two_probes_is_no_answer(self) -> None:
        for probe, call, status in (
            ("node", 1, 1),
            ("container", 2, 1),
            ("container", 2, 124),
        ):
            with self.subTest(probe, status=status):
                # The log counts the calls; this one is already in it.
                stub = (
                    f'[ "$(grep -c ^docker "$HOME/log")" != {call} ] || exit {status}'
                )
                observed = _observe_stubbed_node({"docker": stub})
                self.assertEqual("docker did not answer on the node", observed.message)

    def test_failed_cluster_probe_cannot_report_idle(self) -> None:
        idle = _idle_observation(health=0, alias="")
        executor = StubExecutor(idle, SSHExecutionError("probe failed"))
        observed = _cluster_transport(executor).observe("spark-1")
        self.assertFalse(observed.reachable)
        self.assertTrue(observed.facts["cluster_probe_failed"])

    def test_cluster_observation_rejects_a_conflicting_environment_value(self) -> None:
        for key, reviewed, observed_value in (
            ("MAX_MODEL_LEN", "1048576", "4096"),
            ("ENABLE_LEGACY_DSV4_TOKENIZER_SHIM", "0", "1"),
        ):
            with self.subTest(key):
                observed = _observe_cluster(
                    _cluster_output(environment=[f"{key}={observed_value}"]),
                    _identity_recipe(required_environment={key: reviewed}),
                )

                self.assertFalse(observed.managed)
                self.assertEqual((key,), observed.facts["environment_mismatch_keys"])

    def test_cluster_observation_enforces_a_value_that_compose_may_substitute(
        self,
    ) -> None:
        for key, flag in (
            ("LONG_PREFILL_TOKEN_THRESHOLD", "--long-prefill-token-threshold"),
            ("KV_CACHE_MEMORY_BYTES", "--kv-cache-memory-bytes"),
        ):
            recipe = _identity_recipe(
                required_environment={key: "1024"},
                required_command_fragments=("/usr/local/bin/vllm", flag),
            )
            for value, argument, managed, mismatch in (
                ("1024", f"${{{key}}}", True, ()),
                ("4096", f"${{{key}}}", False, (key,)),
                ("1024", "4096", False, ()),
                (None, "1024", True, ()),
                (None, "4096", False, (key,)),
            ):
                with self.subTest(key, value=value, argument=argument):
                    observed = _observe_cluster(
                        _cluster_output(
                            command=_vllm_command(
                                f'exec /usr/local/bin/vllm {flag} "{argument}"'
                            ),
                            environment=[] if value is None else [f"{key}={value}"],
                        ),
                        recipe,
                    )

                    self.assertEqual(managed, observed.managed)
                    self.assertEqual(
                        mismatch, observed.facts["environment_mismatch_keys"]
                    )

    def test_cluster_observation_accepts_compose_substituted_command_identity(
        self,
    ) -> None:
        observed = _observe_cluster(_cluster_output(environment=[]))

        self.assertTrue(observed.managed)
        self.assertEqual(
            ("MAX_MODEL_LEN", "MAX_NUM_SEQS"),
            observed.facts["command_substituted_environment_keys"],
        )
        self.assertEqual((), observed.facts["environment_mismatch_keys"])

    def test_an_unreadable_environment_proves_nothing(self) -> None:
        contradiction = '["MAX_MODEL_LEN=4096","MAX_NUM_SEQS=2"'
        for name, payload in (
            ("cut off", contradiction),
            ("inspect failed", "\n"),
            ("a huge number", f"{contradiction},{'9' * 5000}]"),
            ("deep nesting", "[" * 200_000),
            ("no list", '{"MAX_MODEL_LEN":"4096"}'),
            ("no variables", "[4096]"),
        ):
            with self.subTest(name):
                observed = _observe_cluster(_cluster_output(ENV_B64=_b64(payload)))
                self.assert_not_observable(observed, "ENV_B64")

    def test_a_container_without_an_environment_can_be_proven_by_its_command(
        self,
    ) -> None:
        # Docker prints null for a container that has no environment.
        observed = _observe_cluster(_cluster_output(ENV_B64=_b64("null\n")))

        self.assertTrue(observed.managed)

    def test_an_unreadable_command_proves_nothing(self) -> None:
        for name, payload in (
            ("a huge number", f"[{'9' * 5000}]"),
            ("deep nesting", "[" * 200_000),
        ):
            with self.subTest(name):
                observed = _observe_cluster(_cluster_output(command=payload))
                self.assertTrue(observed.is_process_running)
                self.assertFalse(observed.managed)

    def test_cluster_observation_accepts_exact_environment_references(self) -> None:
        observed = _observe_cluster(
            _cluster_output(
                command=_vllm_command(
                    'exec /usr/local/bin/vllm --max-model-len "${MAX_MODEL_LEN}" '
                    '--max-num-seqs "$MAX_NUM_SEQS"'
                )
            ),
            _identity_recipe(
                required_command_fragments=(
                    "/usr/local/bin/vllm",
                    "--max-model-len",
                    "--max-num-seqs",
                )
            ),
        )

        self.assertTrue(observed.managed)
        self.assertEqual((), observed.facts["command_flag_mismatch_keys"])

    def test_cluster_observation_enforces_rank_specific_image_id_when_pinned(
        self,
    ) -> None:
        observed = _observe_cluster(
            _cluster_output(environment=[], IMAGE_ID="sha256:" + "9" * 64),
            _identity_recipe(
                required_environment={
                    "VLLM_HEAD_IMAGE_ID": "sha256:" + "1" * 64,
                    "WORKER_VLLM_IMAGE_ID": "sha256:" + "2" * 64,
                }
            ),
        )

        self.assertFalse(observed.managed)
        self.assertFalse(observed.facts["identity_matches"])
        self.assertEqual("sha256:" + "1" * 64, observed.facts["expected_image_id"])

    def test_cluster_preflight_accepts_operator_environment_for_managed_overlay(
        self,
    ) -> None:
        preflight = _preflight_output(
            "recipe_commit",
            "image_digest",
            "model_file_1",
            "model_file_2",
            "manifest_hash",
            "start_script_readable",
            "start_script_syntax",
            "start_script_hash",
            "stop_script_readable",
            "stop_script_syntax",
            "stop_script_hash",
            "environment_source",
            "environment_overlay_directory",
            "user_manager",
            "port_free",
            RECIPE_COMMIT_B64=_b64("abc123"),
            SWAP_USED="0",
        )
        executor = StubExecutor(preflight, _idle_observation(), NO_CONTAINER)

        checks = _cluster_transport(executor).preflight("spark-1", cluster_spec(), HEAD)

        self.assertTrue(all(check.passed for check in checks))
        recipe_check = next(check for check in checks if check.name == "recipe_commit")
        self.assertEqual(
            "recipe commit observed abc123, expected abc123",
            recipe_check.message,
        )

    def test_cluster_preflight_reports_observed_and_expected_recipe_commits(
        self,
    ) -> None:
        preflight = _preflight_output(
            "image_digest",
            CHECK_recipe_commit="failed",
            RECIPE_COMMIT_B64=_b64("stale123"),
            SWAP_USED="0",
        )
        executor = StubExecutor(preflight, _idle_observation(), NO_CONTAINER)

        checks = _cluster_transport(executor).preflight(
            "spark-2", cluster_spec(), WORKER
        )

        recipe_check = next(check for check in checks if check.name == "recipe_commit")
        self.assertFalse(recipe_check.passed)
        self.assertEqual(
            "recipe commit observed stale123, expected abc123",
            recipe_check.message,
        )
        error = PreflightFailed(
            (
                {
                    "node_id": "spark-2",
                    "name": recipe_check.name,
                    "message": recipe_check.message,
                    "remediation": recipe_check.remediation,
                },
            )
        )
        self.assertIn("observed stale123, expected abc123", error.message)

    def test_cluster_preflight_finds_a_server_on_the_port_of_the_recipe(self) -> None:
        serving_unit = _observation(managed=True)
        foreign_unit = _observation(managed=False)
        serving_recipe = _cluster_output(OWNER=_identity_recipe().deployment_id)
        for name, rank, unit, container, expected in (
            ("an idle node", HEAD, _idle_observation(), NO_CONTAINER, False),
            ("a unit on another port", HEAD, serving_unit, NO_CONTAINER, False),
            # The deployment that stops first holds the port.
            ("the recipe itself", HEAD, _idle_observation(), serving_recipe, True),
            # The conflict check names this one.
            ("a foreign model", HEAD, foreign_unit, NO_CONTAINER, True),
            ("a rank without an endpoint", WORKER, _idle_observation(), None, None),
        ):
            with self.subTest(name):
                preflight = _preflight_output(CHECK_port_free="failed", SWAP_USED="0")
                executor = StubExecutor(preflight, unit, container or NO_CONTAINER)
                checks = _cluster_transport(executor, _identity_recipe()).preflight(
                    rank.node_id, cluster_spec(), rank
                )
                ports = [check for check in checks if check.name == "port_free"]
                self.assertEqual(
                    [] if expected is None else [expected],
                    [check.passed for check in ports],
                )
                self.assertEqual(expected is not None, "8888" in executor.scripts[0])

    def test_the_port_check_blames_nobody_on_a_node_it_cannot_observe(self) -> None:
        preflight = _preflight_output(CHECK_port_free="failed", SWAP_USED="0")
        executor = StubExecutor(preflight, SSHExecutionError("connection lost"))

        checks = _cluster_transport(executor).preflight("spark-1", cluster_spec(), HEAD)

        failed = {check.name: check.message for check in checks if not check.passed}
        self.assertNotIn("port_free", failed)
        self.assertEqual("connection lost", failed["memory"])

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_the_port_check_asks_for_listeners_only(self) -> None:
        executor = StubExecutor("SWAP_USED=0", _idle_observation(), NO_CONTAINER)
        _cluster_transport(executor).preflight("spark-1", cluster_spec(), HEAD)
        for name, stub, expected in (
            ("free", '[ "$*" = "-ltnH sport = :8888" ] || echo wrong', "ok"),
            ("in use", "echo 'LISTEN 0 5 127.0.0.1:8888 0.0.0.0:*'", "failed"),
            ("no ss on the node", "exit 127", "ok"),
        ):
            with self.subTest(name), tempfile.TemporaryDirectory() as directory:
                output = _run_with_stubs(
                    Path(directory),
                    {
                        "ss": stub,
                        "docker": "exit 1",
                        "systemctl": "exit 1",
                        "awk": 'echo "SWAP_USED=0 in locale ${LC_ALL:-}"',
                    },
                    executor.scripts[0],
                )
                self.assertIn(f"CHECK_port_free={expected}\n", output)
                self.assertIn("SWAP_USED=0 in locale C\n", output)

    def test_cluster_observation_surfaces_failed_durable_launcher(self) -> None:
        observed = _observe_cluster(
            _cluster_output(
                CONTAINER_PRESENT="0",
                LAUNCHER_ACTIVE="failed",
                LAUNCHER_SUB="failed",
                LAUNCHER_RESULT="exit-code",
            )
        )

        self.assertEqual(UnitState.FAILED, observed.unit_state)
        self.assertTrue(observed.managed)
        self.assertTrue(observed.evidence_of("dep-cluster-profile")["launcher_failed"])

    def test_completed_launcher_reports_exact_exited_container_without_adopting_it(
        self,
    ) -> None:
        for status in ("exited", "dead"):
            with self.subTest(status=status):
                observed = _observe_cluster(
                    _exited_cluster_output(CONTAINER_STATUS=status)
                )
                self.assertEqual("cluster-vllm-1", observed.facts["container"])
                self.assertEqual(UnitState.STOPPED, observed.unit_state)
                self.assertFalse(observed.managed)
                self.assertIsNone(observed.deployment_id)
                self.assertFalse(observed.is_process_running)
                self.assertEqual(
                    {
                        "status": status,
                        "exit_code": 137,
                        "exited": True,
                        "launcher_failed": False,
                    },
                    observed.evidence_of("dep-cluster-profile"),
                )

    def test_an_unreadable_exit_code_is_unknown(self) -> None:
        for value in (None, "", "inf", "x"):
            with self.subTest(value=value):
                observed = _observe_cluster(
                    _with_field(_exited_cluster_output(), "CONTAINER_EXIT_CODE", value)
                )
                container = observed.evidence_of("dep-cluster-profile")
                self.assertEqual("exited", container["status"])
                self.assertIsNone(container["exit_code"])

    def test_every_deployment_keeps_the_evidence_of_its_own_container(self) -> None:
        for name, other, expected in (
            ("both exited", _OTHER_EXITED, ("exited", 1)),
            ("the other one runs", _OTHER_SERVING, (None, None)),
        ):
            for order, observed in _observe_in_both_orders(
                _exited_cluster_output(), other
            ):
                with self.subTest(name, first=order):
                    own = observed.evidence_of("dep-cluster-profile")
                    self.assertEqual(
                        ("exited", 137, True),
                        (own["status"], own["exit_code"], own["exited"]),
                    )
                    container = observed.evidence_of("dep-other-profile")
                    self.assertEqual(
                        expected, (container["status"], container["exit_code"])
                    )

    def test_container_exit_evidence_requires_terminal_state_completed_launcher_and_identity(  # noqa: E501
        self,
    ) -> None:
        for change in (
            {"CONTAINER_STATUS": "created"},
            {"CONTAINER_STATUS": "restarting"},
            {"CONTAINER_STATUS": "paused"},
            {"CONTAINER_STATUS": ""},
            {"RUNNING": "true"},
            {"OWNER": "other-deployment"},
            {"OWNER": ""},
            {"IMAGE": "unreviewed/image:latest"},
            {"environment": ["MAX_MODEL_LEN=4096", "MAX_NUM_SEQS=2"]},
            {"LAUNCHER_SUB": "running"},
            {"LAUNCHER_ACTIVE": "inactive"},
            {"LAUNCHER_RESULT": ""},
            {"CONTAINER_PRESENT": "0"},
        ):
            with self.subTest(change=change):
                observed = _observe_cluster(_exited_cluster_output(**change))
                container = observed.evidence_of("dep-cluster-profile")
                self.assertFalse(container.get("exited"))

    def test_cluster_recovery_rejects_mismatched_container_identity(self) -> None:
        mismatch = _cluster_output(
            command="[]",
            environment=[],
            IMAGE="unreviewed/image:latest",
            OWNER="",
            HEALTH_CODE="000",
            MODELS_B64="",
            MEM_AVAILABLE="100",
        )
        executor = StubExecutor(mismatch)
        transport = _cluster_transport(executor)

        result = transport.recover(cluster_spec())

        self.assertFalse(result.ok)
        self.assertEqual("recovery_identity_mismatch", result.code)
        self.assertEqual(1, len(executor.scripts))

    def test_cluster_recovery_cleans_exact_stopped_container_after_reboot(self) -> None:
        stopped = _cluster_output(
            command=json.dumps(
                [
                    "/usr/local/bin/vllm",
                    "--max-model-len",
                    "1048576",
                    "--max-num-seqs",
                    "2",
                ],
                separators=(",", ":"),
            ),
            environment=[],
            RUNNING="false",
            OWNER="",
            HEALTH_CODE="000",
            MODELS_B64="",
            MEM_AVAILABLE="100",
        )
        executor = StubExecutor(stopped, stopped, "", "stopped", "", "")
        transport = _cluster_transport(executor)

        result = transport.recover(cluster_spec())

        self.assertTrue(result.ok)
        self.assertEqual("cluster stop script completed", result.message)
        self.assertIn("script_path=/recipes/stop.sh", executor.scripts[3])

    def test_cluster_recovery_fails_closed_when_identity_probe_is_unreachable(
        self,
    ) -> None:
        for answer in (SSHExecutionError("simulated identity probe outage"), ""):
            with self.subTest(answer=answer):
                executor = StubExecutor(answer)
                transport = _cluster_transport(executor)

                result = transport.recover(cluster_spec())

                self.assertFalse(result.ok)
                self.assertEqual("node_unreachable", result.code)
                self.assertEqual(1, len(executor.scripts))

    def test_per_node_recipe_starts_and_stops_each_rank_on_its_own_node(self) -> None:
        executor = StubExecutor("", "", "started", "", "", "started", "", "stopped", "")
        transport = _cluster_transport(executor, per_node_recipe())
        spec = cluster_spec()

        self.assertTrue(transport.start("spark-2", spec, WORKER).ok)
        self.assertEqual(["spark-2"] * 3, [call[0] for call in executor.calls[:3]])
        self.assertTrue(transport.start("spark-1", spec, HEAD).ok)
        self.assertEqual(["spark-1"] * 3, [call[0] for call in executor.calls[3:6]])
        self.assertTrue(
            transport.stop("spark-2", spec.deployment_id, timeout_seconds=5).ok
        )
        self.assertEqual(["spark-2"] * 3, [call[0] for call in executor.calls[6:]])

    def test_only_a_refused_launch_is_stopped_at_once(self) -> None:
        timed_out = SSHExecutionError("the SSH session timed out")
        dropped = SSHExecution(255, "", "Broken pipe")
        refused = SSHExecution(4, "", "pinned runtime image id mismatch")
        for answer, lost in ((timed_out, True), (dropped, True), (refused, False)):
            with self.subTest(answer=answer):
                executor = StubExecutor("", "", answer, "", "stopped", "")
                transport = _cluster_transport(executor, per_node_recipe())

                result = transport.start("spark-1", cluster_spec(), HEAD)

                self.assertFalse(result.ok)
                self.assertEqual(lost, result.answer_lost)
                self.assertEqual(3 if lost else 6, len(executor.calls))

    def test_unit_runner_tells_a_lost_answer_from_a_refusal(self) -> None:
        recipe = ScriptUnitRecipe("example", "/home/operator/load.sh", "e" * 64, 60)
        for answer, lost in (
            (SSHExecutionError("the SSH session timed out"), True),
            (SSHExecution(255, "", "Broken pipe"), True),
            (SSHExecution(1, "", "script hash mismatch"), False),
        ):
            with self.subTest(answer=answer):
                runner = SystemdUserRunner(
                    StubExecutor(answer, answer), {"example": recipe}
                )
                started = runner.start_unit("spark-1", "dgx-model-x", "example")
                stopped = runner.stop_unit("spark-1", "dgx-model-x", timeout_seconds=5)

                self.assertEqual(lost, started.answer_lost)
                self.assertEqual(lost, stopped.answer_lost)

    def _stop_unit(
        self, *states: str, force: bool = False, timeout: float = 30
    ) -> tuple[CommandResult, list[str]]:
        """Run the real stop script while systemd reports ``states`` in turn.

        The last state stays, and an empty one is no answer. Returns the result and
        the requests that systemd heard.
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "states").write_text("\n".join(states) + "\n")
            (root / "heard").touch()
            install_stubs(root, {"systemctl": _SYSTEMCTL_STUB, "sleep": ":"})
            executor = BashExecutor(
                {"PATH": f"{root}:/usr/bin:/bin", "ROOT": str(root)}
            )
            with patch("controller.runners.systemd_user._STOP_GRACE_SECONDS", 0):
                result = SystemdUserRunner(executor, {}).stop_unit(
                    "spark-1", "dgx-model-x", timeout_seconds=timeout, force=force
                )
            return result, (root / "heard").read_text().split()

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_a_unit_counts_as_stopped_only_when_systemd_says_so(self) -> None:
        for states in (
            ("inactive",),
            ("failed",),
            ("active", "deactivating", "inactive"),
            ("active", "", "active", "inactive"),
        ):
            with self.subTest(states):
                result, _ = self._stop_unit(*states)

                self.assertEqual(CommandResult(True, "stopped"), result)

        result, _ = self._stop_unit("deactivating", timeout=1)

        self.assertEqual(
            CommandResult(False, "stop-timeout", "unit_stop_timeout"), result
        )

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_a_silent_systemd_is_a_failed_stop(self) -> None:
        message = "systemd did not answer, so the unit may still run"
        self.assertEqual(message, safe_text(message))
        for states, force in ((("",), False), (("",), True), (("active", ""), False)):
            with self.subTest(states, force=force):
                result, _ = self._stop_unit(*states, force=force, timeout=1)

                self.assertEqual(
                    CommandResult(False, message, "unit_stop_failed"), result
                )

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_a_stop_is_requested_until_systemd_accepts_it(self) -> None:
        for states, force, heard in (
            (("active", "deactivating", "inactive"), False, ["stop"]),
            (("active", "deactivating", "inactive"), True, ["stop", "kill"]),
            (("active", "", "active", "inactive"), False, ["stop"]),
            (("", "", "active", "inactive"), False, ["stop"]),
            (("deaf", "active", "inactive"), False, ["stop"]),
        ):
            with self.subTest(states, force=force):
                self.assertEqual(heard, self._stop_unit(*states, force=force)[1])

    def test_per_node_recipe_requires_an_overlay_for_every_node(self) -> None:
        with self.assertRaises(ValueError):
            cluster_recipe(
                launch_mode="per-node",
                node_environment={"spark-1": {"NODE_RANK": "0"}},
            )


class CompletionCanaryTests(unittest.TestCase):
    PROMPT = "Reply with OK. It's \"$(true)\"; `x` \\ 'quoted'"

    def _request(self) -> CanaryRequest:
        return CanaryRequest(120, 16, self.PROMPT)

    @contextlib.contextmanager
    def _endpoint(self, status: str, body: dict) -> Iterator[tuple[BashExecutor, Path]]:
        """Yield an executor whose ``curl`` answers so, and where it records calls."""
        with tempfile.TemporaryDirectory() as directory:
            bin_dir, sent = Path(directory) / "bin", Path(directory) / "sent"
            bin_dir.mkdir()
            sent.mkdir()
            install_stubs(bin_dir, {"curl": _CANARY_CURL_STUB, "base64": _BASE64_STUB})
            yield (
                BashExecutor(
                    {
                        "PATH": f"{bin_dir}:/usr/bin:/bin",
                        "CANARY_CAPTURE": str(sent),
                        "CANARY_STATUS": status,
                        "CANARY_BODY": json.dumps(body),
                    }
                ),
                sent,
            )

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_script_posts_one_bounded_request_and_keeps_no_text(self) -> None:
        reasoning_only = {
            "choices": [
                {
                    "message": {"content": "", "reasoning_content": "thinking"},
                    "finish_reason": "length",
                }
            ],
            "usage": {"completion_tokens": 16},
        }
        cases = (
            ("reasoning-only answer", "200", reasoning_only, True, "length", 16),
            ("server error", "500", {"error": "boom"}, False, None, None),
            ("connection refused", "000", {}, False, None, None),
        )
        for name, status, body, passed, reason, tokens in cases:
            with self.subTest(name), self._endpoint(status, body) as (executor, sent):
                result = _cluster_transport(executor).completion_canary(
                    "spark-1", cluster_spec(), self._request()
                )

                self.assertEqual(passed, result.passed, result.message)
                self.assertEqual(reason, result.finish_reason)
                self.assertEqual(tokens, result.completion_tokens)
                if status == "000":
                    self.assertIsNone(result.http_status)
                else:
                    self.assertEqual(int(status), result.http_status)
                    self.assertEqual(512, result.latency_ms)
                self.assertNotIn("thinking", repr(result))
                self.assertNotIn("OK", repr(result.evidence()))
                node_id, _script, timeout = executor.calls[0]
                self.assertEqual(("spark-1", 150), (node_id, timeout))
                argv = (sent / "argv").read_text().splitlines()
                self.assertEqual("http://127.0.0.1:8888/v1/chat/completions", argv[-1])
                self.assertEqual("120", argv[argv.index("--max-time") + 1])
                self.assertEqual("@-", argv[argv.index("--data-binary") + 1])
                self.assertEqual(
                    {
                        "model": "cluster-model",
                        "messages": [{"role": "user", "content": self.PROMPT}],
                        "max_tokens": 16,
                        "temperature": 0,
                    },
                    json.loads((sent / "stdin").read_text()),
                )

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_copy_probe_needs_every_line_back_and_keeps_no_text(self) -> None:
        lines = ("x = f(a[0], (b))", 'print("a_b")')

        def reply(content: str | None, finish: str = "stop") -> dict:
            message = {"content": content, "reasoning_content": "thinking"}
            return {"choices": [{"message": message, "finish_reason": finish}]}

        fenced = reply("```\n" + "\n".join(lines) + "\n```")
        cut_off = reply("x = f(a[0]", "length")
        cases = (
            ("fenced copy", "200", fenced, "pass", 2),
            ("dropped paren", "200", reply('x = f(a[0], (b)\nprint("a_b")'), "fail", 1),
            ("reasoning only", "200", reply(None), "inconclusive", 0),
            ("cut off mid-copy", "200", cut_off, "inconclusive", 0),
            ("runaway reply", "200", reply("x = f(a[0], (b" * 20, "length"), "fail", 0),
            ("server error", "500", {"error": "boom"}, "inconclusive", 0),
        )
        for name, status, body, verdict, matched in cases:
            with self.subTest(name), self._endpoint(status, body) as (executor, sent):
                result = _cluster_transport(executor).copy_probe(
                    "spark-1",
                    cluster_spec(),
                    CanaryRequest(300, 3000, copy_prompt(lines)),
                    lines,
                )

                self.assertEqual(
                    (verdict, matched, 2),
                    (result.verdict, result.matched_lines, result.lines),
                )
                self.assertNotIn("thinking", repr(result))
                payload = json.loads((sent / "stdin").read_text())
                self.assertEqual(
                    (0, 3000), (payload["temperature"], payload["max_tokens"])
                )
                self.assertEqual(copy_prompt(lines), payload["messages"][0]["content"])

    def test_independent_unit_is_reached_like_observation(self) -> None:
        executor = StubExecutor("RESULT=200 0.010\nBODY_B64=")
        transport, _ = _unit_transport(executor)

        result = transport.completion_canary("spark-1", unit_spec(), self._request())

        self.assertFalse(result.passed)
        self.assertIn(
            "http://192.0.2.10:11434/v1/chat/completions", executor.scripts[0]
        )
        self.assertIn("--max-time 120", executor.scripts[0])

    def test_unreachable_node_or_failed_script_fails_without_echoing_output(
        self,
    ) -> None:
        class FailedScript(StubExecutor):
            def run_script(self, node_id, script, *, timeout_seconds, check=False):
                super().run_script(
                    node_id, script, timeout_seconds=timeout_seconds, check=check
                )
                return SSHExecution(1, f"BODY_B64={_b64('secret answer')}", "")

        for executor in (
            StubExecutor(SSHExecutionError("connection reset")),
            FailedScript(""),
        ):
            with self.subTest(type(executor).__name__):
                transport, _ = _unit_transport(executor)

                result = transport.completion_canary(
                    "spark-1", unit_spec(), self._request()
                )

                self.assertFalse(result.passed)
                self.assertEqual("completion_canary_failed", result.code)
                self.assertNotIn("secret", result.message)
                self.assertNotIn(_b64("secret answer"), result.message)

    def test_evaluator_requires_a_finished_choice_with_completion_tokens(
        self,
    ) -> None:
        def answer(reason, tokens):
            return {
                "choices": [{"finish_reason": reason}],
                "usage": {"completion_tokens": tokens},
            }

        for name, status, body, passed, reason, tokens in (
            ("stop", 200, answer("stop", 2), True, "stop", 2),
            ("server error", 500, answer("stop", 2), False, "stop", 2),
            (
                "no usage",
                200,
                {"choices": [{"finish_reason": "stop"}]},
                False,
                "stop",
                None,
            ),
            ("no finish reason", 200, answer(None, 3), False, None, 3),
            ("zero tokens", 200, answer("stop", 0), False, "stop", 0),
            (
                "unbounded reason, boolean tokens",
                200,
                answer("Stop because I said so", True),
                False,
                "other",
                None,
            ),
        ):
            with self.subTest(name):
                result = evaluate_canary_response(status, json.dumps(body), 5)
                self.assertEqual(
                    (passed, reason, tokens),
                    (result.passed, result.finish_reason, result.completion_tokens),
                )
        self.assertFalse(evaluate_canary_response(200, "not json", 5).passed)

    def test_disabled_or_absent_settings_skip_the_canary(self) -> None:
        self.assertIsNone(canary_request_for(unit_spec()))
        disabled = replace(
            unit_spec(), profile={"completion_canary": {"enabled": False}}
        )
        self.assertIsNone(canary_request_for(disabled))
        enabled = replace(
            unit_spec(),
            profile={
                "completion_canary": {
                    "enabled": True,
                    "timeout_s": 120,
                    "max_tokens": 16,
                    "prompt": "Reply with OK.",
                    "completion_path": "/v1/chat/completions",
                }
            },
        )
        self.assertEqual(
            CanaryRequest(120, 16, "Reply with OK."), canary_request_for(enabled)
        )
        with self.assertRaises(ValueError):
            CanaryRequest(120, 16, "Reply with OK.", "/v1/chat?x=$(id)")


_METRICS_SAMPLES = (
    'vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="m"} 1000.0',
    'vllm:e2e_request_latency_seconds_sum{engine="0",model_name="m"} 12.5',
    "process_start_time_seconds 1.79e+09",
)
_METRICS_BODY = "\n".join(
    (
        "# HELP vllm:spec_decode_num_draft_tokens_total Number of draft tokens.",
        "# TYPE vllm:spec_decode_num_draft_tokens_total counter",
        _METRICS_SAMPLES[0],
        'vllm:spec_decode_num_draft_tokens_created{engine="0",model_name="m"} 1.7e+09',
        'vllm:e2e_request_latency_seconds_bucket{engine="0",le="0.3",model_name="m"} 1',
        _METRICS_SAMPLES[1],
        _METRICS_SAMPLES[2],
        'python_gc_objects_collected_total{generation="0"} 1.0',
    )
)
_METRICS_CURL_STUB = """for last in "$@"; do :; done
printf '%s' "$last" > "$CAPTURE"
if [ "$METRICS_STATUS" != 200 ]; then exit 22; fi
printf '%s\\n' "$METRICS_BODY"
"""
_JOURNALCTL_STUB = """case " $* " in
  *" -n 1 "*) if [ "$JOURNAL_READABLE" = 1 ]; then echo 'kernel: Linux'; fi ;;
  *) printf '%s\\n' 'kernel: NVRM: loading NVIDIA UNIX Open Kernel Module' \\
    'kernel: NVRM: Possible bad register read: addr: 0x1000, regvalue: 0xbadf5600' \\
    'kernel: NVRM: Xid (PCI:0000:01:00): 31, pid=7, name=VLLM::Worker' \\
    'kernel: NVRM: Possible bad register read: addr: 0x1004, regvalue: 0xbadf5600' \\
    'kernel: NVRM: GPU 0000:01:00.0: GPU has fallen off the bus.' ;;
esac
"""


@unittest.skipUnless(shutil.which("bash"), "bash is required")
class ServingEvidenceTests(unittest.TestCase):
    def _executor(self, root: Path, **environment: str) -> BashExecutor:
        bin_dir = root / "bin"
        bin_dir.mkdir()
        install_stubs(
            bin_dir, {"curl": _METRICS_CURL_STUB, "journalctl": _JOURNALCTL_STUB}
        )
        return BashExecutor(
            {
                "PATH": f"{bin_dir}:/usr/bin:/bin",
                "CAPTURE": str(root / "url"),
                **environment,
            }
        )

    def test_metrics_keep_only_vllm_samples_of_the_serving_endpoint(self) -> None:
        for status, expected in (("200", _METRICS_SAMPLES), ("500", None)):
            with self.subTest(status), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                executor = self._executor(
                    root, METRICS_STATUS=status, METRICS_BODY=_METRICS_BODY
                )

                lines = _cluster_transport(executor).metrics("spark-1", cluster_spec())

                self.assertEqual(expected, lines)
                self.assertEqual(
                    "http://127.0.0.1:8888/metrics", (root / "url").read_text()
                )

    def test_kernel_faults_come_from_this_boot_of_the_journal(self) -> None:
        for readable, expected in (
            (
                "1",
                (
                    "kernel: NVRM: Possible bad register read: addr: 0x1000, "
                    "regvalue: 0xbadf5600",
                    "kernel: NVRM: Xid (PCI:0000:01:00): 31, pid=7, name=VLLM::Worker",
                    "kernel: NVRM: GPU 0000:01:00.0: GPU has fallen off the bus.",
                ),
            ),
            ("0", ("no kernel log of this boot is readable for the node user",)),
        ):
            with self.subTest(readable), tempfile.TemporaryDirectory() as directory:
                executor = self._executor(Path(directory), JOURNAL_READABLE=readable)

                faults = _cluster_transport(executor).kernel_faults("spark-2", 50)

                self.assertEqual(expected, faults.lines)
                self.assertIn("journalctl -k -b", executor.calls[0][1])


if __name__ == "__main__":
    unittest.main()
