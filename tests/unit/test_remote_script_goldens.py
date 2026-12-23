# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Byte-for-byte pins of every remote script the controller renders.

The remote scripts, their order, target node, timeout and ``check`` flag are
part of the node safety contract. A deliberate change updates the fixture in
the same commit; regenerate it with::

    DGX_UPDATE_SCRIPT_GOLDENS=1 python -m pytest \\
        tests/unit/test_remote_script_goldens.py
"""

from __future__ import annotations

import os
import unittest
from collections.abc import Callable
from pathlib import Path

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

from controller.recipes.nodeops import SSHRecipeNodeOps
from controller.runners.systemd_user import ScriptUnitRecipe, SystemdUserRunner
from controller.transport.base import CanaryRequest, copy_prompt
from controller.transport.managed_ssh import (
    ClusterScriptRecipe,
    ManagedSSHNode,
    ManagedSSHTransport,
)
from controller.transport.ssh import SSHExecution

GOLDENS = Path(__file__).resolve().parents[1] / "fixtures" / "remote_scripts"
UPDATE = os.environ.get("DGX_UPDATE_SCRIPT_GOLDENS") == "1"


class RecordingExecutor:
    """Record every remote script; answer like an idle node unless told otherwise."""

    def __init__(self, results: dict[int, SSHExecution] | None = None) -> None:
        self.results = results or {}
        self.calls: list[tuple[str, float, bool, str]] = []

    def run_script(self, node_id, script, *, timeout_seconds, check=False):
        self.calls.append((node_id, timeout_seconds, check, script))
        idle = SSHExecution(0, f"{NO_UNIT}\n{NO_CONTAINER}", "")
        return self.results.get(len(self.calls), idle)

    def transcript(self) -> str:
        parts = [
            f"### call {index}: node={node_id} timeout={timeout} check={check}\n"
            f"{script}"
            for index, (node_id, timeout, check, script) in enumerate(
                self.calls, start=1
            )
        ]
        return "".join(parts) + "### end\n"


def _transport(
    executor: RecordingExecutor, *recipes: ClusterScriptRecipe
) -> ManagedSSHTransport:
    runner = SystemdUserRunner(
        executor,  # type: ignore[arg-type]
        {
            "example": ScriptUnitRecipe(
                "example", "/home/operator/load example.sh", "e" * 64, 60
            )
        },
    )
    return ManagedSSHTransport(
        executor,  # type: ignore[arg-type]
        runner,
        {
            "spark-1": ManagedSSHNode(
                "spark-1", "192.0.2.10", probe_port_range=(8000, 8999)
            ),
            "spark-2": ManagedSSHNode(
                "spark-2",
                "192.0.2.11",
                endpoint_port=8080,
                legacy_process_pattern="llama-server --port 8080",
            ),
        },
        recipes,
    )


def _head_script(executor: RecordingExecutor) -> ManagedSSHTransport:
    return _transport(executor, cluster_recipe())


def _per_node(executor: RecordingExecutor) -> ManagedSSHTransport:
    return _transport(executor, per_node_recipe())


_FAILED = SSHExecution(1, "", "launch refused")


def _scenarios() -> dict[str, Callable[[RecordingExecutor], object]]:
    canary = CanaryRequest(120, 16, 'Reply with OK. It\'s "$(true)"; `x`')
    copied = ("x = f(a[0])", "y = '$(b)'")
    copy = CanaryRequest(300, 3000, copy_prompt(copied))
    cluster, unit = cluster_spec(), unit_spec()
    return {
        "observe_plain_node": lambda ex: _transport(ex).observe("spark-2"),
        "observe_head_script_head": lambda ex: _head_script(ex).observe("spark-1"),
        "observe_head_script_worker": lambda ex: _head_script(ex).observe("spark-2"),
        "observe_per_node_worker": lambda ex: _per_node(ex).observe("spark-2"),
        "preflight_unit": lambda ex: _transport(ex).preflight("spark-1", unit, SINGLE),
        "preflight_cluster_head": lambda ex: _head_script(ex).preflight(
            "spark-1", cluster, HEAD
        ),
        "preflight_cluster_worker": lambda ex: _head_script(ex).preflight(
            "spark-2", cluster, WORKER
        ),
        "preflight_per_node_worker": lambda ex: _per_node(ex).preflight(
            "spark-2", cluster, WORKER
        ),
        "start_unit": lambda ex: _transport(ex).start("spark-1", unit, SINGLE),
        "start_head_script": lambda ex: [
            _head_script(ex).start("spark-2", cluster, WORKER),
            _head_script(ex).start("spark-1", cluster, HEAD),
        ],
        "start_head_script_launch_fails": lambda ex: _head_script(ex).start(
            "spark-1", cluster, HEAD
        ),
        "start_per_node_worker": lambda ex: _per_node(ex).start(
            "spark-2", cluster, WORKER
        ),
        "start_per_node_launch_fails": lambda ex: _per_node(ex).start(
            "spark-2", cluster, WORKER
        ),
        "stop_unit": lambda ex: [
            _transport(ex).stop("spark-1", unit.deployment_id, timeout_seconds=30),
            _transport(ex).stop(
                "spark-1", unit.deployment_id, timeout_seconds=7.5, force=True
            ),
        ],
        "stop_head_script": lambda ex: [
            _head_script(ex).stop(node_id, cluster.deployment_id, timeout_seconds=120)
            for node_id in ("spark-2", "spark-1")
        ],
        "stop_per_node": lambda ex: _per_node(ex).stop(
            "spark-2", cluster.deployment_id, timeout_seconds=5
        ),
        "recover_head_script": lambda ex: _head_script(ex).recover(cluster),
        "recover_per_node": lambda ex: _per_node(ex).recover(cluster),
        "canary_cluster": lambda ex: _head_script(ex).completion_canary(
            "spark-1", cluster, canary
        ),
        "canary_unit": lambda ex: _transport(ex).completion_canary(
            "spark-1", unit, canary
        ),
        "logs": lambda ex: [
            _head_script(ex).logs("spark-2", cluster.deployment_id, limit=900),
            _transport(ex).logs("spark-1", unit.deployment_id, cursor="x", limit=0),
        ],
        "serving_evidence": lambda ex: [
            _head_script(ex).metrics("spark-1", cluster),
            _transport(ex).metrics("spark-1", unit),
            _transport(ex).kernel_faults("spark-1", 900),
            _transport(ex).kernel_faults("spark-1", 50, since=1_765_180_800),
            _head_script(ex).copy_probe("spark-1", cluster, copy, copied),
        ],
    }


_RESULTS = {
    "start_head_script_launch_fails": {4: _FAILED},
    "start_per_node_launch_fails": {3: _FAILED},
    "recipe_prepare": {1: SSHExecution(0, "/home/spark\n", "")},
}


def _recipe_scenarios() -> dict[str, Callable[[RecordingExecutor], object]]:
    directory = (
        "/home/spark/.local/share/dgx-spark-controller/recipes/g-qwen3-8b-00aa11"
    )
    model_dir = "Qwen--Qwen3-8B-b968826d"

    def prepare(ex: RecordingExecutor) -> None:
        ops = SSHRecipeNodeOps(ex)  # type: ignore[arg-type]
        ops.remote_home("spark-1")
        ops.check_linger("spark-1")
        ops.install_files(
            "spark-1",
            directory,
            {
                "prepare.sh": (b"#!/bin/bash\necho ok\n", 0o755),
                "prepare-00aa11bb22.env": (b"A=1\n", 0o600),
            },
        )
        ops.start_prepare("spark-1", directory, "00aa11bb22")
        ops.prepare_status(
            "spark-1", directory, "00aa11bb22", f"/home/spark/models/{model_dir}"
        )
        ops.stop_prepare("spark-1", "00aa11bb22")

    def remove(ex: RecordingExecutor) -> None:
        ops = SSHRecipeNodeOps(ex)  # type: ignore[arg-type]
        ops.remove_recipe_directory("spark-1", "/home/spark", "g-qwen3-8b-00aa11")
        ops.remove_recipe_directory(
            "spark-1", "/home/spark", "g-qwen3-8b-00aa11", prepare_id="00aa11bb22"
        )
        needed_paths = [f"/data/models/{model_dir}/config.json", "/srv/it's here"]
        ops.remove_model_directory(
            "spark-1", "/home/spark/models", model_dir, needed_paths
        )
        ops.remove_image("spark-1", "vllm/vllm-openai@sha256:" + "a" * 64)
        ops.remove_cache_volume("spark-1")

    return {"recipe_prepare": prepare, "recipe_remove": remove}


class RemoteScriptGoldenTests(unittest.TestCase):
    def test_rendered_scripts_match_their_reviewed_fixtures(self) -> None:
        for name, scenario in {**_scenarios(), **_recipe_scenarios()}.items():
            with self.subTest(name):
                executor = RecordingExecutor(_RESULTS.get(name))
                scenario(executor)
                rendered = executor.transcript()
                path = GOLDENS / f"{name}.txt"
                if UPDATE:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(rendered)
                self.assertEqual(path.read_text(), rendered)


if __name__ == "__main__":
    unittest.main()
