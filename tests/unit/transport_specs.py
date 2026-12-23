# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Specs, cluster recipes and probe outputs shared by the managed SSH tests.

``tests/fixtures/remote_scripts/`` pins the scripts rendered from these values.
Paths with a space or a quote prove that the scripts quote them.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from controller.operations import DeploymentSpec, NodeAssignment
from controller.transport.managed_ssh import ClusterScriptRecipe

HEAD = NodeAssignment("spark-1", "head")
WORKER = NodeAssignment("spark-2", "worker")
SINGLE = NodeAssignment("spark-1")

# What the two observation probes print when nothing runs on a node.
NO_UNIT = "\n".join(
    [
        "UNIT=",
        "ACTIVE=inactive",
        "SUB=dead",
        "PID=0",
        "LEGACY_PID=0",
        "HEALTH_CODE=000",
        "MODELS_B64=",
        "MEM_AVAILABLE=120000000000",
        "FOREIGN_CONTAINERS=",
        "HOST_GPU_PROCESSES=",
        "NO_ANSWER=",
    ]
)
NO_CONTAINER = "\n".join(
    [
        "CONTAINER_PRESENT=0",
        "OWNER=",
        "LAUNCHER_ACTIVE=inactive",
        "LAUNCHER_SUB=dead",
        "LAUNCHER_RESULT=",
        "NO_ANSWER=",
    ]
)


def cluster_recipe(**changes: Any) -> ClusterScriptRecipe:
    recipe = ClusterScriptRecipe(
        profile_id="cluster-profile",
        deployment_id="dep-cluster-profile",
        node_ids=("spark-1", "spark-2"),
        control_node_id="spark-1",
        start_script_path="/recipes/start vllm.sh",
        stop_script_path="/recipes/stop.sh",
        start_sha256="a" * 64,
        stop_sha256="b" * 64,
        working_directory="/recipes",
        environment_path="/recipes/.env",
        required_environment={
            "MAX_MODEL_LEN": "1048576",
            "EXTRA_ARGS": "--note 'quoted $value'",
            "VLLM_HEAD_IMAGE_ID": "sha256:" + "1" * 64,
        },
        expected_recipe_commit="abc123",
        image_digest="registry/image@sha256:" + "c" * 64,
        container_name="cluster-vllm-1",
        endpoint_port=8888,
        health_path="/health",
        models_path="/v1/models",
        expected_alias="cluster-model",
        required_command_fragments=("/usr/local/bin/vllm", "--max-model-len"),
    )
    return replace(recipe, **changes)


def per_node_recipe() -> ClusterScriptRecipe:
    return cluster_recipe(
        launch_mode="per-node",
        node_environment={
            "spark-1": {"NODE_RANK": "0", "VLLM_HOST_IP": "198.51.100.1"},
            "spark-2": {"NODE_RANK": "1", "VLLM_HOST_IP": "198.51.100.2"},
        },
    )


def cluster_spec() -> DeploymentSpec:
    return DeploymentSpec(
        deployment_id="dep-cluster-profile",
        profile_id="cluster-profile",
        expected_alias="cluster-model",
        assignments=(HEAD, WORKER),
        profile={
            "deployment_mode": "shared-vllm",
            "artifact": {
                "required_files": ["/models/a b.safetensors", "/models/index.json"],
                "manifest_sha256": "d" * 64,
            },
            "safety": {"maximum_swap_used_bytes": 1024},
        },
        startup_timeout_seconds=900,
        stop_timeout_seconds=120,
    )


def unit_spec() -> DeploymentSpec:
    return DeploymentSpec(
        deployment_id="production",
        profile_id="example-profile",
        expected_alias="example-model",
        assignments=(SINGLE,),
        minimum_free_memory_bytes=16 * 1024**3,
        profile={
            "runner": {
                "script_id": "example",
                "script_path": "/home/operator/load example.sh",
                "expected_sha256": "e" * 64,
                "expected_mode": "0644",
                "expected_size_bytes": 10,
            },
            "artifact": {
                "primary_path": "/models/example-00001.gguf",
                "primary_size_bytes": 20,
                "required_files": ["/models/example-00001.gguf", "/models/x'y.gguf"],
            },
            "runtime": {
                "executable_path": "/opt/llama-server",
                "build_revision": "10036",
                "build_commit": "3dafb585f",
            },
            "safety": {"maximum_swap_used_bytes": 1024 * 1024**2},
        },
    )
