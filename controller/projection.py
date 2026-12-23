# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Project a reviewed profile and its nodes into a ``DeploymentSpec``.

This is the only way a request becomes a deployment, so a browser can name a
profile and nodes but never supply a script, a path, flags or an SSH invocation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

from controller.domain import DeploymentMode, ModelProfile, NodeConfig
from controller.errors import ControllerError
from controller.operations import DeploymentSpec, NodeAssignment

MIB = 1024 * 1024


class ProjectionError(ControllerError, ValueError):
    """The request does not fit the reviewed configuration."""


def validate_placement(profile: ModelProfile, nodes: Sequence[NodeConfig]) -> None:
    """Require the node count, selector and endpoint port the profile reviewed."""
    if len(nodes) != profile.node_count:
        raise ProjectionError(
            "invalid_placement",
            f"Profile {profile.profile_id!r} requires exactly "
            f"{profile.node_count} node(s).",
            "Select the reviewed number of compatible nodes for this profile.",
        )
    node_ids = [node.node_id for node in nodes]
    if len(node_ids) != len(set(node_ids)):
        raise ProjectionError(
            "invalid_placement",
            "A deployment cannot select the same node more than once.",
            "Select each configured node at most once.",
        )
    selector = profile.node_selector
    port = profile.endpoint.port
    for node in nodes:
        if selector.allowed_node_ids and node.node_id not in selector.allowed_node_ids:
            raise ProjectionError(
                "node_not_allowed",
                f"Node {node.node_id!r} is not allowlisted by profile "
                f"{profile.profile_id!r}.",
                "Choose a node explicitly allowed by the reviewed profile.",
            )
        missing_labels = selector.required_labels.difference(node.labels)
        if missing_labels:
            raise ProjectionError(
                "node_incompatible",
                f"Node {node.node_id!r} is missing required labels: "
                f"{', '.join(sorted(missing_labels))}.",
                "Choose a node matching the reviewed profile labels.",
            )
        missing_capabilities = selector.required_capabilities.difference(
            node.capabilities
        )
        if missing_capabilities:
            raise ProjectionError(
                "node_incompatible",
                f"Node {node.node_id!r} is missing required capabilities: "
                f"{', '.join(sorted(missing_capabilities))}.",
                "Choose a node matching the reviewed profile capabilities.",
            )
        if not node.endpoint_ports.start <= port <= node.endpoint_ports.end:
            raise ProjectionError(
                "endpoint_not_allowed",
                f"Profile endpoint port {port} is not allowed on node "
                f"{node.node_id!r}.",
                "Review the node port range and profile together before retrying.",
            )


def project_deployment(
    profile: ModelProfile,
    nodes: Sequence[NodeConfig],
    *,
    deployment_id: str,
) -> DeploymentSpec:
    """Validate a placement and build its deployment spec."""
    validate_placement(profile, nodes)
    serving_node = next(
        (node for node in nodes if node.node_id == profile.runner.control_node_id),
        nodes[0],
    )
    minimum_before = profile.safety.minimum_free_memory_mib_before_start * MIB
    minimum_after = profile.safety.minimum_free_memory_mib_after_stop * MIB
    required_memory = (
        profile.artifact.size_bytes or profile.artifact.primary_size_bytes or 0
    )
    shared = profile.deployment_mode is DeploymentMode.SHARED_VLLM
    if shared:
        required_memory = (
            required_memory + profile.node_count - 1
        ) // profile.node_count
    return DeploymentSpec(
        deployment_id=deployment_id,
        profile_id=profile.profile_id,
        expected_alias=profile.api_alias,
        assignments=tuple(
            NodeAssignment(
                node.node_id,
                ("head" if node.node_id == serving_node.node_id else "worker")
                if shared
                else "single",
            )
            for node in nodes
        ),
        profile=_transport_facts(profile, required_memory),
        endpoint=endpoint_url(profile, serving_node),
        startup_timeout_seconds=float(profile.readiness.startup_timeout_s),
        stop_timeout_seconds=float(profile.safety.recovery_timeout_s),
        minimum_free_memory_bytes=minimum_before,
        post_stop_free_memory_bytes=minimum_after,
        readiness_poll_seconds=float(profile.readiness.poll_interval_s),
    )


def shared_deployment_id(profile_id: str) -> str:
    """The id of a shared profile's only deployment, which labels its containers."""
    return f"dep-{profile_id}"


def endpoint_url(profile: ModelProfile, node: NodeConfig) -> str:
    """The profile's OpenAI-compatible base URL on ``node``."""
    endpoint = profile.endpoint
    return f"{endpoint.scheme}://{node.management_address}:{endpoint.port}"


def _transport_facts(profile: ModelProfile, required_memory: int) -> Mapping[str, Any]:
    """The JSON-compatible facts of the profile that the transports read."""
    runner = asdict(profile.runner)
    runner["kind"] = profile.runner.kind.value
    runner["launch_mode"] = profile.runner.launch_mode.value
    runner["node_environment"] = {
        node_id: dict(overlay)
        for node_id, overlay in profile.runner.node_environment.items()
    }
    artifact = asdict(profile.artifact)
    artifact["format"] = profile.artifact.format.value
    safety = asdict(profile.safety)
    safety["required_invariant_ids"] = sorted(profile.safety.required_invariant_ids)
    safety["maximum_swap_used_bytes"] = profile.safety.maximum_swap_used_mib * MIB
    canary = profile.readiness.completion_canary
    return {
        "profile_id": profile.profile_id,
        "revision": profile.revision,
        "origin": profile.origin.value,
        "backend": profile.backend.value,
        "deployment_mode": profile.deployment_mode.value,
        "runner": runner,
        "artifact": artifact,
        "runtime": asdict(profile.runtime),
        "safety": safety,
        "completion_canary": {
            "enabled": canary.enabled,
            "timeout_s": canary.timeout_s,
            "max_tokens": canary.max_tokens,
            "prompt": canary.prompt,
            "completion_path": profile.endpoint.completion_path,
        },
        "required_memory_bytes": required_memory,
    }
