# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Advisory per-node memory fit of a model's weights on DGX Sparks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from controller.catalog import http
from controller.catalog.http import CatalogError
from controller.catalog.huggingface.model_info import HFModelInfo, format_gib

DGX_SPARK_MEMORY_BYTES = 128 * 1024**3
GPU_MEMORY_UTILIZATION = 0.85
MIN_KV_HEADROOM_FRACTION = 0.05
MAX_NODE_COUNT = 64


@dataclass(frozen=True)
class FitEstimate:
    """Advisory per-node memory fit for one placement and node count.

    ``weights_per_node_bytes`` and ``headroom_per_node_bytes`` are ``None``
    when a size the placement needs is unknown.
    """

    node_count: int
    weights_per_node_bytes: int | None
    usable_per_node_bytes: int
    headroom_per_node_bytes: int | None
    fits: bool
    message: str
    required_headroom_bytes: int = 0
    placement: str = "tensor"
    engram_on_disk: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "node_count": self.node_count,
            "weights_per_node_bytes": self.weights_per_node_bytes,
            "usable_per_node_bytes": self.usable_per_node_bytes,
            "headroom_per_node_bytes": self.headroom_per_node_bytes,
            "required_headroom_bytes": self.required_headroom_bytes,
            "fits": self.fits,
            "message": self.message,
            "placement": self.placement,
            "engram_on_disk": self.engram_on_disk,
        }


def estimate_fit(
    info: HFModelInfo,
    node_count: int,
    placement: str = "tensor",
    engram_on_disk: bool = False,
) -> FitEstimate:
    """Estimate whether the weights fit on ``node_count`` DGX Sparks.

    ``usable = DGX_SPARK_MEMORY_BYTES * GPU_MEMORY_UTILIZATION`` (the vLLM
    ``--gpu-memory-utilization`` the estimate assumes). The resident weights
    are ``weight_bytes``, less ``engram_table_bytes`` when the Engram tables
    stay on disk. The tensor placement splits them evenly,
    ``ceil(resident / node_count)`` per node. The expert placement, one rank
    per node, splits only the routed experts and replicates the rest:
    ``resident - routed_expert_bytes + ceil(routed_expert_bytes / node_count)``.
    The model fits when the remaining headroom is at least 5% of usable for KV
    cache and activations. An estimate that needs an unknown size never fits.

    Args:
        info: Metadata from ``fetch_model_info``.
        node_count: Node count, 1 to ``MAX_NODE_COUNT``.
        placement: ``"tensor"`` or ``"expert"``.
        engram_on_disk: Whether the Engram tables stay on each node's disk.

    Returns:
        The estimate with a one-sentence explanation.

    Raises:
        CatalogError: ``invalid_fit_parameters`` for an out-of-range node count
            or another placement.

    """
    if (
        not http.is_int(node_count)
        or not 1 <= node_count <= MAX_NODE_COUNT
        or placement not in ("tensor", "expert")
    ):
        raise CatalogError(
            "invalid_fit_parameters",
            f"Node count must be an integer from 1 to {MAX_NODE_COUNT} and the "
            "placement 'tensor' or 'expert'.",
        )
    usable = int(DGX_SPARK_MEMORY_BYTES * GPU_MEMORY_UTILIZATION)
    required = math.ceil(usable * MIN_KV_HEADROOM_FRACTION)
    nodes = "1 node" if node_count == 1 else f"{node_count} nodes"
    variant = ", Engram tables on disk" if engram_on_disk else ""
    layout = f"{nodes} ({placement} parallelism{variant})"
    weight_bytes = info.weight_bytes
    routed = info.routed_expert_bytes if placement == "expert" else 0
    engram = info.engram_table_bytes if engram_on_disk else 0
    per_node: int | None = None
    if not http.is_int(weight_bytes) or weight_bytes <= 0:
        unknown = "Weight size is unknown"
    elif routed is None or engram is None:
        unknown = "The tensor sizes in the safetensors headers are unknown"
    elif placement == "tensor":
        per_node = -(-(weight_bytes - engram) // node_count)
    else:
        per_node = weight_bytes - engram - routed - (-routed // node_count)
    if per_node is None:
        return FitEstimate(
            node_count=node_count,
            weights_per_node_bytes=None,
            usable_per_node_bytes=usable,
            headroom_per_node_bytes=None,
            fits=False,
            message=f"{unknown}, so memory fit on {layout} cannot be estimated.",
            required_headroom_bytes=required,
            placement=placement,
            engram_on_disk=engram_on_disk,
        )
    headroom = usable - per_node
    fits = headroom >= required
    budget = f"{format_gib(usable)} usable at {GPU_MEMORY_UTILIZATION:.0%} utilization"
    if fits:
        message = (
            f"Fits on {layout}: {format_gib(per_node)} of weights per node leaves "
            f"{format_gib(headroom)} of the {budget} for KV cache and activations."
        )
    elif headroom < 0:
        message = (
            f"Does not fit on {layout}: {format_gib(per_node)} of weights per node "
            f"exceeds the {budget}."
        )
    else:
        message = (
            f"Does not fit on {layout}: {format_gib(per_node)} of weights per node "
            f"leaves only {format_gib(headroom)} of the {budget}, below the "
            f"{format_gib(required)} needed for KV cache and activations."
        )
    return FitEstimate(
        node_count=node_count,
        weights_per_node_bytes=per_node,
        usable_per_node_bytes=usable,
        headroom_per_node_bytes=headroom,
        fits=fits,
        message=message,
        required_headroom_bytes=required,
        placement=placement,
        engram_on_disk=engram_on_disk,
    )
