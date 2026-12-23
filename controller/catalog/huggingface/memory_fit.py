# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Advisory per-node memory fit of a model's weights on DGX Sparks.

This is arithmetic over weight bytes, not a qualification: KV-cache layout,
activation peaks, CUDA graphs and the GB10 runtime are proven only by a live
readiness check and canary.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from controller.catalog import http
from controller.catalog.http import CatalogError
from controller.catalog.huggingface.model_info import HFModelInfo, format_gib

DGX_SPARK_MEMORY_BYTES = 128 * 1024**3
# The vLLM --gpu-memory-utilization that the estimate assumes.
GPU_MEMORY_UTILIZATION = 0.85
# The share of the usable memory that must remain for KV cache and activations.
MIN_KV_HEADROOM_FRACTION = 0.05
MAX_NODE_COUNT = 64


@dataclass(frozen=True)
class FitEstimate:
    """The memory fit for one placement and node count.

    ``weights_per_node_bytes`` and ``headroom_per_node_bytes`` are ``None``
    when a size the placement needs is unknown.
    """

    node_count: int
    weights_per_node_bytes: int | None
    usable_per_node_bytes: int
    headroom_per_node_bytes: int | None
    required_headroom_bytes: int
    fits: bool
    message: str
    placement: str
    engram_on_disk: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fit_message(layout: str, per_node: int, usable: int, required: int) -> str:
    headroom = usable - per_node
    weights = f"{format_gib(per_node)} of weights per node"
    budget = f"{format_gib(usable)} usable at {GPU_MEMORY_UTILIZATION:.0%} utilization"
    if headroom >= required:
        return (
            f"Fits on {layout}: {weights} leaves {format_gib(headroom)} of the "
            f"{budget} for KV cache and activations."
        )
    if headroom < 0:
        return f"Does not fit on {layout}: {weights} exceeds the {budget}."
    return (
        f"Does not fit on {layout}: {weights} leaves only {format_gib(headroom)} of "
        f"the {budget}, below the {format_gib(required)} needed for KV cache and "
        "activations."
    )


def estimate_fit(
    info: HFModelInfo,
    node_count: int,
    placement: str = "tensor",
    engram_on_disk: bool = False,
) -> FitEstimate:
    """Estimate whether the weights fit on ``node_count`` DGX Sparks.

    The resident weights are all weight bytes, less the Engram tables when those
    stay on each node's disk. The ``tensor`` placement splits them evenly between
    the nodes. The ``expert`` placement runs one rank per node, splits only the
    routed experts and replicates the rest. An estimate that needs an unknown size
    never fits.

    Raises:
        CatalogError: ``invalid_fit_parameters`` for a node count outside 1 to
            ``MAX_NODE_COUNT`` or another placement.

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
    routed = info.routed_expert_bytes if placement == "expert" else 0
    engram = info.engram_table_bytes if engram_on_disk else 0
    per_node: int | None = None
    headroom: int | None = None
    cannot_estimate = f"so memory fit on {layout} cannot be estimated."
    if not http.is_int(info.weight_bytes) or info.weight_bytes <= 0:
        message = f"Weight size is unknown, {cannot_estimate}"
    elif routed is None or engram is None:
        message = (
            "The tensor sizes in the safetensors headers are unknown, "
            f"{cannot_estimate}"
        )
    else:
        resident = info.weight_bytes - engram
        split = routed if placement == "expert" else resident
        # Every node holds the unsplit rest plus ceil(split / node_count).
        per_node = resident - split - (-split // node_count)
        headroom = usable - per_node
        message = _fit_message(layout, per_node, usable, required)
    return FitEstimate(
        node_count=node_count,
        weights_per_node_bytes=per_node,
        usable_per_node_bytes=usable,
        headroom_per_node_bytes=headroom,
        required_headroom_bytes=required,
        fits=headroom is not None and headroom >= required,
        message=message,
        placement=placement,
        engram_on_disk=engram_on_disk,
    )
