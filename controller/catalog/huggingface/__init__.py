# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Hugging Face model links, pinned model metadata, and memory-fit estimates.

An inspection runs ``links`` -> ``model_info`` -> ``tensor_split`` -> ``memory_fit``.
"""

from __future__ import annotations

from controller.catalog.huggingface.links import HFReference, parse_hf_link
from controller.catalog.huggingface.memory_fit import (
    DGX_SPARK_MEMORY_BYTES,
    FitEstimate,
    estimate_fit,
)
from controller.catalog.huggingface.model_info import (
    GIB,
    HFModelInfo,
    WeightFile,
    default_served_alias,
    fetch_model_info,
)
from controller.catalog.huggingface.tensor_split import (
    MAX_HEADER_SHARDS,
    SAFETENSORS_HEADER_MAX_BYTES,
    fetch_tensor_split,
)

__all__ = [
    "DGX_SPARK_MEMORY_BYTES",
    "GIB",
    "MAX_HEADER_SHARDS",
    "SAFETENSORS_HEADER_MAX_BYTES",
    "FitEstimate",
    "HFModelInfo",
    "HFReference",
    "WeightFile",
    "default_served_alias",
    "estimate_fit",
    "fetch_model_info",
    "fetch_tensor_split",
    "parse_hf_link",
]
