# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Routed-expert and Engram table sizes from the safetensors shard headers.

Only a shard's header lists tensor sizes. ``fetch_tensor_split`` reads the
untrusted JSON headers at the pinned commit, never weights (ADR-0012).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from controller.catalog import http
from controller.catalog.huggingface.model_info import (
    HFModelInfo,
    WeightFile,
    auth_headers,
    file_url,
    shape_error,
)

SAFETENSORS_HEADER_MAX_BYTES = http.MAX_PREFIX_BYTES - 8
HEADER_FETCH_WORKERS = 8
MAX_HEADER_SHARDS = 256

# Routed experts in DeepSeek, Kimi, Qwen MoE, Mixtral, gpt-oss and Llama 4
# checkpoints; ``shared_experts`` and ``shared_expert`` stay replicated.
_ROUTED_EXPERT_RE = re.compile(r"\.experts\.")
_ENGRAM_TABLE_RE = re.compile(r"\.engram\.embed\.")


def _split_header(header: bytes, data_bytes: int) -> tuple[int, int]:
    """Routed-expert and Engram table bytes listed in one shard's JSON header.

    ``data_bytes`` is the size of the shard's data section, which every tensor
    must lie within and which their sizes together must not exceed.
    """
    try:
        tensors = json.loads(header)
    except (ValueError, RecursionError):
        raise shape_error("a safetensors header is not JSON") from None
    if not isinstance(tensors, dict):
        raise shape_error("a safetensors header is not an object")
    routed = engram = total = 0
    for name, entry in tensors.items():
        if name == "__metadata__":
            continue
        offsets = entry.get("data_offsets") if isinstance(entry, dict) else None
        if not (
            isinstance(offsets, list)
            and len(offsets) == 2
            and all(http.is_int(offset) for offset in offsets)
            and 0 <= offsets[0] <= offsets[1] <= data_bytes
        ):
            raise shape_error("a safetensors header has invalid tensor offsets")
        size = offsets[1] - offsets[0]
        total += size
        if _ENGRAM_TABLE_RE.search(name):
            engram += size
        elif _ROUTED_EXPERT_RE.search(name):
            routed += size
    if total > data_bytes:
        raise shape_error("a safetensors header lists more bytes than its shard")
    return routed, engram


def _read_shard_split(
    get_prefix: Callable[..., bytes],
    url: str,
    size_bytes: int,
    headers: dict[str, str] | None,
) -> tuple[int, int]:
    """Read a shard's 8-byte header length, then its header, and split its bytes."""
    length = int.from_bytes(get_prefix(url, 8, headers=headers), "little")
    if not 2 <= length <= min(SAFETENSORS_HEADER_MAX_BYTES, size_bytes - 8):
        raise shape_error("a safetensors header length is implausible")
    header = get_prefix(url, 8 + length, headers=headers)[8:]
    return _split_header(header, size_bytes - 8 - length)


def fetch_tensor_split(
    info: HFModelInfo,
    *,
    token: str | None = None,
    get_prefix: Callable[..., bytes] = http.get_hf_file_prefix,
) -> HFModelInfo:
    """Add the routed-expert and Engram table bytes from the shard headers.

    Returns ``info`` unchanged, without a request, unless it is a safetensors
    model whose config names routed experts or Engram layers.

    Raises:
        CatalogError: ``invalid_token``, a transport error from ``get_prefix``, or
            ``upstream_unavailable`` for too many shards, a malformed header, or
            headers without the tensors the config reports.

    """
    if info.weight_format != "safetensors" or not (
        info.routed_experts or info.engram_layers
    ):
        return info
    if len(info.weight_files) > MAX_HEADER_SHARDS:
        raise shape_error(f"more than {MAX_HEADER_SHARDS} safetensors shards")
    headers = auth_headers(token)

    def split(item: WeightFile) -> tuple[int, int]:
        url = file_url(info.repo_id, info.revision, item.name)
        return _read_shard_split(get_prefix, url, item.size_bytes, headers)

    pool = ThreadPoolExecutor(
        max_workers=HEADER_FETCH_WORKERS, thread_name_prefix="dgx-catalog-headers"
    )
    try:
        splits = list(pool.map(split, info.weight_files))
    finally:
        # After the first failure the queued shards need no request.
        pool.shutdown(cancel_futures=True)
    routed = sum(routed_bytes for routed_bytes, _ in splits)
    engram = sum(engram_bytes for _, engram_bytes in splits)
    # Tensors whose names the patterns miss would count as replicated weights.
    if (info.routed_experts and not routed) or (info.engram_layers and not engram):
        raise shape_error(
            "the safetensors headers name no routed-expert or Engram table tensors"
        )
    return replace(info, routed_expert_bytes=routed, engram_table_bytes=engram)
