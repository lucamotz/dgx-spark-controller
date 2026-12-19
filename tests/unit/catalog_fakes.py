# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Offline catalog responses shared by catalog, recipe, setup, and host tests."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from controller.catalog.http import CatalogError
from controller.recipes.catalog_client import CatalogClient

FIXTURES = Path(__file__).parents[1] / "fixtures" / "catalog"
QWEN_LINK = "https://huggingface.co/Qwen/Qwen3-8B"
DEEPSEEK_REPO = "deepseek-ai/DeepSeek-V4.1-Flash"
DEEPSEEK_LINK = f"https://huggingface.co/{DEEPSEEK_REPO}"
DEEPSEEK_REVISION = "4f1c0a9e2b7d3c6e8a5f0b1d9c2e7a3f6b8d0c4e"
DEEPSEEK_WEIGHT_BYTES = 510_290_000_000
DEEPSEEK_SHARDS = 48
# Routed-expert and Engram embedding bytes in the real 314113f8 checkpoint.
DEEPSEEK_ROUTED_EXPERT_BYTES = 295_997_276_160
DEEPSEEK_ENGRAM_TABLE_BYTES = 202_758_032_400
# Malformed upstream JSON values that every parser must reject as CatalogError.
JUNK = [
    None,
    0,
    -1,
    True,
    False,
    1.5,
    "",
    "x",
    "<script>",
    [],
    [None],
    [{}],
    {},
    {"a": 1},
    10**30,
    -(10**30),
]


def fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class RouteGetJson:
    """A ``get_json`` that answers exact URLs from ``routes`` and records calls.

    A ``CatalogError`` route is raised; a URL without a route fails the test.
    """

    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.calls: list[tuple[str, dict[str, str], int | None]] = []

    def __call__(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        max_bytes: int | None = None,
        **_kwargs: Any,
    ) -> Any:
        self.calls.append((url, dict(headers or {}), max_bytes))
        if url not in self.routes:
            raise AssertionError(f"unexpected request {url}")
        value = self.routes[url]
        if isinstance(value, CatalogError):
            raise value
        return copy.deepcopy(value)

    @property
    def urls(self) -> list[str]:
        return [url for url, _, _ in self.calls]


def safetensors_prefix(tensors: dict[str, int]) -> bytes:
    """A safetensors file's length field and JSON header for back-to-back tensors.

    Args:
        tensors: Tensor name to byte size, in file order.

    """
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, size in tensors.items():
        header[name] = {
            "dtype": "U8",
            "shape": [size],
            "data_offsets": [offset, offset + size],
        }
        offset += size
    raw = json.dumps(header).encode()
    return len(raw).to_bytes(8, "little") + raw


class RoutePrefix:
    """A ``get_hf_file_prefix`` that answers exact URLs from ``files``.

    It records ``(url, length, headers)`` calls. A ``CatalogError`` route is
    raised; a URL without a route fails the test.
    """

    def __init__(self, files: dict[str, bytes | CatalogError]) -> None:
        self.files = files
        self.calls: list[tuple[str, int, dict[str, str]]] = []

    def __call__(
        self,
        url: str,
        length: int,
        *,
        headers: dict[str, str] | None = None,
        **_kwargs: Any,
    ) -> bytes:
        self.calls.append((url, length, dict(headers or {})))
        if url not in self.files:
            raise AssertionError(f"unexpected request {url}")
        value = self.files[url]
        if isinstance(value, CatalogError):
            raise value
        return value[:length]


def fixture_catalog() -> CatalogClient:
    """A catalog that knows Qwen/Qwen3-8B and vLLM v0.31.0 from recordings."""
    model = fixture("hf_model_qwen3_8b.json")
    hub = "https://huggingface.co"
    routes = {
        f"{hub}/api/models/Qwen/Qwen3-8B?blobs=true": model,
        f"{hub}/Qwen/Qwen3-8B/resolve/{model['sha']}/config.json": fixture(
            "hf_config_qwen3_8b.json"
        ),
        "https://api.github.com/repos/vllm-project/vllm/releases?per_page=30": (
            fixture("gh_vllm_releases.json")
        ),
        "https://hub.docker.com/v2/repositories/vllm/vllm-openai/tags/v0.31.0": (
            fixture("dockerhub_tag_v0.31.0.json")
        ),
    }
    return CatalogClient(env={}, get_json=RouteGetJson(routes))


def _deepseek_per_shard(total: int) -> list[int]:
    part = total // DEEPSEEK_SHARDS
    return [part] * (DEEPSEEK_SHARDS - 1) + [total - part * (DEEPSEEK_SHARDS - 1)]


def deepseek_shard_headers() -> RoutePrefix:
    """DeepSeek V4.1 Flash shard headers with the real checkpoint's routed-expert
    and Engram embedding bytes."""
    shards = zip(
        _deepseek_per_shard(DEEPSEEK_WEIGHT_BYTES),
        _deepseek_per_shard(DEEPSEEK_ROUTED_EXPERT_BYTES),
        _deepseek_per_shard(DEEPSEEK_ENGRAM_TABLE_BYTES),
        strict=True,
    )
    root = f"https://huggingface.co/{DEEPSEEK_REPO}/resolve/{DEEPSEEK_REVISION}"
    return RoutePrefix(
        {
            f"{root}/model-{index:05d}-of-{DEEPSEEK_SHARDS:05d}.safetensors": (
                safetensors_prefix(
                    {
                        f"layers.{index}.ffn.experts.0.w1.weight": routed,
                        f"layers.{index}.engram.embed.weight": engram,
                        # The rest of the shard, less room for this header.
                        f"layers.{index}.attn.wq.weight": size - routed - engram - 4096,
                    }
                )
            )
            for index, (size, routed, engram) in enumerate(shards, 1)
        }
    )


def deepseek_catalog(shard_headers: RoutePrefix | None = None) -> CatalogClient:
    """A catalog that knows DeepSeek V4.1 Flash: 48 shards, 384 experts, Engram.

    Like the real checkpoint, ``config.json`` nests the text model, and with it
    ``engram_layer_ids``, under ``text_config``.

    Args:
        shard_headers: Header routes; ``deepseek_shard_headers()`` by default.

    """
    sizes = _deepseek_per_shard(DEEPSEEK_WEIGHT_BYTES)
    model = {
        "id": DEEPSEEK_REPO,
        "sha": DEEPSEEK_REVISION,
        "private": False,
        "gated": False,
        "config": {"architectures": ["DeepseekV41ForCausalLM"]},
        "siblings": [
            {"rfilename": "config.json", "size": 4_096},
            {"rfilename": "model.safetensors.index.json", "size": 2_000_000},
            *(
                {
                    "rfilename": f"model-{index:05d}-of-{DEEPSEEK_SHARDS:05d}"
                    ".safetensors",
                    "size": size,
                }
                for index, size in enumerate(sizes, 1)
            ),
        ],
    }
    config = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "text_config": {
            "max_position_embeddings": 1_048_576,
            "num_attention_heads": 64,
            "n_routed_experts": 384,
            "engram_layer_ids": [1, 14],
        },
    }
    hub = "https://huggingface.co"
    routes = {
        f"{hub}/api/models/{DEEPSEEK_REPO}?blobs=true": model,
        f"{hub}/{DEEPSEEK_REPO}/resolve/{DEEPSEEK_REVISION}/config.json": config,
    }
    return CatalogClient(
        env={},
        get_json=RouteGetJson(routes),
        get_prefix=shard_headers or deepseek_shard_headers(),
    )
