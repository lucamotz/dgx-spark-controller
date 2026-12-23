# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Offline catalog responses shared by catalog, recipe, setup, and host tests."""

from __future__ import annotations

import copy
import json
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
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
_DEEPSEEK_SHARD_NAMES = [
    f"model-{index:05d}-of-{DEEPSEEK_SHARDS:05d}.safetensors"
    for index in range(1, DEEPSEEK_SHARDS + 1)
]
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


@contextmanager
def expect_error(case: unittest.TestCase, code: str) -> Iterator[Any]:
    """Expect a ``CatalogError`` with ``code``; yields the ``assertRaises`` context."""
    with case.assertRaises(CatalogError) as context:
        yield context
    case.assertEqual(code, context.exception.code)


def model_routes(model: dict[str, Any], config: Any = None) -> dict[str, Any]:
    """Hub routes for a model API document and, unless ``None``, its config.json."""
    hub = "https://huggingface.co"
    routes = {f"{hub}/api/models/{model['id']}?blobs=true": model}
    if config is not None:
        routes[f"{hub}/{model['id']}/resolve/{model['sha']}/config.json"] = config
    return routes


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
    """The length field and JSON header of a shard; ``tensors`` maps names to sizes."""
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
    routes = {
        **model_routes(
            fixture("hf_model_qwen3_8b.json"), fixture("hf_config_qwen3_8b.json")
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
        _DEEPSEEK_SHARD_NAMES,
        _deepseek_per_shard(DEEPSEEK_WEIGHT_BYTES),
        _deepseek_per_shard(DEEPSEEK_ROUTED_EXPERT_BYTES),
        _deepseek_per_shard(DEEPSEEK_ENGRAM_TABLE_BYTES),
        strict=True,
    )
    root = f"https://huggingface.co/{DEEPSEEK_REPO}/resolve/{DEEPSEEK_REVISION}"
    return RoutePrefix(
        {
            f"{root}/{name}": safetensors_prefix(
                {
                    "layers.1.ffn.experts.0.w1.weight": routed,
                    "layers.1.engram.embed.weight": engram,
                    # The rest of the shard, less room for this header.
                    "layers.1.attn.wq.weight": size - routed - engram - 4096,
                }
            )
            for name, size, routed, engram in shards
        }
    )


def deepseek_catalog(shard_headers: RoutePrefix | None = None) -> CatalogClient:
    """A catalog that knows DeepSeek V4.1 Flash: 48 shards, 384 experts, Engram.

    Like the real checkpoint, ``config.json`` nests the text model, and with it
    ``engram_layer_ids``, under ``text_config``.
    """
    sizes = _deepseek_per_shard(DEEPSEEK_WEIGHT_BYTES)
    model = {
        "id": DEEPSEEK_REPO,
        "sha": DEEPSEEK_REVISION,
        "config": {"architectures": ["DeepseekV41ForCausalLM"]},
        "siblings": [
            {"rfilename": "config.json", "size": 4_096},
            {"rfilename": "model.safetensors.index.json", "size": 2_000_000},
            *(
                {"rfilename": name, "size": size}
                for name, size in zip(_DEEPSEEK_SHARD_NAMES, sizes, strict=True)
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
    return CatalogClient(
        env={},
        get_json=RouteGetJson(model_routes(model, config)),
        get_prefix=shard_headers or deepseek_shard_headers(),
    )
