# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Cached access to Hugging Face and vLLM release metadata for the recipe builder.

The optional ``HF_TOKEN`` and ``GITHUB_TOKEN`` environment variables of the
controller host are read here, sent only as request headers, and never stored,
logged or returned to the browser. Weight downloads use each node's own token.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from typing import Any

from controller.catalog import huggingface, vllm_releases
from controller.catalog.http import TTLCache, get_hf_file_prefix, get_json


class CatalogClient:
    """Caches the catalog modules' answers; tests inject the fetchers."""

    def __init__(
        self,
        *,
        env: Mapping[str, str] | None = None,
        get_json: Callable[..., Any] = get_json,
        get_prefix: Callable[..., bytes] = get_hf_file_prefix,
    ) -> None:
        self._env = os.environ if env is None else env
        self._get_json = get_json
        self._get_prefix = get_prefix
        self._cache = TTLCache(ttl_seconds=600.0, max_entries=256)

    def model_info(self, link: str) -> huggingface.HFModelInfo:
        reference = huggingface.parse_hf_link(link)
        token = self._env.get("HF_TOKEN") or None
        key = ("model", reference.repo_id, reference.revision or "main", bool(token))
        return self._cache.get_or_compute(
            key,
            lambda: huggingface.fetch_model_info(
                reference, token=token, get_json=self._get_json
            ),
        )

    def tensor_split(self, info: huggingface.HFModelInfo) -> huggingface.HFModelInfo:
        """``info`` with its shard headers' tensor sizes; failures are not cached."""
        token = self._env.get("HF_TOKEN") or None
        return self._cache.get_or_compute(
            ("tensor-split", info, bool(token)),
            lambda: huggingface.fetch_tensor_split(
                info, token=token, get_prefix=self._get_prefix
            ),
        )

    def releases(
        self, *, include_prereleases: bool = False
    ) -> list[vllm_releases.VllmRelease]:
        token = self._env.get("GITHUB_TOKEN") or None
        key = ("releases", include_prereleases)
        return self._cache.get_or_compute(
            key,
            lambda: vllm_releases.list_releases(
                include_prereleases=include_prereleases,
                token=token,
                get_json=self._get_json,
            ),
        )

    def runtime_image(
        self, release_tag: str, cuda_variant: str = "default"
    ) -> vllm_releases.RuntimeImage:
        key = ("image", release_tag, cuda_variant)
        return self._cache.get_or_compute(
            key,
            lambda: vllm_releases.resolve_release_image(
                release_tag, cuda_variant=cuda_variant, get_json=self._get_json
            ),
        )
