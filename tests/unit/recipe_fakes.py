# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Drafts, nodes, template runs and a service on fake nodes for recipe tests."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from catalog_fakes import QWEN_LINK, fixture_catalog
from harness import install_stubs, wait_until

from controller.config import parse_nodes_document
from controller.operations import OperationState
from controller.persistence import OperationJournal
from controller.recipes.local_images import LocalImageCatalog
from controller.recipes.nodeops import FakeRecipeNodeOps
from controller.recipes.render import NodeFacts, template_bytes
from controller.recipes.service import RecipeService
from controller.recipes.spec import (
    RecipeDraft,
    RecipeModel,
    RecipePlacement,
    RecipeRuntime,
    RecipeSettings,
)
from controller.recipes.store import RecipeStore

DIGEST = "sha256:" + "a" * 64
IMAGE_ID = "sha256:" + "b" * 64
NODES_DOCUMENT = {
    "schema_version": 1,
    "nodes": [
        {
            "id": node_id,
            "display_name": node_id,
            "ssh": {"address": address, "user": "spark", "key_path": "~/.ssh/k"},
            "management_address": address,
            "cluster_addresses": [cluster],
            "model_roots": ["/home/spark/models"],
            "endpoint_ports": {"start": 8000, "end": 8999},
        }
        for node_id, address, cluster in (
            ("spark-a", "192.0.2.10", "198.51.100.1"),
            ("spark-b", "192.0.2.11", "198.51.100.2"),
        )
    ],
}
NODES = {node.node_id: node for node in parse_nodes_document(NODES_DOCUMENT)}
SIX_NODES = {
    node.node_id: node
    for node in parse_nodes_document(
        {
            "schema_version": 1,
            "nodes": [
                {
                    "id": f"spark-{index}",
                    "display_name": f"DGX Spark {index}",
                    "ssh": {
                        "address": f"192.0.2.{10 + index}",
                        "user": "spark",
                        "key_path": "~/.ssh/k",
                    },
                    "management_address": f"192.0.2.{10 + index}",
                    "cluster_addresses": [f"198.51.100.{index}"],
                    "model_roots": ["/home/spark/models"],
                    "endpoint_ports": {"start": 8000, "end": 8999},
                }
                for index in range(1, 7)
            ],
        }
    )
}
BASE_IMAGE = f"vllm/vllm-openai@{DIGEST}"
LOCAL_IMAGE = "vllm-v0.35.0-engram-disk"
DOCKERFILE = "runtime/Dockerfile.overlay"
PATCH = "patches/0001-engram-disk-offload.patch"


def make_draft(**changes) -> RecipeDraft:
    draft = RecipeDraft(
        draft_id="r-0123456789ab",
        display_name="Qwen3-8B",
        served_alias="qwen3-8b",
        model=RecipeModel(
            repo_id="Qwen/Qwen3-8B",
            revision="b968826d9c46dd6066d109eabc6255188de91218",
            weight_bytes=16_000_000_000,
            weight_files=(("model-00001-of-00002.safetensors", 8_000_000_000),),
            max_position_embeddings=40_960,
        ),
        runtime=RecipeRuntime(
            release_tag="v0.31.0",
            reference=f"vllm/vllm-openai@{DIGEST}",
            arm64_digest=DIGEST,
        ),
        placement=RecipePlacement(
            node_ids=("spark-a", "spark-b"), head_node_id="spark-a"
        ),
    )
    return replace(draft, **changes)


def expert_draft(node_ids: tuple[str, ...] = ("spark-a", "spark-b")) -> RecipeDraft:
    draft = make_draft()
    return replace(
        draft,
        model=replace(draft.model, routed_experts=384),
        placement=RecipePlacement(node_ids=node_ids, head_node_id=node_ids[0]),
        settings=RecipeSettings(parallelism="expert"),
    )


def write_local_image(
    home: Path, dockerfile: str | None = None, **changes: Any
) -> LocalImageCatalog:
    """Pin a build context below ``home`` in ``<home>/config/local-images.json``."""
    context = home / "deploy" / "deepseek-v4.1-flash"
    if dockerfile is None:
        dockerfile = (
            f"ARG BASE_IMAGE={BASE_IMAGE}\n"
            "FROM ${BASE_IMAGE} AS patched\n"
            f"COPY {PATCH} /tmp/engram.patch\n"
            "FROM ${BASE_IMAGE}\n"
            "COPY --from=patched /tmp/engram.patch /tmp/engram.patch\n"
        )
    files = {
        DOCKERFILE: dockerfile.encode(),
        PATCH: b"--- a/vllm/config/engram.py\n+++ b/vllm/config/engram.py\n",
        "README.md": b"Not pinned, so never shipped.\n",
    }
    for name, data in files.items():
        (context / name).parent.mkdir(parents=True, exist_ok=True)
        (context / name).write_bytes(data)
    entry = {
        "id": LOCAL_IMAGE,
        "display_name": "vLLM v0.35.0 with Engram disk offload",
        "release_tag": "v0.35.0",
        "base_image": BASE_IMAGE,
        "context": "deploy/deepseek-v4.1-flash",
        "dockerfile": DOCKERFILE,
        "files": {
            name: hashlib.sha256(files[name]).hexdigest()
            for name in (DOCKERFILE, PATCH)
        },
        "features": ["engram-disk-offload"],
        **changes,
    }
    path = home / "config" / "local-images.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": 1, "images": [entry]}))
    return LocalImageCatalog(path, home)


def facts(node_id: str) -> NodeFacts:
    return NodeFacts(
        node_id=node_id,
        home="/home/spark",
        image_id=IMAGE_ID,
        vllm_version="0.31.0",
        manifest_sha256="c" * 64,
        manifest_path="model.safetensors.index.json",
        memory_total_bytes=128 * 1024**3,
    )


def stub_bin(root: Path, name: str, body: str) -> Path:
    bin_dir = root / "bin"
    bin_dir.mkdir(exist_ok=True)
    install_stubs(bin_dir, {name: body})
    return bin_dir


def run_template(
    root: Path, name: str, bin_dir: Path, **environment: str
) -> subprocess.CompletedProcess[str]:
    """Run one pinned template script with the stub commands first on PATH."""
    script = root / name
    script.write_bytes(template_bytes(name))
    return subprocess.run(
        ["bash", str(script)],
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", **environment},
        capture_output=True,
        text=True,
        check=False,
    )


class RecipeServiceTestCase(unittest.TestCase):
    """A RecipeService on two fake nodes, and steps its tests share."""

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.journal = OperationJournal()
        self.ops = FakeRecipeNodeOps(list(NODES))
        self.generated: list[str] = []
        self.removed: list[str] = []
        self.services: list[RecipeService] = []
        self.service = self._service()
        self.profiles_dir = self.root / "profiles"

    def tearDown(self) -> None:
        for service in self.services:
            service.close(wait=True)
        self.journal.close()
        self.directory.cleanup()

    def _service(self, **overrides: Any) -> RecipeService:
        options: dict[str, Any] = {
            "store": RecipeStore(self.root / "recipes"),
            "journal": self.journal,
            "catalog": fixture_catalog(),
            "nodes_provider": lambda: NODES,
            "node_ops_provider": lambda: self.ops,
            "generated_profiles_dir": self.root / "profiles",
            "on_profile_generated": self.generated.append,
            "on_profiles_removed": self.removed.extend,
            "poll_interval_seconds": 0,
            "progress_interval_seconds": 0,
        }
        options.update(overrides)
        service = RecipeService(**options)
        self.services.append(service)
        return service

    def _slow_service(self) -> RecipeService:
        self.ops.polls_per_step = 40
        return self._service(poll_interval_seconds=0.005, progress_interval_seconds=60)

    def _create(self, **extra) -> dict:
        body = {
            "model_link": QWEN_LINK,
            "release_tag": "v0.31.0",
            "node_ids": ["spark-a", "spark-b"],
            **extra,
        }
        return self.service.create_draft(body)

    def _submit_prepare(
        self, service: RecipeService | None = None, **extra: Any
    ) -> tuple[str, str]:
        """Create a draft and queue its prepare; return draft and operation ids."""
        draft_id = self._create(**extra)["draft_id"]
        operation = (service or self.service).submit_prepare(
            draft_id, idempotency_key=f"prepare-{draft_id}"
        )
        return draft_id, operation.id

    def _wait(self, operation_id: str) -> OperationState:
        def finished() -> Any:
            record = self.journal.get_operation(operation_id)
            return record if record is not None and record.state.terminal else None

        return self._wait_until(finished, "operation did not finish").state

    def _wait_until(
        self, predicate: Callable[[], Any], failure: str = "condition not reached"
    ) -> Any:
        return wait_until(self, predicate, message=failure)

    def _wait_for_progress(self, operation_id: str) -> None:
        self._wait_until(lambda: "prepare_progress" in self._codes(operation_id))

    def _codes(self, operation_id: str) -> list[str]:
        return [event.code for event in self.journal.events(operation_id)]

    def _prepared(self, **extra) -> tuple[str, str]:
        draft_id, operation_id = self._submit_prepare(**extra)
        self.assertEqual(OperationState.SUCCEEDED, self._wait(operation_id))
        return draft_id, self.service.get_draft(draft_id)["profile_id"]

    def _working_directory(self, profile_id: str) -> str:
        document = json.loads((self.profiles_dir / f"{profile_id}.json").read_text())
        return document["runner"]["working_directory"]
