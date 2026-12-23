# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Drafts, nodes, template runs and a service on fake nodes for recipe tests."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from catalog_fakes import QWEN_LINK, fixture_catalog
from harness import install_stubs, wait_until

from controller.config import parse_nodes_document
from controller.domain import NodeConfig
from controller.operations import OperationState
from controller.persistence import OperationJournal
from controller.recipes.local_images import LocalImageCatalog
from controller.recipes.nodeops import FakeRecipeNodeOps
from controller.recipes.render import (
    NodeFacts,
    RenderedRecipe,
    render_recipe,
    template_bytes,
)
from controller.recipes.service import RecipeService
from controller.recipes.spec import (
    RecipeDraft,
    RecipeError,
    RecipeModel,
    RecipePlacement,
    RecipeRuntime,
    RecipeSettings,
)
from controller.recipes.store import RecipeStore

DIGEST = "sha256:" + "a" * 64
IMAGE_ID = "sha256:" + "b" * 64
BASE_IMAGE = f"vllm/vllm-openai@{DIGEST}"
LOCAL_IMAGE = "vllm-v0.35.0-engram-disk"
DOCKERFILE = "runtime/Dockerfile.overlay"
PATCH = "patches/0001-engram-disk-offload.patch"
RELEASE_RUNTIME = RecipeRuntime(
    release_tag="v0.31.0", reference=BASE_IMAGE, arm64_digest=DIGEST
)
LOCAL_RUNTIME = replace(
    RELEASE_RUNTIME,
    local_image=LOCAL_IMAGE,
    build_sha256="d" * 64,
    features=("engram-disk-offload",),
)


def _nodes(*addresses: tuple[str, str, str]) -> dict[str, NodeConfig]:
    """Configured nodes from ``(id, management address, cluster address)``."""
    document = {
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
            for node_id, address, cluster in addresses
        ],
    }
    return {node.node_id: node for node in parse_nodes_document(document)}


NODES = _nodes(
    ("spark-a", "192.0.2.10", "198.51.100.1"),
    ("spark-b", "192.0.2.11", "198.51.100.2"),
)
SIX_NODES = _nodes(
    *(
        (f"spark-{index}", f"192.0.2.{10 + index}", f"198.51.100.{index}")
        for index in range(1, 7)
    )
)


@contextlib.contextmanager
def recipe_error(test: unittest.TestCase, code: str) -> Iterator[Any]:
    """Require a ``RecipeError`` with ``code``; yields the ``assertRaises`` context."""
    with test.assertRaises(RecipeError) as raised:
        yield raised
    test.assertEqual(code, raised.exception.code)


def make_draft(**changes: Any) -> RecipeDraft:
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
        runtime=RELEASE_RUNTIME,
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


def facts(node_id: str, **changes: Any) -> NodeFacts:
    reported = NodeFacts(
        node_id=node_id,
        home="/home/spark",
        image_id=IMAGE_ID,
        vllm_version="0.31.0",
        manifest_sha256="c" * 64,
        manifest_path="model.safetensors.index.json",
        memory_total_bytes=128 * 1024**3,
    )
    return replace(reported, **changes)


def render(draft: RecipeDraft, **worker_changes: Any) -> RenderedRecipe:
    """Render ``draft`` from what ``NODES`` report; the worker may differ."""
    reported = {
        "spark-a": facts("spark-a"),
        "spark-b": facts("spark-b", **worker_changes),
    }
    return render_recipe(draft, NODES, reported, prepare_id="00aa11bb22")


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


def start_rank(
    root: Path, environment: Mapping[str, str], model_dir: str
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run ``start.sh`` for one rank whose weights are in ``root/models``.

    Returns the result and the ``docker run`` argv, empty if docker never ran.
    """
    weights = root / "models" / model_dir
    weights.mkdir(parents=True, exist_ok=True)
    (weights / "config.json").write_text("{}")
    bin_dir = stub_bin(
        root,
        "docker",
        'case "$1" in\n'
        "  container) exit 1 ;;\n"
        '  image) echo "$STUB_IMAGE_ID" ;;\n'
        '  run) printf "%s\\n" "$@" > "$DOCKER_LOG" ;;\n'
        "esac\n",
    )
    stub_bin(
        root,
        "ip",
        "for index in 1 2 3 4 5 6; do\n"
        '  echo "$((index + 2)): enp1s0f0np0    inet 198.51.100.$index/24"\n'
        "done\n",
    )
    values = {**environment, "MODEL_ROOT": str(root / "models")}
    env_file = root / "recipe.env"
    env_file.write_text("".join(f"{key}={value}\n" for key, value in values.items()))
    log = root / "docker.log"
    log.unlink(missing_ok=True)
    result = run_template(
        root,
        "start.sh",
        bin_dir,
        ENV_FILE=str(env_file),
        DOCKER_LOG=str(log),
        STUB_IMAGE_ID=environment["VLLM_HEAD_IMAGE_ID"],
    )
    return result, log.read_text().splitlines() if log.exists() else []


class RecipeServiceTestCase(unittest.TestCase):
    """A ``RecipeService`` on fake nodes, and the steps its tests share."""

    nodes: Mapping[str, NodeConfig] = NODES

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.profiles_dir = self.root / "profiles"
        self.profiles_dir.mkdir()
        self.reviewed_dir = self.root / "config" / "profiles"
        self.reviewed_dir.mkdir(parents=True)
        self.journal = OperationJournal()
        self.addCleanup(self.journal.close)
        self.ops = FakeRecipeNodeOps(list(self.nodes))
        self.generated: list[str] = []
        self.removed: list[str] = []
        self.service = self._service()

    def _service(self, **overrides: Any) -> RecipeService:
        options: dict[str, Any] = {
            "store": RecipeStore(self.root / "recipes"),
            "journal": self.journal,
            "catalog": fixture_catalog(),
            "nodes_provider": lambda: self.nodes,
            "node_ops_provider": lambda: self.ops,
            "generated_profiles_dir": self.profiles_dir,
            "profile_dirs": (self.reviewed_dir,),
            "on_profile_generated": self.generated.append,
            "on_profiles_removed": self.removed.extend,
            "poll_interval_seconds": 0,
            "progress_interval_seconds": 0,
        }
        service = RecipeService(**(options | overrides))
        self.addCleanup(service.close, wait=True)
        return service

    def _slow_service(self) -> RecipeService:
        self.ops.polls_per_step = 40
        return self._service(poll_interval_seconds=0.005, progress_interval_seconds=60)

    def _create(self, **extra: Any) -> dict[str, Any]:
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
        def finished() -> OperationState | None:
            record = self.journal.get_operation(operation_id)
            return record.state if record and record.state.terminal else None

        return wait_until(self, finished, message="operation did not finish")

    def _wait_for_progress(self, operation_id: str) -> None:
        wait_until(self, lambda: "prepare_progress" in self._codes(operation_id))

    def _codes(self, operation_id: str) -> list[str]:
        return [event.code for event in self.journal.events(operation_id)]

    def _error_code(self, operation_id: str) -> str | None:
        return self.journal.get_operation(operation_id).error_code

    def _prepared(self, **extra: Any) -> tuple[str, str]:
        draft_id, operation_id = self._submit_prepare(**extra)
        self.assertEqual(OperationState.SUCCEEDED, self._wait(operation_id))
        return draft_id, self.service.get_draft(draft_id)["profile_id"]

    def _working_directory(self, profile_id: str) -> str:
        document = json.loads((self.profiles_dir / f"{profile_id}.json").read_text())
        return document["runner"]["working_directory"]
