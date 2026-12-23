# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""The recipe node operations of fake mode."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping

from controller.recipes.nodeops import (
    LingerStatus,
    PrepareStatus,
    require_recipe_directory,
)
from controller.recipes.removal_scripts import (
    RemovalResult,
    require_image_target,
    require_model_target,
    require_recipe_target,
)
from controller.recipes.render import (
    CACHE_VOLUME,
    prepare_unit_name,
    working_directory_for,
)
from controller.transport.base import CommandResult
from controller.transport.script_output import parse_fields
from controller.transport.ssh import SSHExecutionError


class FakeRecipeNodeOps:
    """Deterministic in-memory prepare simulation for fake mode and tests.

    It tracks the artifacts a prepare leaves on each node, so deletion can be
    exercised. Tests set ``linger``, ``unreachable``, ``refuse_removal`` and the
    ``*_in_use`` sets to simulate node conditions.
    """

    def __init__(self, node_ids: tuple[str, ...] | list[str]) -> None:
        self.node_ids = tuple(node_ids)
        self.home = "/home/spark"
        self.user = "spark"
        self.memory_total_bytes = 128 * 1024**3
        self.polls_per_step = 1
        self.fail_nodes: dict[str, str] = {}
        self.linger = {node_id: "yes" for node_id in self.node_ids}
        self.unreachable: set[str] = set()
        self.refuse_removal: dict[str, str] = {}
        self.files: dict[tuple[str, str], dict[str, bytes]] = {}
        self._runs: dict[tuple[str, str], int] = {}
        self._finished: set[tuple[str, str]] = set()
        self.stopped: list[tuple[str, str]] = []
        self.model_dirs: set[tuple[str, str]] = set()
        self.images: set[tuple[str, str]] = set()
        self.volumes: set[str] = set()
        self.images_in_use: set[tuple[str, str]] = set()
        self.volumes_in_use: set[str] = set()
        self.removals: list[tuple[str, str, str]] = []
        self.builds: list[tuple[str, str, str, str]] = []
        self.copies: list[tuple[str, str, str]] = []

    def _node(self, node_id: str) -> None:
        if node_id not in self.node_ids:
            raise SSHExecutionError(f"unknown configured node: {node_id}")
        if node_id in self.unreachable:
            raise SSHExecutionError(f"node {node_id} is unreachable")

    def remote_home(self, node_id: str) -> str:
        self._node(node_id)
        return self.home

    def check_linger(self, node_id: str) -> LingerStatus:
        self._node(node_id)
        return LingerStatus(self.user, self.linger.get(node_id, ""))

    def install_files(
        self, node_id: str, directory: str, files: Mapping[str, tuple[bytes, int]]
    ) -> CommandResult:
        self._node(node_id)
        require_recipe_directory(directory)
        stored = self.files.setdefault((node_id, directory), {})
        for name, (content, _mode) in files.items():
            stored[name] = content
        return CommandResult(True, f"installed {len(files)} recipe files")

    def start_prepare(
        self, node_id: str, directory: str, prepare_id: str
    ) -> CommandResult:
        self._node(node_id)
        prepare_unit_name(prepare_id)
        if "prepare.sh" not in self.files.get((node_id, directory), {}):
            return CommandResult(
                False, "prepare script missing", "prepare_start_failed"
            )
        self._runs[(node_id, prepare_id)] = 0
        environment = self._prepare_environment(node_id, directory, prepare_id)
        if environment.get("MODEL_ROOT") and environment.get("MODEL_DIR"):
            self.model_dirs.add(
                (node_id, f"{environment['MODEL_ROOT']}/{environment['MODEL_DIR']}")
            )
        if environment.get("VLLM_IMAGE"):
            self.images.add((node_id, environment["VLLM_IMAGE"]))
        self.volumes.add(node_id)
        return CommandResult(True, "prepare unit started")

    def prepare_status(
        self, node_id: str, directory: str, prepare_id: str, model_path: str
    ) -> PrepareStatus:
        if node_id in self.unreachable:
            return PrepareStatus("unknown", message=f"node {node_id} is unreachable")
        self._node(node_id)
        key = (node_id, prepare_id)
        if key not in self._runs:
            return PrepareStatus("absent")
        self._runs[key] += 1
        polls = self._runs[key]
        steps = ("pulling", "downloading", "verifying")
        index = (polls - 1) // self.polls_per_step
        environment = self._prepare_environment(node_id, directory, prepare_id)
        if node_id in self.fail_nodes and index >= 1:
            self._finished.add(key)
            return PrepareStatus(
                "failed", step="downloading", message=self.fail_nodes[node_id]
            )
        if index < len(steps):
            return PrepareStatus(
                "running",
                step=steps[index],
                downloaded_bytes=polls * 1024**3,
            )
        self._finished.add(key)
        image = environment.get("VLLM_IMAGE", "vllm/vllm-openai@sha256:" + "0" * 64)
        manifest = hashlib.sha256(
            f"{environment.get('HF_REPO')}@{environment.get('HF_REVISION')}".encode()
        ).hexdigest()
        facts = {
            "STATE": "succeeded",
            "STEP": "done",
            "HOME_DIR": self.home,
            "MEM_TOTAL": str(self.memory_total_bytes),
            "IMAGE_ID": "sha256:" + hashlib.sha256(image.encode()).hexdigest(),
            "VLLM_VERSION": "0.0.0+fake",
            "MANIFEST_PATH": "model.safetensors.index.json",
            "MANIFEST_SHA256": manifest,
        }
        return PrepareStatus(
            "succeeded", step="done", facts=facts, downloaded_bytes=polls * 1024**3
        )

    def stop_prepare(self, node_id: str, prepare_id: str) -> CommandResult:
        self.stopped.append((node_id, prepare_id))
        self._runs.pop((node_id, prepare_id), None)
        return CommandResult(True, "prepare unit stopped")

    def build_image(
        self,
        node_id: str,
        base_image: str,
        image: str,
        dockerfile: str,
        archive: bytes,
        stop: Callable[[], bool],
    ) -> CommandResult:
        self._node(node_id)
        if not archive:
            return CommandResult(False, "build context missing", "image_build_failed")
        self.builds.append((node_id, base_image, image, dockerfile))
        self.images.add((node_id, image))
        return CommandResult(True, "local image built")

    def image_content(self, node_id: str, image: str) -> str | None:
        self._node(node_id)
        if (node_id, image) not in self.images:
            return None
        return "sha256:" + hashlib.sha256(image.encode()).hexdigest()

    def copy_image(
        self,
        source_node_id: str,
        target_node_id: str,
        image: str,
        stop: Callable[[], bool],
    ) -> CommandResult:
        self._node(source_node_id)
        self._node(target_node_id)
        if (source_node_id, image) not in self.images:
            return CommandResult(False, "no such image", "image_copy_failed")
        self.copies.append((source_node_id, target_node_id, image))
        self.images.add((target_node_id, image))
        return CommandResult(True, "local image copied")

    def remove_recipe_directory(
        self,
        node_id: str,
        home: str,
        profile_id: str,
        *,
        prepare_id: str | None = None,
    ) -> RemovalResult:
        require_recipe_target(home, profile_id)
        if node_id in self.unreachable:
            return RemovalResult("failed", "unreachable")
        directory = working_directory_for(home, profile_id)
        if home != self.home:
            return RemovalResult("refused", "home-mismatch")
        if node_id in self.refuse_removal:
            return RemovalResult("refused", self.refuse_removal[node_id])
        key = (node_id, prepare_id or "")
        if key in self._runs and key not in self._finished:
            return RemovalResult("refused", "prepare-active")
        self.removals.append(("directory", node_id, directory))
        if self.files.pop((node_id, directory), None) is None:
            return RemovalResult("absent")
        return RemovalResult("removed")

    def remove_model_directory(
        self,
        node_id: str,
        model_root: str,
        model_dir: str,
        needed_paths: Iterable[str],
    ) -> RemovalResult:
        require_model_target(model_root, model_dir)
        if node_id in self.unreachable:
            return RemovalResult("failed", "unreachable")
        target = (node_id, f"{model_root}/{model_dir}")
        if target not in self.model_dirs:
            return RemovalResult("absent")
        self.model_dirs.discard(target)
        self.removals.append(("weights", *target))
        return RemovalResult("removed")

    def remove_image(self, node_id: str, image: str) -> RemovalResult:
        require_image_target(image)
        if node_id in self.unreachable:
            return RemovalResult("failed", "unreachable")
        if (node_id, image) in self.images_in_use:
            return RemovalResult("refused", "in-use")
        if (node_id, image) not in self.images:
            return RemovalResult("absent")
        self.images.discard((node_id, image))
        self.removals.append(("image", node_id, image))
        return RemovalResult("removed")

    def remove_cache_volume(self, node_id: str) -> RemovalResult:
        if node_id in self.unreachable:
            return RemovalResult("failed", "unreachable")
        if node_id in self.volumes_in_use:
            return RemovalResult("refused", "in-use")
        if node_id not in self.volumes:
            return RemovalResult("absent")
        self.volumes.discard(node_id)
        self.removals.append(("cache-volume", node_id, CACHE_VOLUME))
        return RemovalResult("removed")

    def _prepare_environment(
        self, node_id: str, directory: str, prepare_id: str
    ) -> dict[str, str]:
        content = self.files.get((node_id, directory), {}).get(
            f"prepare-{prepare_id}.env", b""
        )
        return parse_fields(content.decode("utf-8", "replace"))
