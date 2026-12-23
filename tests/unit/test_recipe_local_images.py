# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Operator-pinned local images, and the DeepSeek Engram recipe that uses one."""

from __future__ import annotations

import io
import json
import shutil
import tarfile
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any

from catalog_fakes import (
    DEEPSEEK_ENGRAM_TABLE_BYTES,
    DEEPSEEK_LINK,
    DEEPSEEK_REVISION,
    DEEPSEEK_ROUTED_EXPERT_BYTES,
    DEEPSEEK_WEIGHT_BYTES,
    deepseek_catalog,
    deepseek_shard_headers,
)
from harness import wait_until
from recipe_fakes import (
    BASE_IMAGE,
    DOCKERFILE,
    LOCAL_IMAGE,
    PATCH,
    SIX_NODES,
    RecipeServiceTestCase,
    recipe_error,
    start_rank,
    write_local_image,
)

from controller.catalog.http import CatalogError
from controller.config import parse_profile_document
from controller.operations import OperationState
from controller.transport.vllm_identity import command_has_exact_tokens


class LocalImageCatalogTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.home = self.directory / "home"
        self.context = self.home / "deploy" / "deepseek-v4.1-flash"

    def test_only_the_pinned_files_are_packed_deterministically(self) -> None:
        catalog = write_local_image(self.home)
        runtime = catalog.runtime(LOCAL_IMAGE)
        self.assertRegex(
            runtime.image,
            r"^dgx-spark-controller/vllm-local:vllm-v0\.35\.0-engram-disk-[0-9a-f]{16}$",
        )
        self.assertEqual(
            (BASE_IMAGE, ("engram-disk-offload",)),
            (runtime.reference, runtime.features),
        )
        build = catalog.build(runtime)
        self.assertEqual(build, catalog.build(runtime))
        with tarfile.open(fileobj=io.BytesIO(build.archive)) as archive:
            self.assertEqual(sorted([DOCKERFILE, PATCH]), archive.getnames())

    def test_entries_that_cannot_be_verified_are_refused(self) -> None:
        outside = self.directory / "outside"

        def move_outside(path: Path) -> None:
            path.rename(outside)
            path.symlink_to(outside)

        for case, code, change, image_id in (
            ("unknown id", "local_image_unknown", lambda: None, "other"),
            (
                "file changed",
                "local_image_changed",
                lambda: (self.context / PATCH).write_bytes(b"edited"),
                LOCAL_IMAGE,
            ),
            (
                "file outside its context",
                "local_image_invalid",
                lambda: move_outside(self.context / PATCH),
                LOCAL_IMAGE,
            ),
            (
                "context outside the home",
                "local_image_invalid",
                lambda: move_outside(self.context),
                LOCAL_IMAGE,
            ),
            (
                "another base image",
                "local_image_invalid",
                lambda: write_local_image(
                    self.home, base_image="vllm/vllm-openai@sha256:" + "e" * 64
                ),
                LOCAL_IMAGE,
            ),
            (
                "another base behind a line continuation",
                "local_image_invalid",
                lambda: write_local_image(
                    self.home,
                    dockerfile=f"FROM {BASE_IMAGE}\nFR\\\nOM ubuntu:24.04\n",
                ),
                LOCAL_IMAGE,
            ),
            (
                "another base after a carriage return",
                "local_image_invalid",
                lambda: write_local_image(
                    self.home,
                    dockerfile=f"FROM {BASE_IMAGE}\nRUN true \\\r#\nFROM ubuntu\n",
                ),
                LOCAL_IMAGE,
            ),
            (
                "malformed file",
                "local_images_invalid",
                lambda: (self.home / "config" / "local-images.json").write_text("{"),
                LOCAL_IMAGE,
            ),
        ):
            with self.subTest(case):
                shutil.rmtree(self.home, ignore_errors=True)
                shutil.rmtree(outside, ignore_errors=True)
                outside.unlink(missing_ok=True)
                catalog = write_local_image(self.home)
                change()
                with recipe_error(self, code):
                    catalog.runtime(image_id)

    def test_a_draft_cannot_build_an_entry_that_changed_after_it_was_saved(
        self,
    ) -> None:
        runtime = write_local_image(self.home).runtime(LOCAL_IMAGE)
        catalog = write_local_image(self.home, features=[])
        with recipe_error(self, "local_image_changed"):
            catalog.build(runtime)


DEEPSEEK_DRAFT = {
    "model_link": DEEPSEEK_LINK,
    "local_image": LOCAL_IMAGE,
    "node_ids": list(SIX_NODES),
    "head_node_id": "spark-1",
    "settings": {
        "parallelism": "expert",
        "tokenizer_mode": "deepseek_v41",
        "tool_call_parser": "deepseek_v41",
        "reasoning_parser": "deepseek_v41",
        "moe_backend": "marlin",
        "engram_disk_offload": True,
        "enable_prefix_caching": True,
    },
}


@unittest.skipUnless(shutil.which("bash"), "bash is required")
class DeepSeekEngramRecipeTests(RecipeServiceTestCase):
    """DeepSeek V4.1 Flash on six Sparks: one expert-parallel rank per node, and
    Engram tables read from each node's NVMe through an operator-pinned image."""

    MODEL_DIR = f"deepseek-ai--DeepSeek-V4.1-Flash-{DEEPSEEK_REVISION[:8]}"
    nodes = SIX_NODES

    def setUp(self) -> None:
        super().setUp()
        self.local_images = write_local_image(self.root / "home")
        self.service = self._service(
            catalog=deepseek_catalog(), local_images=self.local_images
        )

    def _create(self, **changes: Any) -> dict[str, Any]:
        return self.service.create_draft({**DEEPSEEK_DRAFT, **changes})

    def test_six_sparks_serve_one_expert_rank_each_with_engram_on_nvme(self) -> None:
        _draft_id, profile_id = self._prepared()
        path = self.profiles_dir / f"{profile_id}.json"
        profile = parse_profile_document(json.loads(path.read_text()))
        image = profile.runner.image_digest
        self.assertTrue(
            image.startswith(f"dgx-spark-controller/vllm-local:{LOCAL_IMAGE}-")
        )
        # Built once on the head from the pinned files, then copied to each worker.
        self.assertEqual([("spark-1", BASE_IMAGE, image, DOCKERFILE)], self.ops.builds)
        self.assertEqual(
            [("spark-1", f"spark-{index}", image) for index in range(2, 7)],
            self.ops.copies,
        )
        vllm = [
            "/usr/local/bin/vllm", "serve", f"/models/{self.MODEL_DIR}",
            "--served-model-name", "deepseek-v4.1-flash",
            "--host", "0.0.0.0", "--port", "8000",
            "--tensor-parallel-size", "1",
            "--max-model-len", "32768",
            "--max-num-seqs", "8",
            "--max-num-batched-tokens", "16384",
            "--gpu-memory-utilization", "0.85",
            "--kv-cache-dtype", "auto",
            "--enable-prefix-caching",
            "--enable-auto-tool-choice", "--tool-call-parser", "deepseek_v41",
            "--reasoning-parser", "deepseek_v41",
            "--tokenizer-mode", "deepseek_v41",
            "--moe-backend", "marlin",
            "--engram-config.disk_offload", "true",
            "--enable-expert-parallel",
            "--data-parallel-size", "6",
            "--data-parallel-size-local", "1",
            "--data-parallel-address", "198.51.100.1",
            "--data-parallel-rpc-port", "29501",
            "--all2all-backend", "allgather_reducescatter",
        ]  # fmt: skip
        for node_id, expected in (
            ("spark-1", vllm),
            ("spark-4", [*vllm, "--data-parallel-start-rank", "3", "--headless"]),
        ):
            with self.subTest(node_id):
                environment = {
                    **profile.runner.required_environment,
                    **profile.runner.node_environment[node_id],
                }
                result, argv = start_rank(self.root, environment, self.MODEL_DIR)
                self.assertEqual(0, result.returncode, result.stderr)
                command = argv[argv.index(image) + 1 :]
                self.assertEqual(expected, command)
                self.assertTrue(
                    command_has_exact_tokens(
                        json.dumps(command),
                        profile.readiness.process.required_command_fragments,
                    )
                )
                # MOE_BACKEND is an identity variable the container must carry.
                self.assertIn("MOE_BACKEND=marlin", argv)

    def test_inspect_estimates_each_placement_up_to_six_nodes(self) -> None:
        fit = self.service.inspect_model(DEEPSEEK_LINK)["fit"]
        rows = {
            (row["placement"], row["engram_on_disk"], row["node_count"]): row
            for row in fit
        }
        self.assertEqual(len(fit), len(rows))
        self.assertEqual(
            {
                (placement, on_disk, count)
                for placement, fewest in (("tensor", 1), ("expert", 2))
                for on_disk in (False, True)
                for count in range(fewest, 7)
            },
            set(rows),
        )
        # Every rank holds the non-expert weights and a sixth of the experts.
        expert = rows[("expert", True, 6)]
        self.assertEqual(
            DEEPSEEK_WEIGHT_BYTES
            - DEEPSEEK_ENGRAM_TABLE_BYTES
            - DEEPSEEK_ROUTED_EXPERT_BYTES
            + -(-DEEPSEEK_ROUTED_EXPERT_BYTES // 6),
            expert["weights_per_node_bytes"],
        )
        self.assertTrue(expert["fits"])
        # Resident Engram tables are copied to every expert-parallel rank.
        self.assertFalse(rows[("expert", False, 6)]["fits"])
        self.assertFalse(rows[("tensor", False, 4)]["fits"])

    def test_unreadable_headers_degrade_the_inspection_until_a_retry(self) -> None:
        headers = deepseek_shard_headers()
        first = next(iter(headers.files))
        shard = headers.files[first]
        headers.files[first] = CatalogError("upstream_rate_limited", "Slow down.")
        self.service.catalog = deepseek_catalog(headers)

        def expert_row(inspection: dict[str, Any]) -> dict[str, Any]:
            return next(
                row
                for row in inspection["fit"]
                if (row["placement"], row["engram_on_disk"], row["node_count"])
                == ("expert", True, 6)
            )

        degraded = self.service.inspect_model(DEEPSEEK_LINK)
        self.assertIn("Slow down.", " ".join(degraded["model"]["warnings"]))
        self.assertIsNone(expert_row(degraded)["weights_per_node_bytes"])
        self.assertTrue(
            all(
                row["weights_per_node_bytes"]
                for row in degraded["fit"]
                if row["placement"] == "tensor" and not row["engram_on_disk"]
            )
        )
        headers.files[first] = shard
        self.assertTrue(expert_row(self.service.inspect_model(DEEPSEEK_LINK))["fits"])

    def test_the_browser_names_a_local_image_only_by_a_configured_id(self) -> None:
        for change, code in (
            ({"local_image": "../deploy"}, "local_image_unknown"),
            ({"local_image": "missing"}, "local_image_unknown"),
            ({"release_tag": "v0.35.0"}, "invalid_request"),
        ):
            with self.subTest(change=change), recipe_error(self, code):
                self._create(**change)
        # A CUDA build alone must not swap the local image for its release.
        draft_id = self._create()["draft_id"]
        with recipe_error(self, "invalid_request"):
            self.service.update_draft(draft_id, {"cuda_variant": "cu129"})

    def test_every_rank_must_end_up_with_the_heads_image_content(self) -> None:
        image = self.local_images.runtime(LOCAL_IMAGE).image
        self.ops.images.add(("spark-2", image))
        fake_content = self.ops.image_content

        def image_content(node_id: str, image: str) -> str | None:
            # spark-3's copy came out different.
            value = fake_content(node_id, image)
            return "sha256:" + "f" * 64 if value and node_id == "spark-3" else value

        self.ops.image_content = image_content  # type: ignore[method-assign]
        _draft_id, operation_id = self._submit_prepare()
        self.assertEqual(OperationState.FAILED, self._wait(operation_id))
        self.assertEqual("prepare_mismatch", self._error_code(operation_id))
        self.assertEqual([("spark-1", "spark-3", image)], self.ops.copies)

    def test_cancel_stops_the_copy_in_flight_and_copies_no_further(self) -> None:
        fake_copy = self.ops.copy_image

        def copy_until_cancelled(
            source: str, target: str, image: str, stop: Callable[[], bool]
        ) -> Any:
            (operation_id,) = self.service.live_operation_ids()
            self.service.cancel_operation(operation_id)
            wait_until(self, stop, message="the copy was not told to stop")
            return fake_copy(source, target, image, stop)

        self.ops.copy_image = copy_until_cancelled  # type: ignore[method-assign]
        _draft_id, operation_id = self._submit_prepare()
        self.assertEqual(OperationState.CANCELLED, self._wait(operation_id))
        self.assertEqual(1, len(self.ops.copies))

    def test_prepare_refuses_pinned_files_that_changed_since_save(self) -> None:
        draft_id = self._create()["draft_id"]
        context = self.root / "home" / "deploy" / "deepseek-v4.1-flash"
        (context / PATCH).write_bytes(b"edited after review")
        with recipe_error(self, "local_image_changed"):
            self.service.submit_prepare(draft_id, idempotency_key="prepare")
        self.assertEqual([], self.ops.builds)


if __name__ == "__main__":
    unittest.main()
