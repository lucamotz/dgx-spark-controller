# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""The environment files and the profile rendered from a draft."""

from __future__ import annotations

import unittest
from dataclasses import replace

from recipe_fakes import (
    DIGEST,
    IMAGE_ID,
    LOCAL_IMAGE,
    NODES,
    expert_draft,
    facts,
    make_draft,
)

from controller.recipes.render import (
    environment_text,
    is_generated_profile_id,
    model_dir_for,
    prepare_environment,
    profile_id_for,
    rank_addresses,
    render_recipe,
)
from controller.recipes.spec import RecipeError


class RecipeRenderTests(unittest.TestCase):
    def test_generated_profile_uses_per_node_cluster_contract(self) -> None:
        rendered = render_recipe(
            make_draft(),
            NODES,
            {node: facts(node) for node in NODES},
            prepare_id="00aa11bb22",
        )
        profile = rendered.profile()
        self.assertEqual("generated", profile.origin.value)
        self.assertEqual("per-node", profile.runner.launch_mode.value)
        self.assertEqual("g-qwen3-8b-00aa11", profile.profile_id)
        self.assertEqual(f"vllm/vllm-openai@{DIGEST}", profile.runner.image_digest)
        self.assertEqual(
            {"spark-a": "0", "spark-b": "1"},
            {
                node: overlay["NODE_RANK"]
                for node, overlay in profile.runner.node_environment.items()
            },
        )
        self.assertEqual(
            "198.51.100.1", profile.runner.required_environment["MASTER_ADDR"]
        )
        self.assertLessEqual(len("dep-" + profile.profile_id), 53)
        canary = profile.readiness.completion_canary
        self.assertTrue(canary.enabled)
        self.assertEqual(
            ("Reply with OK.", 16, 120),
            (canary.prompt, canary.max_tokens, canary.timeout_s),
        )

    def test_expert_parallel_runs_one_data_parallel_rank_per_node(self) -> None:
        draft = expert_draft()
        rendered = render_recipe(
            draft, NODES, {node: facts(node) for node in NODES}, prepare_id="00aa11bb22"
        )
        profile = rendered.profile()
        environment = rendered.base_environment
        self.assertEqual(
            ("expert", "1", "2"),
            (
                environment["PARALLELISM"],
                environment["TENSOR_PARALLEL_SIZE"],
                environment["NNODES"],
            ),
        )
        self.assertIn("expert-parallel-2", profile.runtime.required_features)
        fragments = profile.readiness.process.required_command_fragments
        for flag, value in (
            ("--tensor-parallel-size", "1"),
            ("--data-parallel-size", "2"),
            ("--data-parallel-size-local", "1"),
            ("--data-parallel-address", "198.51.100.1"),
            ("--all2all-backend", "allgather_reducescatter"),
        ):
            self.assertEqual(value, fragments[fragments.index(flag) + 1])
        self.assertIn("--enable-expert-parallel", fragments)
        prepare = prepare_environment(
            draft,
            prepare_id="00aa11bb22",
            model_root="/home/spark/models",
            status_file="/tmp/status",
            expected_files="/tmp/expected",
        )
        self.assertEqual(
            ("0", "1"), (prepare["CHECK_MULTINODE"], prepare["CHECK_EXPERT_PARALLEL"])
        )

    def test_every_prepare_registers_a_distinct_profile(self) -> None:
        draft = make_draft()
        self.assertNotEqual(
            profile_id_for(draft, "aaaaaa0000"), profile_id_for(draft, "bbbbbb0000")
        )

    def test_rank_addresses_prefer_a_shared_direct_subnet(self) -> None:
        selected = [NODES["spark-a"], NODES["spark-b"]]
        self.assertEqual(
            {"spark-a": "198.51.100.1", "spark-b": "198.51.100.2"},
            rank_addresses(selected),
        )
        self.assertEqual({"spark-a": "auto"}, rank_addresses(selected[:1]))

    def test_nodes_must_agree_on_runtime_and_weights(self) -> None:
        mismatched = {
            "spark-a": facts("spark-a"),
            "spark-b": replace(facts("spark-b"), manifest_sha256="d" * 64),
        }
        with self.assertRaises(RecipeError) as raised:
            render_recipe(make_draft(), NODES, mismatched, prepare_id="00aa11bb22")
        self.assertEqual("prepare_mismatch", raised.exception.code)

    def test_head_and_worker_image_ids_may_differ_by_image_store(self) -> None:
        # The containerd store reports the manifest digest as the image ID and
        # the classic overlay2 store the config digest, for the same pull.
        worker_id = "sha256:" + "e" * 64
        mixed = {
            "spark-a": facts("spark-a"),
            "spark-b": replace(facts("spark-b"), image_id=worker_id),
        }
        rendered = render_recipe(make_draft(), NODES, mixed, prepare_id="00aa11bb22")
        self.assertEqual(IMAGE_ID, rendered.base_environment["VLLM_HEAD_IMAGE_ID"])
        self.assertEqual(worker_id, rendered.base_environment["WORKER_VLLM_IMAGE_ID"])
        # A copied local image keeps its content but not its ID across stores.
        local = replace(
            make_draft().runtime,
            local_image=LOCAL_IMAGE,
            build_sha256="d" * 64,
        )
        rendered = render_recipe(
            make_draft(runtime=local), NODES, mixed, prepare_id="00aa11bb22"
        )
        self.assertEqual(worker_id, rendered.base_environment["WORKER_VLLM_IMAGE_ID"])

    def test_environment_values_outside_the_allowlist_are_rejected(self) -> None:
        with self.assertRaises(RecipeError):
            environment_text({"MODEL_DIR": "$(touch /tmp/pwned)"})

    def test_generated_profile_ids_have_one_exact_shape(self) -> None:
        self.assertTrue(is_generated_profile_id("g-qwen3-8b-00aa11"))
        for value in ("g-../x-00aa11", "qwen3-8b", "g-qwen3-8b-00aa1", "g--x-00aa11"):
            self.assertFalse(is_generated_profile_id(value), value)

    def test_model_directory_name_matches_the_removal_shape(self) -> None:
        self.assertEqual("Qwen--Qwen3-8B-b968826d", model_dir_for(make_draft()))


if __name__ == "__main__":
    unittest.main()
