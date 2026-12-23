# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Bounds and cross-checks of recipe drafts and settings."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace

from recipe_fakes import LOCAL_IMAGE, expert_draft, make_draft

from controller.recipes.spec import (
    RecipeDraft,
    RecipeError,
    RecipePlacement,
    RecipeSettings,
    settings_from_mapping,
)


class RecipeSpecTests(unittest.TestCase):
    def test_settings_reject_unknown_keys_and_out_of_range_values(self) -> None:
        with self.assertRaises(RecipeError):
            settings_from_mapping({"extra_flags": "--evil"})
        with self.assertRaises(RecipeError):
            settings_from_mapping({"gpu_memory_utilization": 0.99})
        with self.assertRaises(RecipeError):
            settings_from_mapping({"tool_call_parser": "hermes; rm -rf /"})
        with self.assertRaises(RecipeError):
            settings_from_mapping({"parallelism": "pipeline"})
        self.assertEqual(
            0.9,
            settings_from_mapping(
                {"gpu_memory_utilization": 0.9}
            ).gpu_memory_utilization,
        )

    def test_context_cannot_exceed_model_positions(self) -> None:
        with self.assertRaises(RecipeError) as raised:
            make_draft(settings=RecipeSettings(max_model_len=65_536))
        self.assertEqual("context_exceeds_model", raised.exception.code)

    def test_remote_code_models_require_explicit_opt_in(self) -> None:
        model = replace(make_draft().model, needs_remote_code=True)
        with self.assertRaises(RecipeError) as raised:
            make_draft(model=model)
        self.assertEqual("remote_code_required", raised.exception.code)
        make_draft(model=model, settings=RecipeSettings(trust_remote_code=True))

    def test_placement_must_split_the_model_evenly(self) -> None:
        six = tuple(f"spark-{index}" for index in range(6))
        tensor = make_draft()

        def tensor_on_six(heads: int, kv_heads: int) -> RecipeDraft:
            model = replace(tensor.model, attention_heads=heads, kv_heads=kv_heads)
            return replace(
                tensor,
                model=model,
                placement=RecipePlacement(node_ids=six, head_node_id=six[0]),
            )

        for case, code, build in (
            ("uneven experts", "invalid_placement", lambda: expert_draft(six[:5])),
            ("one expert rank", "invalid_placement", lambda: expert_draft(six[:1])),
            (
                "dense model",
                "invalid_setting",
                lambda: replace(expert_draft(), model=tensor.model),
            ),
            ("uneven heads", "invalid_placement", lambda: tensor_on_six(64, 64)),
            ("uneven KV heads", "invalid_placement", lambda: tensor_on_six(96, 8)),
        ):
            with self.subTest(case), self.assertRaises(RecipeError) as raised:
                build()
            self.assertEqual(code, raised.exception.code)
        self.assertEqual(6, expert_draft(six).node_count)
        self.assertEqual(6, tensor_on_six(96, 3).node_count)

    def test_runtime_and_backend_must_support_the_chosen_settings(self) -> None:
        engram_model = replace(make_draft().model, engram_layers=2)
        engram_runtime = replace(
            make_draft().runtime,
            local_image=LOCAL_IMAGE,
            build_sha256="d" * 64,
            features=("engram-disk-offload",),
        )
        offload = RecipeSettings(engram_disk_offload=True)
        for case, code, build in (
            (
                "model without engram_layer_ids",
                "invalid_setting",
                lambda: make_draft(runtime=engram_runtime, settings=offload),
            ),
            (
                "release runtime",
                "runtime_feature_missing",
                lambda: make_draft(model=engram_model, settings=offload),
            ),
            *(
                (
                    f"{backend} with expert parallelism",
                    "invalid_setting",
                    lambda backend=backend: replace(
                        expert_draft(),
                        settings=RecipeSettings(
                            parallelism="expert", moe_backend=backend
                        ),
                    ),
                )
                for backend in ("b12x", "flashinfer_b12x")
            ),
        ):
            with self.subTest(case), self.assertRaises(RecipeError) as raised:
                build()
            self.assertEqual(code, raised.exception.code)
        make_draft(model=engram_model, runtime=engram_runtime, settings=offload)
        make_draft(settings=RecipeSettings(moe_backend="b12x"))

    def test_draft_round_trips_through_json(self) -> None:
        draft = expert_draft()
        self.assertEqual(
            draft, RecipeDraft.from_dict(json.loads(json.dumps(draft.to_dict())))
        )
        local = make_draft(
            runtime=replace(
                draft.runtime,
                local_image=LOCAL_IMAGE,
                build_sha256="d" * 64,
                features=("engram-disk-offload",),
            )
        )
        self.assertEqual(
            local, RecipeDraft.from_dict(json.loads(json.dumps(local.to_dict())))
        )
        # A draft saved before parallelism existed loads as tensor-parallel.
        legacy = make_draft().to_dict()
        del legacy["settings"]["parallelism"]
        for key in ("routed_experts", "attention_heads", "kv_heads"):
            del legacy["model"][key]
        self.assertEqual(make_draft(), RecipeDraft.from_dict(legacy))


if __name__ == "__main__":
    unittest.main()
