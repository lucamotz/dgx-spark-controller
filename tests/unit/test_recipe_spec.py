# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Bounds and cross-checks of recipe drafts and settings."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace

from recipe_fakes import LOCAL_RUNTIME, expert_draft, make_draft, recipe_error

from controller.recipes.spec import (
    SETTING_KEYS,
    RecipeDraft,
    RecipeError,
    RecipePlacement,
    RecipeSettings,
    settings_from_mapping,
)


class RecipeSpecTests(unittest.TestCase):
    def test_settings_reject_unknown_keys_and_out_of_range_values(self) -> None:
        for settings in (
            {"extra_flags": "--evil"},
            {"gpu_memory_utilization": 0.99},
            {"tool_call_parser": "hermes; rm -rf /"},
            {"parallelism": "pipeline"},
        ):
            with self.subTest(settings), self.assertRaises(RecipeError):
                settings_from_mapping(settings)
        accepted = settings_from_mapping({"gpu_memory_utilization": 0.9})
        self.assertEqual(0.9, accepted.gpu_memory_utilization)

    def test_every_setting_rejects_a_value_of_the_wrong_type(self) -> None:
        for name in SETTING_KEYS:
            for value in ([], {}, 10**400):
                with (
                    self.subTest(name, type=type(value).__name__),
                    recipe_error(self, "invalid_setting"),
                ):
                    settings_from_mapping({name: value})

    def test_context_cannot_exceed_model_positions(self) -> None:
        with recipe_error(self, "context_exceeds_model"):
            make_draft(settings=RecipeSettings(max_model_len=65_536))

    def test_remote_code_models_require_explicit_opt_in(self) -> None:
        model = replace(make_draft().model, needs_remote_code=True)
        with recipe_error(self, "remote_code_required"):
            make_draft(model=model)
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
            with self.subTest(case), recipe_error(self, code):
                build()
        self.assertEqual(6, expert_draft(six).node_count)
        self.assertEqual(6, tensor_on_six(96, 3).node_count)

    def test_runtime_and_backend_must_support_the_chosen_settings(self) -> None:
        engram_model = replace(make_draft().model, engram_layers=2)
        offload = RecipeSettings(engram_disk_offload=True)
        for case, code, build in (
            (
                "model without engram_layer_ids",
                "invalid_setting",
                lambda: make_draft(runtime=LOCAL_RUNTIME, settings=offload),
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
            with self.subTest(case), recipe_error(self, code):
                build()
        make_draft(model=engram_model, runtime=LOCAL_RUNTIME, settings=offload)
        make_draft(settings=RecipeSettings(moe_backend="b12x"))

    def test_draft_round_trips_through_json(self) -> None:
        for draft in (expert_draft(), make_draft(runtime=LOCAL_RUNTIME)):
            saved = json.loads(json.dumps(draft.to_dict()))
            self.assertEqual(draft, RecipeDraft.from_dict(saved))
        # A draft saved before parallelism existed loads as tensor-parallel.
        legacy = make_draft().to_dict()
        del legacy["settings"]["parallelism"]
        for key in ("routed_experts", "attention_heads", "kv_heads"):
            del legacy["model"][key]
        self.assertEqual(make_draft(), RecipeDraft.from_dict(legacy))


if __name__ == "__main__":
    unittest.main()
