# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Drafts, inspection and request checks of the recipe service."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from catalog_fakes import QWEN_LINK
from recipe_fakes import RecipeServiceTestCase, recipe_error

from controller.operations import RECIPE_ACTIONS, OperationAction, OperationState
from controller.recipes.spec import RecipeError
from controller.reconcile import Reconciler
from controller.transport.fake import FakeNodeTransport


class RecipeServiceTests(RecipeServiceTestCase):
    def test_the_list_reads_only_recipe_operations_from_the_journal(self) -> None:
        # The page polls the list, and the journal keeps every operation.
        for action in OperationAction:
            self.journal.create_or_get_operation(
                action=action,
                idempotency_key=action.value,
                request={},
                node_ids=("spark-a",),
            )
        self._create()
        read = []
        list_operations = self.journal.list_operations

        def record(*args, **kwargs):
            operations = list_operations(*args, **kwargs)
            read.extend(operation.action for operation in operations)
            return operations

        with patch.object(self.journal, "list_operations", record):
            self.assertEqual(1, len(self.service.list_drafts()))
        self.assertCountEqual(RECIPE_ACTIONS, read)

    def test_inspect_estimates_only_tensor_parallelism_for_a_dense_model(
        self,
    ) -> None:
        fit = self.service.inspect_model(QWEN_LINK)["fit"]
        self.assertEqual(
            [("tensor", False, 1), ("tensor", False, 2)],
            [
                (row["placement"], row["engram_on_disk"], row["node_count"])
                for row in fit
            ],
        )

    def test_inspect_suggests_the_settings_a_draft_is_created_with(self) -> None:
        # The recipe form starts from these and sends them back unchanged.
        suggested = self.service.inspect_model(QWEN_LINK)["suggested"]["settings"]
        self.assertEqual(self._create()["settings"], suggested)

    @unittest.skipIf(os.geteuid() == 0, "root can read every folder")
    def test_a_folder_that_cannot_be_listed_is_not_an_empty_list(self) -> None:
        folder = self.root / "recipes"
        folder.mkdir(mode=0o300)
        self.addCleanup(folder.chmod, 0o700)

        self.service.recover_interrupted()  # The controller must still start.
        with recipe_error(self, "invalid_recipe") as refused:
            self.service.list_drafts()
        self.assertIn("folder cannot be read", refused.exception.message)

    def test_reused_idempotency_key_is_a_conflict_not_a_crash(self) -> None:
        draft = self._create()
        self.journal.create_or_get_operation(
            action=OperationAction.RECONCILE,
            idempotency_key="shared-key",
            request={"kind": "reconcile"},
            node_ids=("spark-a",),
        )
        with recipe_error(self, "idempotency_conflict"):
            self.service.submit_prepare(draft["draft_id"], idempotency_key="shared-key")

    def test_reconciliation_leaves_recipe_operations_to_the_recipe_service(
        self,
    ) -> None:
        operation, _ = self.journal.create_or_get_operation(
            action=OperationAction.PREPARE,
            idempotency_key="running-prepare",
            request={"kind": "prepare", "draft_id": "r-0123456789ab"},
            node_ids=("spark-a",),
        )
        self.journal.claim_operation(operation.id)
        report = Reconciler(self.journal, FakeNodeTransport(["spark-a"])).reconcile(
            ("spark-a",)
        )
        self.assertEqual((), report.needs_attention_operations)
        self.assertEqual(
            OperationState.RUNNING, self.journal.get_operation(operation.id).state
        )

    def test_local_delete_is_only_for_recipes_without_profiles(self) -> None:
        draft = self._create()
        self.service.delete_draft(draft["draft_id"])
        draft_id, _profile_id = self._prepared()
        with recipe_error(self, "recipe_prepared"):
            self.service.delete_draft(draft_id)
        self.assertEqual([], self.ops.removals)

    def test_unknown_request_fields_and_unconfigured_nodes_are_rejected(self) -> None:
        with self.assertRaises(RecipeError):
            self._create(command="vllm serve x")
        with self.assertRaises(RecipeError):
            self._create(node_ids=["ghost"])


if __name__ == "__main__":
    unittest.main()
