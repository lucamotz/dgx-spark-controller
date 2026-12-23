# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Delete runs on fake nodes: profiles, directories, artifacts and refusals."""

from __future__ import annotations

import unittest
from dataclasses import replace

from harness import wait_until
from recipe_fakes import RecipeServiceTestCase, recipe_error

from controller.operations import (
    DeploymentRecord,
    OperationAction,
    OperationRecord,
    OperationState,
    utc_now,
)


class RecipeDeleteTests(RecipeServiceTestCase):
    def _delete(
        self, draft_id: str, expected: OperationState, **body: bool
    ) -> OperationRecord:
        """Run a journaled delete to its end; return the final record."""
        key = f"delete-{len(self.journal.list_operations())}"
        operation = self.service.submit_delete(draft_id, body, idempotency_key=key)
        self.assertEqual(expected, self._wait(operation.id))
        # The worker releases the node leases after the terminal record.
        wait_until(self, lambda: not self.service.live_operation_ids())
        return self.journal.get_operation(operation.id)

    def test_delete_removes_a_directory_a_cancelled_prepare_left(self) -> None:
        service = self._slow_service()
        self.ops.refuse_removal["spark-b"] = "container-exists"
        draft_id, operation_id = self._submit_prepare(service)
        self._wait_for_progress(operation_id)
        self.assertTrue(service.cancel_operation(operation_id))
        self.assertEqual(OperationState.CANCELLED, self._wait(operation_id))
        self.assertIn("prepare_cleanup_incomplete", self._codes(operation_id))
        self.assertEqual(["spark-b"], [node for node, _ in self.ops.files])
        self.assertTrue(service.get_draft(draft_id)["node_files_left"])
        # The local delete would forget the files, so it is refused.
        with recipe_error(self, "recipe_prepared"):
            service.delete_draft(draft_id)

        # While the node still refuses, the delete fails and keeps the draft.
        failed = self._delete(draft_id, OperationState.FAILED)
        self.assertEqual("recipe_delete_incomplete", failed.error_code)
        self.assertEqual("draft", service.get_draft(draft_id)["status"])

        del self.ops.refuse_removal["spark-b"]
        deleted = self._delete(draft_id, OperationState.SUCCEEDED)
        self.assertEqual({}, self.ops.files)
        self.assertIn("prepare_directory_removed", self._codes(deleted.id))

    def test_delete_removes_profiles_and_directories_but_keeps_downloads(
        self,
    ) -> None:
        draft_id, profile_id = self._prepared()
        working = self._working_directory(profile_id)
        deleted = self._delete(draft_id, OperationState.SUCCEEDED)
        self.assertFalse((self.profiles_dir / f"{profile_id}.json").exists())
        with recipe_error(self, "recipe_not_found"):
            self.service.get_draft(draft_id)
        self.assertNotIn(("spark-a", working), self.ops.files)
        self.assertNotIn(("spark-b", working), self.ops.files)
        self.assertEqual(2, len(self.ops.model_dirs))
        self.assertEqual(2, len(self.ops.images))
        self.assertEqual({"spark-a", "spark-b"}, self.ops.volumes)
        self.assertEqual([profile_id], self.removed)
        self.assertEqual([profile_id], deleted.result["deleted_profiles"])
        self.assertEqual([], deleted.result["artifacts"])
        self.assertEqual({}, self.journal.active_locks())

    def test_delete_with_artifacts_removes_what_nothing_else_uses(self) -> None:
        draft_id, _profile_id = self._prepared()
        deleted = self._delete(
            draft_id, OperationState.SUCCEEDED, remove_artifacts=True
        )
        self.assertEqual(set(), self.ops.model_dirs)
        self.assertEqual(set(), self.ops.images)
        self.assertEqual(set(), self.ops.volumes)
        self.assertEqual(
            {
                (node, kind): "removed"
                for node in ("spark-a", "spark-b")
                for kind in ("weights", "image", "cache-volume")
            },
            {
                (item["node_id"], item["kind"]): item["state"]
                for item in deleted.result["artifacts"]
            },
        )

    def test_delete_keeps_artifacts_another_recipe_uses(self) -> None:
        first_id, _first_profile = self._prepared(served_alias="qwen-a")
        _second_id, second_profile = self._prepared(served_alias="qwen-b")
        deleted = self._delete(
            first_id, OperationState.SUCCEEDED, remove_artifacts=True
        )
        self.assertEqual(2, len(self.ops.model_dirs))
        self.assertEqual(2, len(self.ops.images))
        self.assertEqual({"spark-a", "spark-b"}, self.ops.volumes)
        report = deleted.result["artifacts"]
        self.assertEqual({"in-use"}, {item["state"] for item in report})
        self.assertNotIn("cache-volume", {item["kind"] for item in report})
        self.assertIn(
            ("spark-a", self._working_directory(second_profile)), self.ops.files
        )

    def test_delete_is_refused_while_a_profile_is_in_use(self) -> None:
        draft_id, profile_id = self._prepared()
        deployment = DeploymentRecord(
            id=f"dep-{profile_id}",
            profile_id=profile_id,
            expected_alias="qwen3-8b",
            node_ids=("spark-a", "spark-b"),
            desired_state="ready",
            observed_state="ready",
            spec={},
            endpoint=None,
            owning_operation_id=None,
            created_at=utc_now(),
            updated_at=utc_now(),
        )
        self.journal.save_deployment(deployment)
        with recipe_error(self, "profile_in_use"):
            self.service.submit_delete(draft_id, {}, idempotency_key="delete-4")
        self.journal.save_deployment(replace(deployment, observed_state="stopped"))
        self.journal.create_or_get_operation(
            action=OperationAction.LOAD,
            idempotency_key="queued-load",
            request={
                "kind": "load",
                "deployment": {
                    "deployment_id": f"dep-{profile_id}",
                    "profile_id": profile_id,
                },
            },
            node_ids=("spark-a",),
        )
        with recipe_error(self, "profile_in_use"):
            self.service.submit_delete(draft_id, {}, idempotency_key="delete-5")
        self.assertEqual("prepared", self.service.get_draft(draft_id)["status"])
        self.assertTrue((self.profiles_dir / f"{profile_id}.json").exists())

    def test_delete_fails_cleanly_while_a_lifecycle_lease_is_held(self) -> None:
        draft_id, profile_id = self._prepared()
        other, _ = self.journal.create_or_get_operation(
            action=OperationAction.LOAD,
            idempotency_key="other-load",
            request={"kind": "load", "deployment": {"profile_id": "reviewed"}},
            node_ids=("spark-a",),
        )
        self.journal.claim_operation(other.id)
        self.journal.acquire_locks(other.id, ["spark-a"])
        failed = self._delete(draft_id, OperationState.FAILED)
        self.assertEqual("profile_in_use", failed.error_code)
        self.assertTrue((self.profiles_dir / f"{profile_id}.json").exists())
        self.assertIn(("spark-a", self._working_directory(profile_id)), self.ops.files)
        self.assertEqual("prepared", self.service.get_draft(draft_id)["status"])

    def test_refused_node_removal_keeps_the_profile_for_a_retry(self) -> None:
        draft_id, profile_id = self._prepared()
        self.ops.refuse_removal["spark-b"] = "container-exists"
        failed = self._delete(draft_id, OperationState.FAILED)
        self.assertEqual("recipe_delete_incomplete", failed.error_code)
        self.assertIn("profile_kept", self._codes(failed.id))
        self.assertTrue((self.profiles_dir / f"{profile_id}.json").exists())
        draft = self.service.get_draft(draft_id)
        self.assertEqual(
            ("prepared", profile_id), (draft["status"], draft["profile_id"])
        )
        del self.ops.refuse_removal["spark-b"]
        self._delete(draft_id, OperationState.SUCCEEDED)
        self.assertFalse((self.profiles_dir / f"{profile_id}.json").exists())

    def test_queued_delete_can_be_cancelled_behind_a_prepare(self) -> None:
        draft_id, profile_id = self._prepared()
        service = self._slow_service()
        _other_id, prepare_id = self._submit_prepare(service, served_alias="qwen-other")
        delete = service.submit_delete(draft_id, {}, idempotency_key="delete-9")
        self.assertEqual("deleting", service.get_draft(draft_id)["status"])
        with recipe_error(self, "recipe_busy"):
            service.submit_prepare(draft_id, idempotency_key="prepare-while-deleting")
        self.assertTrue(service.cancel_operation(delete.id))
        self.assertEqual(OperationState.CANCELLED, self._wait(delete.id))
        self.assertEqual("prepared", service.get_draft(draft_id)["status"])
        self.assertTrue(service.cancel_operation(prepare_id))
        self.assertEqual(OperationState.CANCELLED, self._wait(prepare_id))
        self.assertTrue((self.profiles_dir / f"{profile_id}.json").exists())

    def test_delete_options_are_validated(self) -> None:
        draft_id, _profile_id = self._prepared()
        for body in ({"remove_artifacts": "yes"}, {"path": "/"}):
            with recipe_error(self, "invalid_request"):
                self.service.submit_delete(draft_id, body, idempotency_key="delete-x")

    def test_restart_settles_interrupted_deletes(self) -> None:
        draft_id, _profile_id = self._prepared()
        operation, _ = self.journal.create_or_get_operation(
            action=OperationAction.DELETE_RECIPE,
            idempotency_key="stale-delete",
            request={
                "kind": "delete-recipe",
                "draft_id": draft_id,
                "previous_status": "prepared",
            },
            node_ids=("spark-a",),
        )
        self.journal.claim_operation(operation.id)
        self.journal.acquire_locks(operation.id, ["spark-a"], cluster=False)
        stored = self.service.store.get(draft_id)
        self.service.store.save(
            stored.with_status("deleting", last_operation_id=operation.id)
        )
        self.service.recover_interrupted()
        record = self.journal.get_operation(operation.id)
        self.assertEqual(OperationState.NEEDS_ATTENTION, record.state)
        self.assertEqual("delete_interrupted", record.error_code)
        self.assertEqual({}, self.journal.active_locks())
        self.assertEqual("prepared", self.service.get_draft(draft_id)["status"])


if __name__ == "__main__":
    unittest.main()
