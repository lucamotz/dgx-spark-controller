# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Delete runs on fake nodes: profiles, directories, artifacts and refusals."""

from __future__ import annotations

import json
import os
import unittest
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

from harness import wait_until
from recipe_fakes import BASE_IMAGE, RecipeServiceTestCase, recipe_error

from controller.config import load_profile
from controller.domain import ModelProfile, NodeConfig
from controller.operations import (
    DeploymentRecord,
    OperationAction,
    OperationRecord,
    OperationState,
    utc_now,
)
from controller.persistence import OperationJournal
from controller.projection import project_deployment
from controller.recipes.generated import read_profiles
from controller.recipes.nodeops import FakeRecipeNodeOps

UNREADABLE_FILES = (
    "recipes/r-0123456789ab.json",
    "profiles/g-other-00aa11.json",
    "config/profiles/reviewed.json",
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

    def _assert_artifacts_kept(self, deleted: OperationRecord, state: str) -> None:
        self.assertEqual(
            {("weights", state), ("image", state)},
            {
                (item["kind"], item["state"])
                for item in deleted.result["artifacts"]
                if item["kind"] != "cache-volume"
            },
        )
        self.assertEqual(2, len(self.ops.model_dirs))
        self.assertEqual(2, len(self.ops.images))

    def test_failed_reload_does_not_unprotect_a_preparing_recipe(self) -> None:
        def fail_reload(_profile_ids: list[str]) -> None:
            self.nodes = {}

        draft_id, _profile_id = self._prepared()
        other = self.service.store.get(self._create()["draft_id"])
        self.service.store.save(other.with_status("preparing"))
        self.service = self._service(on_profiles_removed=fail_reload)
        deleted = self._delete(
            draft_id, OperationState.SUCCEEDED, remove_artifacts=True
        )
        self._assert_artifacts_kept(deleted, "in-use")

    def test_removing_weights_is_refused_while_a_file_is_unreadable(self) -> None:
        for name in UNREADABLE_FILES:
            with self.subTest(name):
                draft_id, _profile_id = self._prepared()
                path = self.root / name
                path.write_text("{")
                self.ops.removals.clear()
                with recipe_error(self, "invalid_recipe") as refused:
                    self.service.submit_delete(
                        draft_id, {"remove_artifacts": True}, idempotency_key=name
                    )
                self.assertIn(path.name, refused.exception.message)
                self.assertEqual("prepared", self.service.get_draft(draft_id)["status"])
                self.assertEqual([], self.ops.removals)
                # The recipe alone can still be deleted.
                self._delete(draft_id, OperationState.SUCCEEDED)
                path.unlink()

    def test_the_refusal_names_every_unreadable_file(self) -> None:
        draft_id, _profile_id = self._prepared()
        for name in UNREADABLE_FILES:
            (self.root / name).write_text("{")
        with recipe_error(self, "invalid_recipe") as refused:
            self.service.submit_delete(
                draft_id, {"remove_artifacts": True}, idempotency_key="delete"
            )
        temporary, root = self.root.parts[-2:]
        self.assertEqual(
            f"{temporary}/{root}/recipes/r-0123456789ab.json, "
            f"{temporary}/{root}/profiles/g-other-00aa11.json, "
            f"{root}/config/profiles/reviewed.json "
            "cannot be read and may need the same weights or image.",
            refused.exception.message,
        )

    def _assert_removal_refused(self, draft_id: str, unreadable: str) -> None:
        with recipe_error(self, "invalid_recipe") as refused:
            self.service.submit_delete(
                draft_id, {"remove_artifacts": True}, idempotency_key="delete"
            )
        self.assertIn(unreadable, refused.exception.message)

    def test_removing_weights_is_refused_while_a_folder_is_missing(self) -> None:
        draft_id, _profile_id = self._prepared()
        elsewhere = self.root / "elsewhere"
        for folder in (self.profiles_dir, self.reviewed_dir):
            name = f"{folder.parent.name}/{folder.name}"
            folder.rename(elsewhere)
            with self.subTest(name):
                self._assert_removal_refused(draft_id, name)
            with self.subTest(name, link="to a missing volume"):
                folder.symlink_to(self.root / "volume")
                self._assert_removal_refused(draft_id, name)
                folder.unlink()
            elsewhere.rename(folder)

    def test_a_folder_that_goes_missing_during_a_delete_keeps_every_artifact(
        self,
    ) -> None:
        elsewhere = self.root / "elsewhere"
        for folder in (self.root / "recipes", self.profiles_dir, self.reviewed_dir):
            with self.subTest(folder.relative_to(self.root)):
                draft_id, _profile_id = self._prepared()
                self.service = self._service(
                    on_profiles_removed=lambda _ids, folder=folder: folder.rename(
                        elsewhere
                    )
                )
                deleted = self._delete(
                    draft_id, OperationState.SUCCEEDED, remove_artifacts=True
                )
                elsewhere.rename(folder)
                self._assert_artifacts_kept(deleted, "refused")

    @unittest.skipIf(os.geteuid() == 0, "root can read every folder")
    def test_removing_weights_is_refused_while_a_folder_is_closed(self) -> None:
        draft_id, _profile_id = self._prepared()
        (self.reviewed_dir / "reviewed.json").write_text("{}")
        parent = self.root.name
        for folder, mode, unreadable in (
            (self.root / "recipes", 0o300, f"{parent}/recipes"),
            (self.profiles_dir, 0o300, f"{parent}/profiles"),
            (self.reviewed_dir, 0o300, "config/profiles"),
            (self.reviewed_dir, 0o600, "profiles/reviewed.json"),
        ):
            with self.subTest(unreadable):
                folder.chmod(mode)
                self.addCleanup(folder.chmod, 0o700)
                self._assert_removal_refused(draft_id, unreadable)
                folder.chmod(0o700)

    def test_a_recipe_stays_while_one_of_its_profiles_cannot_be_read(self) -> None:
        def move_folder() -> Callable[[], object]:
            moved = self.profiles_dir.rename(self.root / "elsewhere")
            return lambda: moved.rename(self.profiles_dir)

        def damage_file(profile_id: str) -> Callable[[], object]:
            path = self.profiles_dir / f"{profile_id}.json"
            text = path.read_text()
            path.write_text("{")
            return lambda: path.write_text(text)

        draft_id, first = self._prepared()
        operation = self.service.submit_prepare(draft_id, idempotency_key="again")
        self.assertEqual(OperationState.SUCCEEDED, self._wait(operation.id))
        second = self.service.get_draft(draft_id)["profile_id"]
        for name, damage in (
            ("profiles", move_folder),
            (f"{first}.json", partial(damage_file, first)),
            (f"{second}.json", partial(damage_file, second)),
        ):
            repair = damage()
            with self.subTest(name, request="delete operation"):
                with recipe_error(self, "invalid_recipe") as refused:
                    self.service.submit_delete(draft_id, {}, idempotency_key="delete")
                self.assertIn(f"{name} cannot be read", refused.exception.message)
            with (
                self.subTest(name, request="local delete"),
                recipe_error(self, "invalid_recipe"),
            ):
                self.service.delete_draft(draft_id)
            repair()
        self._delete(draft_id, OperationState.SUCCEEDED)
        self.assertEqual({}, self.ops.files)
        self.assertEqual([], list(self.profiles_dir.iterdir()))

    def test_the_current_profile_is_checked_without_its_prepare_operation(self) -> None:
        draft_id, profile_id = self._prepared()
        (self.profiles_dir / f"{profile_id}.json").write_text("{")
        self.journal = OperationJournal()
        self.addCleanup(self.journal.close)
        self.service = self._service()
        with recipe_error(self, "invalid_recipe"):
            self.service.delete_draft(draft_id)

    def test_a_recipe_whose_profile_file_is_gone_still_has_node_files(self) -> None:
        draft_id, profile_id = self._prepared()
        self._save_deployment(profile_id, "ready")
        (self.profiles_dir / f"{profile_id}.json").unlink()
        self.assertTrue(self.service.get_draft(draft_id)["node_files_left"])
        with recipe_error(self, "recipe_prepared"):
            self.service.delete_draft(draft_id)
        # Another recipe is not affected.
        self.service.delete_draft(self._create()["draft_id"])
        with recipe_error(self, "profile_in_use"):
            self.service.submit_delete(draft_id, {}, idempotency_key="loaded")
        self._save_deployment(profile_id, "stopped")
        self.ops.refuse_removal["spark-b"] = "container-exists"
        self._delete(draft_id, OperationState.FAILED)
        self.assertEqual(["spark-b"], [node_id for node_id, _ in self.ops.files])
        self.assertTrue(self.service.get_draft(draft_id)["node_files_left"])
        self.ops.refuse_removal.clear()
        self._delete(draft_id, OperationState.SUCCEEDED)
        self.assertEqual({}, self.ops.files)

    def test_node_files_that_a_delete_removed_are_not_left(self) -> None:
        for file_is_gone in (False, True):
            with self.subTest(file_is_gone=file_is_gone):
                draft_id, first = self._prepared(node_ids=["spark-a"])
                body = {"node_ids": ["spark-b"], "head_node_id": "spark-b"}
                self.service.update_draft(draft_id, body)
                operation = self.service.submit_prepare(draft_id, idempotency_key=first)
                self.assertEqual(OperationState.SUCCEEDED, self._wait(operation.id))
                if file_is_gone:
                    (self.profiles_dir / f"{first}.json").unlink()
                self.ops.refuse_removal["spark-b"] = "container-exists"
                self._delete(draft_id, OperationState.FAILED)
                draft = self.service.get_draft(draft_id)
                (second,) = draft["generated_profile_ids"]
                self.assertNotEqual(first, second)
                self.assertFalse(draft["node_files_left"])
                (self.profiles_dir / f"{second}.json").unlink()
                self.assertTrue(self.service.get_draft(draft_id)["node_files_left"])
                self.ops.refuse_removal.clear()
                self._delete(draft_id, OperationState.SUCCEEDED)
                self.assertEqual({}, self.ops.files)

    def test_queued_delete_checks_for_its_own_profiles_when_it_starts(self) -> None:
        draft_id, _profile_id = self._prepared()
        service = self._slow_service()
        _other_id, prepare_id = self._submit_prepare(service, served_alias="qwen-other")
        self._wait_for_progress(prepare_id)
        delete = service.submit_delete(draft_id, {}, idempotency_key="queued")
        self.profiles_dir.rename(self.root / "elsewhere")
        self.assertTrue(service.cancel_operation(prepare_id))
        self.assertEqual(OperationState.FAILED, self._wait(delete.id))
        self.assertEqual("invalid_recipe", self._error_code(delete.id))
        self.assertEqual(2, len(self.ops.files))
        self.assertTrue((self.root / "recipes" / f"{draft_id}.json").exists())

    def test_files_that_are_no_recipe_or_profile_do_not_block_a_delete(self) -> None:
        for name in (
            "recipes/r-notes.json",
            "config/profiles/notes.md",
            # A write creates this file and then renames it.
            "profiles/.g-other-00aa11-x1y2.json",
        ):
            with self.subTest(name):
                draft_id, _profile_id = self._prepared()
                (self.root / name).write_text("{")
                self._delete(draft_id, OperationState.SUCCEEDED, remove_artifacts=True)
                self.assertEqual(set(), self.ops.model_dirs)

    def test_a_profile_deleted_before_it_is_read_is_not_unreadable(self) -> None:
        def load_deleted(path: Path) -> ModelProfile:
            path.unlink()
            return load_profile(path)

        self._prepared()
        with patch("controller.recipes.generated.load_profile", load_deleted):
            self.assertEqual(({}, []), read_profiles(self.profiles_dir))

    def test_a_profile_is_unreadable_if_its_folder_goes_away_meanwhile(self) -> None:
        def load_after_unmount(path: Path) -> ModelProfile:
            path.parent.rename(self.root / "elsewhere")
            return load_profile(path)

        _draft_id, profile_id = self._prepared()
        path = self.profiles_dir / f"{profile_id}.json"
        with patch("controller.recipes.generated.load_profile", load_after_unmount):
            self.assertEqual(({}, [path]), read_profiles(self.profiles_dir))

    def test_a_profile_that_links_to_a_missing_file_is_unreadable(self) -> None:
        draft_id, _profile_id = self._prepared()
        link = self.reviewed_dir / "reviewed.json"
        link.symlink_to(self.root / "volume" / "reviewed.json")
        self._assert_removal_refused(draft_id, "config/profiles/reviewed.json")

    def _reviewed(
        self, profile_id: str, model_root: str = "/home/spark/models"
    ) -> ModelProfile:
        """Save a generated profile as a reviewed one in ``reviewed.json``."""
        text = (self.profiles_dir / f"{profile_id}.json").read_text()
        document = json.loads(text.replace("/home/spark/models", model_root))
        document |= {"profile_id": "reviewed", "origin": "reviewed"}
        path = self.reviewed_dir / "reviewed.json"
        path.write_text(json.dumps(document))
        return load_profile(path)

    def _load_reviewed(self, profile_id: str, **changes: Any) -> DeploymentRecord:
        """Record that a reviewed copy of ``profile_id`` is loaded on both nodes."""
        spec = project_deployment(
            self._reviewed(profile_id),
            list(self.nodes.values()),
            deployment_id="dep-reviewed",
        )
        deployment = DeploymentRecord(
            id=spec.deployment_id,
            profile_id=spec.profile_id,
            expected_alias=spec.expected_alias,
            node_ids=spec.node_ids,
            desired_state="ready",
            observed_state="ready",
            spec=spec.to_dict(),
            endpoint=None,
            owning_operation_id=None,
            created_at=utc_now(),
            updated_at=utc_now(),
        )
        return self.journal.save_deployment(replace(deployment, **changes))

    def test_a_loaded_deployment_needs_what_it_was_started_with(self) -> None:
        path = self.reviewed_dir / "reviewed.json"

        def edit() -> None:
            text = path.read_text().replace("Qwen--Qwen3-8B", "Other--Model")
            path.write_text(text.replace(BASE_IMAGE, f"{BASE_IMAGE[:-1]}0"))

        for change_file in (path.unlink, edit):
            for state in ("ready", "unknown"):
                with self.subTest(change_file.__name__, state=state):
                    draft_id, profile_id = self._prepared()
                    self._load_reviewed(profile_id, observed_state=state)
                    change_file()
                    deleted = self._delete(
                        draft_id, OperationState.SUCCEEDED, remove_artifacts=True
                    )
                    self._assert_artifacts_kept(deleted, "in-use")

    def test_a_deployment_keeps_weights_only_on_its_own_nodes(self) -> None:
        draft_id, profile_id = self._prepared()
        self._load_reviewed(profile_id, node_ids=("spark-b",))
        (self.reviewed_dir / "reviewed.json").unlink()
        deleted = self._delete(
            draft_id, OperationState.SUCCEEDED, remove_artifacts=True
        )
        self.assertEqual({"spark-b"}, {node_id for node_id, _ in self.ops.model_dirs})
        self.assertEqual({"spark-b"}, {node_id for node_id, _ in self.ops.images})
        self.assertEqual(
            {("spark-a", "removed"), ("spark-b", "in-use")},
            {
                (item["node_id"], item["state"])
                for item in deleted.result["artifacts"]
                if item["kind"] != "cache-volume"
            },
        )

    def test_a_stopped_deployment_without_its_profile_keeps_nothing(self) -> None:
        draft_id, profile_id = self._prepared()
        self._load_reviewed(profile_id, observed_state="stopped")
        (self.reviewed_dir / "reviewed.json").unlink()
        self._delete(draft_id, OperationState.SUCCEEDED, remove_artifacts=True)
        self.assertEqual(set(), self.ops.model_dirs)

    def test_removing_weights_is_refused_for_a_deployment_without_paths(self) -> None:
        draft_id, profile_id = self._prepared()
        profile = self._load_reviewed(profile_id).spec["profile"]
        for spec in (
            {},
            {"profile": {}},
            {"profile": {**profile, "artifact": {"required_files": []}}},
            {"profile": {**profile, "artifact": {"required_files": "/models/x"}}},
            {"profile": {**profile, "runner": {}}},
        ):
            with self.subTest(spec=str(spec)[:60]):
                self._load_reviewed(profile_id, spec=spec)
                self._assert_removal_refused(draft_id, "deployment dep-reviewed")

    def test_the_cache_volume_goes_with_the_last_generated_profile(self) -> None:
        draft_id, profile_id = self._prepared()
        self._reviewed(profile_id)
        deleted = self._delete(
            draft_id, OperationState.SUCCEEDED, remove_artifacts=True
        )
        self._assert_artifacts_kept(deleted, "in-use")
        self.assertEqual(set(), self.ops.volumes)

    def test_queued_delete_checks_for_unreadable_files_when_it_starts(self) -> None:
        draft_id, profile_id = self._prepared()
        service = self._slow_service()
        _other_id, prepare_id = self._submit_prepare(service, served_alias="qwen-other")
        self._wait_for_progress(prepare_id)
        delete = service.submit_delete(
            draft_id, {"remove_artifacts": True}, idempotency_key="queued"
        )
        (self.root / UNREADABLE_FILES[0]).write_text("{")
        self.assertTrue(service.cancel_operation(prepare_id))
        self.assertEqual(OperationState.FAILED, self._wait(delete.id))
        self.assertEqual("invalid_recipe", self._error_code(delete.id))
        self.assertIn(("spark-a", self._working_directory(profile_id)), self.ops.files)
        self.assertEqual("prepared", service.get_draft(draft_id)["status"])

    def test_a_file_that_breaks_during_a_delete_keeps_every_artifact(self) -> None:
        for name in UNREADABLE_FILES:
            with self.subTest(name):
                draft_id, _profile_id = self._prepared()
                path = self.root / name
                self.service = self._service(
                    on_profiles_removed=lambda _ids, path=path: path.write_text("{")
                )
                deleted = self._delete(
                    draft_id, OperationState.SUCCEEDED, remove_artifacts=True
                )
                path.unlink()
                self._assert_artifacts_kept(deleted, "refused")
                self.assertEqual({"spark-a", "spark-b"}, self.ops.volumes)
                messages = [event.message for event in self.journal.events(deleted.id)]
                self.assertIn(path.name, " ".join(messages))

    def test_weights_stay_for_a_profile_that_spells_their_path_differently(
        self,
    ) -> None:
        for model_root in (
            "/home/spark//models",
            "//home/spark/models",
            "/home/./spark/models",
            "/home/other/../spark/models",
        ):
            with self.subTest(model_root):
                draft_id, profile_id = self._prepared()
                self._reviewed(profile_id, model_root)
                deleted = self._delete(
                    draft_id, OperationState.SUCCEEDED, remove_artifacts=True
                )
                self._assert_artifacts_kept(deleted, "in-use")

    def test_the_node_gets_the_paths_that_other_profiles_need(self) -> None:
        draft_id, profile_id = self._prepared()
        needed_path = self._reviewed(profile_id, "/data/models").artifact.primary_path
        with patch.object(
            self.ops, "remove_model_directory", wraps=self.ops.remove_model_directory
        ) as remove:
            self._delete(draft_id, OperationState.SUCCEEDED, remove_artifacts=True)
        self.assertEqual(2, remove.call_count)
        for call in remove.call_args_list:
            self.assertIn(needed_path, call.args[-1])

    def test_a_node_gets_only_the_paths_that_are_needed_there(self) -> None:
        draft_id, _profile_id = self._prepared()
        other_id, other_profile = self._prepared(
            node_ids=["spark-b"], served_alias="qwen-other"
        )
        needed_path = self._reviewed(
            other_profile, "/data/models"
        ).artifact.primary_path
        self._delete(other_id, OperationState.SUCCEEDED)
        with patch.object(
            self.ops, "remove_model_directory", wraps=self.ops.remove_model_directory
        ) as remove:
            self._delete(draft_id, OperationState.SUCCEEDED, remove_artifacts=True)
        needed = {call.args[0]: call.args[-1] for call in remove.call_args_list}
        self.assertEqual(set(), needed["spark-a"])
        self.assertIn(needed_path, needed["spark-b"])

    def test_delete_during_a_reload_removes_nothing(self) -> None:
        draft_id, profile_id = self._prepared()
        prepared_ops = self.ops

        def reload_now() -> dict[str, NodeConfig]:
            # A reload always brings new node operations with it.
            self.ops = FakeRecipeNodeOps(list(self.nodes))
            return {}

        self.service = self._service(nodes_provider=reload_now)
        failed = self._delete(draft_id, OperationState.FAILED, remove_artifacts=True)
        self.assertEqual("setup_required", failed.error_code)
        self.assertEqual([], prepared_ops.removals)
        self.assertTrue((self.profiles_dir / f"{profile_id}.json").exists())
        self.assertEqual("prepared", self.service.get_draft(draft_id)["status"])

    def _save_deployment(self, profile_id: str, observed_state: str) -> None:
        self.journal.save_deployment(
            DeploymentRecord(
                id=f"dep-{profile_id}",
                profile_id=profile_id,
                expected_alias="qwen3-8b",
                node_ids=("spark-a", "spark-b"),
                desired_state="ready",
                observed_state=observed_state,
                spec={},
                endpoint=None,
                owning_operation_id=None,
                created_at=utc_now(),
                updated_at=utc_now(),
            )
        )

    def test_delete_is_refused_while_a_profile_is_in_use(self) -> None:
        draft_id, profile_id = self._prepared()
        self._save_deployment(profile_id, "ready")
        with recipe_error(self, "profile_in_use"):
            self.service.submit_delete(draft_id, {}, idempotency_key="delete-4")
        self._save_deployment(profile_id, "stopped")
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

    def test_repeating_a_delete_that_lost_its_profile_removes_the_cache(self) -> None:
        draft_id, profile_id = self._prepared()
        with patch.object(
            self.ops, "remove_model_directory", side_effect=OSError("connection lost")
        ):
            self._delete(draft_id, OperationState.FAILED, remove_artifacts=True)
        self.assertFalse((self.profiles_dir / f"{profile_id}.json").exists())
        self.assertEqual({"spark-a", "spark-b"}, self.ops.volumes)

        repeated = self._delete(
            draft_id, OperationState.SUCCEEDED, remove_artifacts=True
        )
        self.assertEqual([], repeated.result["deleted_profiles"])
        self.assertIn(
            {"node_id": "spark-a", "kind": "cache-volume", "state": "removed"},
            repeated.result["artifacts"],
        )
        self.assertEqual(set(), self.ops.volumes)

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
