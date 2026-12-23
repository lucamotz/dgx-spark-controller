# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Prepare runs on fake nodes: progress, failure, cancel and restart."""

from __future__ import annotations

import json
import sqlite3
import threading
import unittest
from typing import Any
from unittest.mock import patch

from harness import wait_until
from recipe_fakes import NODES, RecipeServiceTestCase

from controller.operations import OperationAction, OperationState
from controller.recipes.nodeops import PrepareStatus
from controller.recipes.render import template_bytes
from controller.recipes.spec import RecipeDraft
from controller.resources import latest_node_progress
from controller.transport.base import CommandResult

HF_TOKEN = "hf_" + "a" * 24


class RecipePrepareTests(RecipeServiceTestCase):
    def _interrupted_prepare(self) -> tuple[str, str]:
        """Start a slow prepare, then stop the controller while it downloads."""
        first = self._slow_service()
        draft_id, operation_id = self._submit_prepare(first)
        self._wait_for_progress(operation_id)
        first.close(wait=True)
        self.assertEqual(
            OperationState.RUNNING, self.journal.get_operation(operation_id).state
        )
        # Leaving the controller must not stop the download on the nodes.
        self.assertEqual([], self.ops.stopped)
        return operation_id, draft_id

    def test_link_to_prepared_profile(self) -> None:
        draft = self._create()
        self.assertEqual(
            "b968826d9c46dd6066d109eabc6255188de91218", draft["model"]["revision"]
        )
        self.assertEqual(32, draft["model"]["attention_heads"])
        operation = self.service.submit_prepare(
            draft["draft_id"], idempotency_key="prepare-1"
        )
        self.assertEqual(OperationState.SUCCEEDED, self._wait(operation.id))
        prepared = self.service.get_draft(draft["draft_id"])
        self.assertEqual("prepared", prepared["status"])
        self.assertEqual([prepared["profile_id"]], self.generated)
        self.assertEqual([prepared["profile_id"]], prepared["generated_profile_ids"])
        document = json.loads(
            (self.profiles_dir / f"{prepared['profile_id']}.json").read_text()
        )
        self.assertEqual("generated", document["origin"])
        installed = self.ops.files[("spark-b", document["runner"]["working_directory"])]
        self.assertEqual(template_bytes("start.sh"), installed["start.sh"])

    def test_progress_is_journaled_per_node_without_paths(self) -> None:
        _draft_id, operation_id = self._submit_prepare()
        self.assertEqual(OperationState.SUCCEEDED, self._wait(operation_id))
        progress = latest_node_progress(
            self.journal.events(operation_id), ("spark-a", "spark-b")
        )
        self.assertEqual(["spark-a", "spark-b"], list(progress))
        for item in progress.values():
            self.assertEqual("succeeded", item["state"])
            self.assertEqual(16_381_516_776, item["total_bytes"])
            self.assertIsInstance(item["downloaded_bytes"], int)
        self.assertNotIn("/", json.dumps(progress))
        steps = {
            item["step"]
            for event in self.journal.events(operation_id)
            for item in event.details.get("progress_by_node", {}).values()
        }
        self.assertTrue({"pulling", "downloading", "verifying"} <= steps)

    def test_preparing_recipe_exposes_progress_by_node(self) -> None:
        service = self._slow_service()
        draft_id, operation_id = self._submit_prepare(service)
        progress = wait_until(
            self, lambda: service.get_draft(draft_id).get("progress_by_node")
        )
        self.assertEqual({"spark-a", "spark-b"}, set(progress))
        self.assertTrue(service.cancel_operation(operation_id))
        self.assertEqual(OperationState.CANCELLED, self._wait(operation_id))
        self.assertNotIn("progress_by_node", service.get_draft(draft_id))

    def test_failed_node_marks_recipe_failed_and_removes_its_directory(self) -> None:
        self.ops.fail_nodes = {
            "spark-b": "not enough free disk space in the model root"
        }
        draft_id, operation_id = self._submit_prepare()
        self.assertEqual(OperationState.FAILED, self._wait(operation_id))
        self.assertEqual("failed", self.service.get_draft(draft_id)["status"])
        self.assertEqual({"spark-a", "spark-b"}, {node for node, _ in self.ops.stopped})
        self.assertEqual([], self.generated)
        # Exactly this prepare's directory is gone on every node; the partial
        # weights and the pulled image stay so the next prepare resumes.
        self.assertEqual({}, self.ops.files)
        self.assertEqual(
            ["directory", "directory"], [kind for kind, *_ in self.ops.removals]
        )
        self.assertEqual(2, len(self.ops.model_dirs))
        self.assertEqual(2, len(self.ops.images))
        self.assertIn("prepare_directory_removed", self._codes(operation_id))

    def _assert_saved_without_the_token(self, draft_id: str) -> None:
        saved = (self.root / "recipes" / f"{draft_id}.json").read_text()
        self.assertIn("download refused", saved)
        self.assertNotIn(HF_TOKEN, saved)

    def test_a_failure_saves_no_token_in_the_recipe(self) -> None:
        self.ops.fail_nodes = {"spark-b": f"download refused for {HF_TOKEN}"}
        draft_id, operation_id = self._submit_prepare()
        self.assertEqual(OperationState.FAILED, self._wait(operation_id))
        self._assert_saved_without_the_token(draft_id)

    def test_a_failed_reattach_saves_no_token_in_the_recipe(self) -> None:
        operation_id, draft_id = self._interrupted_prepare()
        error = RuntimeError(f"download refused for {HF_TOKEN}")
        with patch.object(self.ops, "remote_home", side_effect=error):
            self._service().recover_interrupted()
            self.assertEqual(OperationState.NEEDS_ATTENTION, self._wait(operation_id))
        self._assert_saved_without_the_token(draft_id)

    def test_a_node_may_miss_five_polls_in_a_row(self) -> None:
        for missed, expected, error_code in (
            (5, OperationState.SUCCEEDED, None),
            (6, OperationState.FAILED, "prepare_unobservable"),
        ):
            with self.subTest(missed=missed):
                answer = self.ops.prepare_status
                silent = [PrepareStatus("unknown")] * missed

                def poll(*args: Any, silent: Any = silent, answer: Any = answer) -> Any:
                    return silent.pop() if silent else answer(*args)

                with patch.object(self.ops, "prepare_status", poll):
                    _draft_id, operation_id = self._submit_prepare(
                        node_ids=["spark-a"], served_alias=f"missed-{missed}"
                    )
                    self.assertEqual(expected, self._wait(operation_id))
                self.assertEqual(error_code, self._error_code(operation_id))

    def test_cancelled_prepare_removes_its_directory_and_keeps_downloads(self) -> None:
        service = self._slow_service()
        draft_id, operation_id = self._submit_prepare(service)
        self._wait_for_progress(operation_id)
        self.assertTrue(service.cancel_operation(operation_id))
        self.assertEqual(OperationState.CANCELLED, self._wait(operation_id))
        self.assertEqual({}, self.ops.files)
        self.assertEqual(2, len(self.ops.model_dirs))
        self.assertEqual("draft", service.get_draft(draft_id)["status"])
        self.assertIn("prepare_directory_removed", self._codes(operation_id))

    def test_cancel_after_every_node_finished_keeps_the_prepared_recipe(self) -> None:
        install = self.ops.install_files

        def cancel_then_install(node_id: str, directory: str, files: Any) -> Any:
            # Only the last step, after the downloads, installs start.sh.
            if "start.sh" in files:
                (operation_id,) = self.service.live_operation_ids()
                self.assertTrue(self.service.cancel_operation(operation_id))
            return install(node_id, directory, files)

        with patch.object(self.ops, "install_files", cancel_then_install):
            _draft_id, profile_id = self._prepared()
        self.assertEqual([profile_id], self.generated)
        self.assertEqual([], self.ops.removals)

    def test_prepared_recipe_succeeds_although_its_end_is_not_saved_at_once(
        self,
    ) -> None:
        finish = self.journal.finish
        failures: list[Exception] = []

        def fail_first(*args: Any, **kwargs: Any) -> Any:
            if failures:
                raise failures.pop()
            return finish(*args, **kwargs)

        for restarted in (False, True):
            with (
                self.subTest(restarted=restarted),
                patch.object(self.journal, "finish", fail_first),
            ):
                self.generated.clear()
                # Two failures leave the end to the next start, which fails once more.
                failures[:] = [sqlite3.OperationalError("disk I/O error")] * (
                    3 if restarted else 1
                )
                draft_id, operation_id = self._submit_prepare()
                wait_until(self, lambda: not self.service.live_operation_ids())
                if restarted:
                    self.service = self._service()
                    self.service.recover_interrupted()
                self.assertEqual(OperationState.SUCCEEDED, self._wait(operation_id))
                wait_until(self, lambda: self.generated)
                draft = self.service.get_draft(draft_id)
                self.assertEqual("prepared", draft["status"])
                self.assertEqual([draft["profile_id"]], self.generated)

    def test_a_failed_prepare_is_cleaned_up_while_the_journal_is_unreadable(
        self,
    ) -> None:
        unreadable = sqlite3.OperationalError("disk I/O error")

        def fail_start(node_id: str, _directory: str, _prepare_id: str) -> Any:
            patcher.start()
            return CommandResult(False, f"{node_id}: no unit", "prepare_start_failed")

        patcher = patch.object(self.journal, "events", side_effect=unreadable)
        with patch.object(self.ops, "start_prepare", fail_start):
            draft_id, _operation_id = self._submit_prepare()
            wait_until(self, lambda: not self.service.live_operation_ids())
        patcher.stop()
        self.assertEqual(["spark-a"], [node_id for node_id, _ in self.ops.stopped])
        self.assertEqual({}, self.ops.files)
        self.assertEqual("failed", self.service.get_draft(draft_id)["status"])

    def test_cleanup_never_removes_a_registered_profile_directory(self) -> None:
        def explode(_profile_id: str) -> None:
            raise RuntimeError("reload failed")

        service = self._service(on_profile_generated=explode)
        draft_id, operation_id = self._submit_prepare(service)
        self.assertEqual(OperationState.SUCCEEDED, self._wait(operation_id))
        profile_id = service.get_draft(draft_id)["profile_id"]
        wait_until(self, lambda: not service.live_operation_ids())
        self.assertIn(("spark-a", self._working_directory(profile_id)), self.ops.files)
        self.assertEqual([], self.ops.removals)
        self.assertEqual(1, self._codes(operation_id).count("prepare_succeeded"))

    def test_prepare_never_reuses_a_registered_profile_id(self) -> None:
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        (self.profiles_dir / "g-qwen3-8b-aaaaaa.json").write_text("{}\n")
        draft_id = self._create()["draft_id"]
        with patch(
            "controller.recipes.prepare.secrets.token_hex",
            side_effect=["aaaaaa0000", "bbbbbb0000"],
        ):
            operation = self.service.submit_prepare(
                draft_id, idempotency_key="prepare-unique"
            )
            self.assertEqual(OperationState.SUCCEEDED, self._wait(operation.id))
        self.assertEqual(
            "g-qwen3-8b-bbbbbb", self.service.get_draft(draft_id)["profile_id"]
        )

    def test_prepare_requires_lingering_before_any_node_change(self) -> None:
        self.ops.linger["spark-b"] = "no"
        draft_id, operation_id = self._submit_prepare()
        self.assertEqual(OperationState.FAILED, self._wait(operation_id))
        record = self.journal.get_operation(operation_id)
        self.assertEqual("linger_required", record.error_code)
        self.assertIn("sudo loginctl enable-linger spark", record.remediation)
        self.assertIn("spark-b", record.remediation)
        self.assertNotIn("spark-a", record.remediation)
        self.assertEqual({}, self.ops.files)
        self.assertEqual([], self.ops.removals)
        self.assertEqual("failed", self.service.get_draft(draft_id)["status"])

    def test_malformed_memory_size_fails_as_an_incomplete_result(self) -> None:
        self.ops.memory_total_bytes = "²"
        _draft_id, operation_id = self._submit_prepare()
        self.assertEqual(OperationState.FAILED, self._wait(operation_id))
        self.assertEqual("prepare_incomplete", self._error_code(operation_id))
        self.assertEqual([], self.generated)

    def test_restart_cancels_a_prepare_left_queued(self) -> None:
        draft = self._create()
        operation, _ = self.journal.create_or_get_operation(
            action=OperationAction.PREPARE,
            idempotency_key="stale-prepare",
            request={"kind": "prepare", "draft_id": draft["draft_id"]},
            node_ids=("spark-a",),
        )
        stored = self.service.store.get(draft["draft_id"])
        self.service.store.save(
            stored.with_status("preparing", last_operation_id=operation.id)
        )
        self.service.recover_interrupted()
        record = self.journal.get_operation(operation.id)
        self.assertEqual(OperationState.CANCELLED, record.state)
        self.assertIn("queued_operation_interrupted", self._codes(operation.id))
        self.assertEqual("draft", self.service.get_draft(draft["draft_id"])["status"])
        self.assertEqual({}, self.ops.files)

    def test_restart_reattaches_to_a_running_prepare(self) -> None:
        operation_id, draft_id = self._interrupted_prepare()
        second = self._service()
        second.recover_interrupted()
        self.assertEqual(OperationState.SUCCEEDED, self._wait(operation_id))
        self.assertIn("prepare_reattached", self._codes(operation_id))
        prepared = second.get_draft(draft_id)
        self.assertEqual("prepared", prepared["status"])
        self.assertEqual([prepared["profile_id"]], self.generated)
        self.assertTrue((self.profiles_dir / f"{prepared['profile_id']}.json").exists())
        self.assertEqual([], self.ops.removals)

    def test_restart_keeps_a_prepare_that_finishes_while_drafts_settle(self) -> None:
        operation_id, draft_id = self._interrupted_prepare()
        second = self._service()
        list_drafts, poll = second.store.list, self.ops.prepare_status
        drafts_read = threading.Event()

        def list_then_finish() -> list[RecipeDraft]:
            # A run that was already resumed ends right after the drafts are read.
            drafts = list_drafts()
            drafts_read.set()
            if second.live_operation_ids():
                self._wait(operation_id)
            return drafts

        def poll_after_the_read(*args: str) -> PrepareStatus:
            drafts_read.wait(timeout=10)
            return poll(*args)

        with (
            patch.object(second.store, "list", list_then_finish),
            patch.object(self.ops, "prepare_status", poll_after_the_read),
        ):
            second.recover_interrupted()
            self.assertEqual(OperationState.SUCCEEDED, self._wait(operation_id))
        prepared = second.get_draft(draft_id)
        self.assertEqual("prepared", prepared["status"])
        self.assertEqual([prepared["profile_id"]], self.generated)

    def test_restart_without_node_state_needs_attention_and_keeps_files(self) -> None:
        operation_id, draft_id = self._interrupted_prepare()
        self.ops.unreachable.add("spark-b")
        second = self._service()
        second.recover_interrupted()
        self.assertEqual(OperationState.NEEDS_ATTENTION, self._wait(operation_id))
        self.assertEqual("prepare_interrupted", self._error_code(operation_id))
        self.assertEqual("failed", second.get_draft(draft_id)["status"])
        self.assertEqual([], self.ops.stopped)
        self.assertEqual([], self.ops.removals)
        self.assertEqual(2, len(self.ops.files))

    def test_restart_after_the_units_vanished_fails_and_cleans_up(self) -> None:
        operation_id, draft_id = self._interrupted_prepare()
        prepare_id = next(
            event.details["prepare_id"]
            for event in self.journal.events(operation_id)
            if event.code == "prepare_started"
        )
        for node_id in NODES:
            self.ops.stop_prepare(node_id, prepare_id)
        self.ops.stopped.clear()
        second = self._service()
        second.recover_interrupted()
        self.assertEqual(OperationState.FAILED, self._wait(operation_id))
        self.assertEqual("prepare_interrupted", self._error_code(operation_id))
        self.assertEqual({}, self.ops.files)
        self.assertEqual("failed", second.get_draft(draft_id)["status"])


if __name__ == "__main__":
    unittest.main()
