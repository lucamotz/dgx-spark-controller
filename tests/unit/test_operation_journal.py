# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Unit coverage for the durable journal's safety properties."""

from __future__ import annotations

import sqlite3
import threading
import time
import unittest
from dataclasses import replace
from unittest.mock import patch

from controller.leases import OperationLeases
from controller.operations import (
    DeploymentRecord,
    IllegalTransition,
    LockConflict,
    OperationAction,
    OperationError,
    OperationPhase,
    OperationRecord,
    OperationState,
)
from controller.persistence import OperationJournal


class OperationJournalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.journal = OperationJournal()
        self.addCleanup(self.journal.close)

    def _operation(self, key: str) -> OperationRecord:
        operation, created = self.journal.create_or_get_operation(
            action=OperationAction.LOAD,
            idempotency_key=key,
            request={"token": "must-not-persist"},
            node_ids=["node-a"],
        )
        self.assertTrue(created)
        return operation

    def test_idempotency_returns_one_operation_and_redacts_event_details(self) -> None:
        first = self._operation("same-request")
        second, created = self.journal.create_or_get_operation(
            action=OperationAction.LOAD,
            idempotency_key="same-request",
            request={"different": True},
            node_ids=["node-b"],
        )

        self.assertFalse(created)
        self.assertEqual(first.id, second.id)
        self.assertEqual("[redacted]", first.request["token"])
        self.assertEqual(1, len(self.journal.events(first.id)))
        with self.assertRaises(ValueError):
            self.journal.create_or_get_operation(
                action=OperationAction.UNLOAD,
                idempotency_key="same-request",
                request={},
                node_ids=["node-a"],
            )

    def test_messages_are_stored_without_secrets(self) -> None:
        operation = self._operation("secret-in-message")
        self.journal.claim_operation(operation.id)
        self.journal.advance(
            operation.id,
            code="note",
            message="Pull failed: HF_TOKEN=abc123",
            details={"log_tail": ["pulling", "token: abc123"], "exit_code": 1},
        )
        self.journal.finish(
            operation.id,
            state=OperationState.FAILED,
            code="failed",
            message="Pull failed: Authorization: Bearer abc123",
            error_code="pull_failed",
            remediation="Check password: abc123",
        )

        stored = self.journal.get_operation(operation.id)
        self.assertEqual("Pull failed: Authorization=[redacted]", stored.error_message)
        self.assertEqual("Check password=[redacted]", stored.remediation)
        self.assertEqual(
            [
                "Operation accepted and queued.",
                "Operation worker claimed queued work.",
                "Pull failed: HF_TOKEN=[redacted]",
                "Pull failed: Authorization=[redacted]",
            ],
            [event.message for event in self.journal.events(operation.id)],
        )
        self.assertEqual(
            {"log_tail": ["pulling", "token=[redacted]"], "exit_code": 1},
            self.journal.events(operation.id)[2].details,
        )

    def test_exception_in_event_details_is_stored_without_secrets(self) -> None:
        operation = self._operation("exception-in-details")
        self.journal.advance(
            operation.id,
            code="note",
            message="Pull failed.",
            details={"error": RuntimeError("HF_TOKEN=abc123")},
        )
        self.assertEqual(
            {"error": "HF_TOKEN=[redacted]"},
            self.journal.events(operation.id)[-1].details,
        )

    def test_long_message_does_not_block_the_journal(self) -> None:
        operation = self._operation("long-message")
        started = time.monotonic()
        for word in ("secret", "password", "token", "api_key"):
            self.journal.advance(operation.id, code="note", message=word * 10_000)
            self.assertEqual(
                word * 10_000, self.journal.events(operation.id)[-1].message
            )
        self.assertLess(time.monotonic() - started, 1)

    def test_deployment_spec_is_stored_unchanged(self) -> None:
        # The controller starts, recognizes and stops a deployment by its spec.
        spec = {"profile": {"arguments": ["--api-key=abc123"]}}
        operation, _ = self.journal.create_or_get_operation(
            action=OperationAction.LOAD,
            idempotency_key="spec",
            request={"deployment": spec},
            node_ids=["node-a"],
        )
        self.journal.record_previous_placement(operation.id, {"deployments": [spec]})

        stored = self.journal.get_operation(operation.id)
        self.assertEqual({"deployment": spec}, stored.request)
        self.assertEqual({"deployments": [spec]}, stored.previous_placement)

    def test_events_are_ordered_and_database_append_only(self) -> None:
        operation = self._operation("event-order")
        self.journal.claim_operation(operation.id)
        self.journal.advance(
            operation.id,
            phase=OperationPhase.LOCKING,
            code="locks",
            message="Locks acquired.",
        )

        events = self.journal.events(operation.id)
        self.assertEqual([1, 2, 3], [event.sequence for event in events])
        with self.assertRaises(sqlite3.DatabaseError):
            # The database itself must refuse, not only the journal's methods.
            self.journal._connection.execute(
                "UPDATE operation_events SET message = 'rewritten' "
                "WHERE operation_id = ?",
                (operation.id,),
            )

    def test_illegal_phase_is_rejected_and_claim_is_single_worker(self) -> None:
        operation = self._operation("phase-graph")
        claimed, did_claim = self.journal.claim_operation(operation.id)
        self.assertTrue(did_claim)
        self.assertEqual((claimed, False), self.journal.claim_operation(operation.id))
        with self.assertRaises(IllegalTransition):
            self.journal.advance(
                operation.id,
                phase=OperationPhase.STARTING_HEAD,
                code="skip",
                message="Skipped mandatory phases.",
            )

    def test_cluster_and_node_locks_conflict_then_release(self) -> None:
        first = self._operation("lock-one")
        second = self._operation("lock-two")
        self.journal.acquire_locks(first.id, ["node-a"], lease_seconds=30)
        with self.assertRaises(LockConflict):
            self.journal.acquire_locks(second.id, ["node-a"], lease_seconds=30)
        self.journal.release_locks(first.id)
        self.journal.acquire_locks(second.id, ["node-a"], lease_seconds=30)
        self.assertEqual(second.id, self.journal.active_locks()["node:node-a"])

    def test_late_lease_renewal_cannot_outlast_the_release(self) -> None:
        operation = self._operation("late-renewal")
        self.journal.claim_operation(operation.id)
        leases = OperationLeases(self.journal)
        acquire, release = self.journal.acquire_locks, self.journal.release_locks
        renewing, released = threading.Event(), threading.Event()

        def slow_acquire(*args, **options) -> None:
            renewing.set()
            released.wait(timeout=0.2)
            acquire(*args, **options)

        def signalled_release(operation_id: str) -> None:
            release(operation_id)
            released.set()

        renewal = threading.Thread(target=leases.renew, args=(operation.id,))
        with (
            patch.object(self.journal, "release_locks", signalled_release),
            leases.hold(operation.id, ["node-a"], "Acquiring leases."),
            patch.object(self.journal, "acquire_locks", slow_acquire),
        ):
            renewal.start()
            self.assertTrue(renewing.wait(timeout=5))
        renewal.join(timeout=5)

        self.assertEqual({}, self.journal.active_locks())

    def test_terminal_state_cannot_be_reopened(self) -> None:
        operation = self._operation("terminal")
        self.journal.claim_operation(operation.id)
        final = self.journal.finish(
            operation.id,
            state=OperationState.FAILED,
            code="failed",
            message="Expected failure.",
            error_code="expected",
        )
        self.assertEqual(OperationState.FAILED, final.state)
        with self.assertRaisesRegex(OperationError, "cannot move"):
            self.journal.advance(
                operation.id,
                phase=OperationPhase.LOCKING,
                code="reopen",
                message="Not permitted.",
            )

    def test_finished_operation_refuses_a_second_end_and_later_events(self) -> None:
        operation = self._operation("finished")
        self.journal.claim_operation(operation.id)
        ended = self.journal.finish(
            operation.id,
            state=OperationState.FAILED,
            code="failed",
            message="Expected failure.",
            result={"rollback": "restored"},
            error_code="expected",
        )
        events = self.journal.events(operation.id)

        with self.assertRaisesRegex(OperationError, "cannot move"):
            self.journal.finish(
                operation.id,
                state=OperationState.FAILED,
                code="failed_again",
                message="Another failure.",
            )
        with self.assertRaisesRegex(OperationError, "cannot move"):
            self.journal.advance(operation.id, code="note", message="Too late.")

        self.assertEqual(ended, self.journal.get_operation(operation.id))
        self.assertEqual(events, self.journal.events(operation.id))

    def test_saving_a_deployment_again_keeps_its_first_created_at(self) -> None:
        first = DeploymentRecord(
            id="dep-a",
            profile_id="profile",
            expected_alias="alias",
            node_ids=("node-a",),
            desired_state="ready",
            observed_state="starting",
            spec={},
            endpoint=None,
            owning_operation_id=None,
            created_at="2026-01-01",
            updated_at="2026-01-01",
        )
        self.journal.save_deployment(first)
        again = replace(
            first,
            observed_state="ready",
            created_at="2026-01-02",
            updated_at="2026-01-02",
        )

        saved = self.journal.save_deployment(again)

        self.assertEqual(replace(again, created_at="2026-01-01"), saved)
        self.assertEqual(saved, self.journal.get_deployment("dep-a"))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
