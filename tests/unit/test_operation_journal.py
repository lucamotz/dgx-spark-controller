# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Unit coverage for the durable journal's safety properties."""

from __future__ import annotations

import sqlite3
import unittest
from dataclasses import replace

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
