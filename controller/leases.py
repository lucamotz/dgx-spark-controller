# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""The cluster and node leases an operation holds while it changes nodes."""

from __future__ import annotations

import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

from controller.operations import OperationPhase
from controller.persistence import OperationJournal

# Four renewals per lease leave room for a late one before a held lease lapses.
_LEASE_SECONDS = 120.0
_LEASE_RENEW_SECONDS = 30.0


class OperationLeases:
    """Acquire, extend and renew the leases of running operations."""

    def __init__(self, journal: OperationJournal) -> None:
        self._journal = journal
        # The node leases each operation holds, beside the cluster lease; the
        # background renewal covers exactly these.
        self._held_node_ids: dict[str, tuple[str, ...]] = {}
        self._mutex = threading.Lock()

    @contextmanager
    def hold(
        self, operation_id: str, node_ids: Iterable[str], message: str
    ) -> Iterator[None]:
        """Hold the cluster lease and the node leases until the body ends.

        Handle failures inside the body: a rollback still needs the leases.
        """
        self._journal.advance(
            operation_id,
            phase=OperationPhase.LOCKING,
            code="acquiring_locks",
            message=message,
        )
        self.extend(operation_id, node_ids)
        try:
            with self._renewed_in_background(operation_id):
                yield
        finally:
            with self._mutex:
                self._held_node_ids.pop(operation_id, None)
            self._journal.release_locks(operation_id)

    def extend(self, operation_id: str, node_ids: Iterable[str]) -> None:
        """Add node leases to those already held, all or nothing.

        A live lease of another operation raises ``LockConflict`` before the
        journal records a new one, so a refused extension changes nothing.
        """
        with self._mutex:
            held = self._held_node_ids.get(operation_id, ())
        extended = tuple(sorted({*held, *node_ids}))
        self._acquire(operation_id, extended)
        with self._mutex:
            self._held_node_ids[operation_id] = extended

    def renew(self, operation_id: str) -> None:
        """Renew every lease the operation holds, if any."""
        # Under the mutex, so that no renewal can outlast the release.
        with self._mutex:
            node_ids = self._held_node_ids.get(operation_id)
            if node_ids is not None:
                self._acquire(operation_id, node_ids)

    def _acquire(self, operation_id: str, node_ids: tuple[str, ...]) -> None:
        self._journal.acquire_locks(
            operation_id, node_ids, lease_seconds=_LEASE_SECONDS
        )

    @contextmanager
    def _renewed_in_background(self, operation_id: str) -> Iterator[None]:
        stop = threading.Event()

        def renew_until_stopped() -> None:
            while not stop.wait(_LEASE_RENEW_SECONDS):
                try:
                    self.renew(operation_id)
                except Exception:
                    # The operation's own thread stays authoritative and meets
                    # the journal error or lock conflict at its next checkpoint.
                    return

        keeper = threading.Thread(
            target=renew_until_stopped, name=f"lease-{operation_id[:8]}", daemon=True
        )
        keeper.start()
        try:
            yield
        finally:
            stop.set()
            keeper.join(timeout=1.0)
