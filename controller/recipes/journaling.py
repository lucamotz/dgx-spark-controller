# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Journal records of recipe operations: shared outcomes and prepare history.

The history readers find what an earlier prepare may have left on its nodes
from the ``prepare_started`` event, which every prepare journals before its
first node mutation.
"""

from __future__ import annotations

import contextlib
from collections.abc import Collection, Iterable, Mapping
from typing import NamedTuple

from controller.operations import (
    RECIPE_ACTIONS,
    OperationAction,
    OperationError,
    OperationRecord,
    OperationState,
)
from controller.persistence import OperationJournal
from controller.recipes.generated import GeneratedProfileStore
from controller.recipes.render import PREPARE_ID_RE, is_generated_profile_id


class UnregisteredPrepare(NamedTuple):
    """A finished prepare of a draft whose profile was never registered."""

    profile_id: str
    prepare_id: str
    node_ids: tuple[str, ...]


def note(
    journal: OperationJournal,
    operation_id: str,
    code: str,
    message: str,
    details: Mapping[str, str] | None = None,
) -> None:
    """Journal an informational event; a journal failure never stops the run."""
    with contextlib.suppress(Exception):
        journal.advance(operation_id, code=code, message=message, details=details)


def finish_cancelled(
    journal: OperationJournal,
    operation_id: str,
    draft_id: str | None,
    *,
    code: str,
    message: str,
) -> None:
    journal.finish(
        operation_id,
        state=OperationState.CANCELLED,
        code=code,
        message=message,
        result={"cancelled": True, "draft_id": draft_id},
    )


def finish_unless_terminal(
    journal: OperationJournal,
    operation_id: str,
    error: OperationError,
    *,
    code: str,
    state: OperationState = OperationState.FAILED,
) -> None:
    """End an operation that has not ended yet, claiming it first if queued."""
    current = journal.get_operation(operation_id)
    if current is None or current.state.terminal:
        return
    if current.state is OperationState.QUEUED:
        journal.claim_operation(operation_id)
    journal.finish(
        operation_id,
        state=state,
        code=code,
        message=error.message,
        error_code=error.code,
        remediation=error.remediation,
    )


def operation_error(
    error: Exception, *, code: str, message: str, remediation: str
) -> OperationError:
    """What a failure reports: the error's own code and texts, else the given ones."""
    return OperationError(
        str(getattr(error, "code", code)),
        str(getattr(error, "message", None) or message),
        str(getattr(error, "remediation", "") or remediation),
    )


def prepare_started(
    journal: OperationJournal, operation_id: str
) -> tuple[str, str] | None:
    """Profile and prepare ids journaled before the first node mutation."""
    for event in journal.events(operation_id):
        if event.code != "prepare_started":
            continue
        profile_id = event.details.get("profile_id")
        prepare_id = event.details.get("prepare_id")
        if (
            is_generated_profile_id(profile_id)
            and isinstance(prepare_id, str)
            and PREPARE_ID_RE.fullmatch(prepare_id)
        ):
            return str(profile_id), prepare_id
    return None


def prepared_profile_ids(journal: OperationJournal, draft_id: str) -> set[str]:
    """The profile ids of all prepares of a draft, registered or not."""
    return {
        started[0]
        for operation in journal.list_operations()
        if operation.action is OperationAction.PREPARE
        and operation.request.get("draft_id") == draft_id
        and (started := prepare_started(journal, operation.id))
    }


def _unregistered_prepare(
    journal: OperationJournal,
    generated: GeneratedProfileStore,
    operation: OperationRecord,
) -> UnregisteredPrepare | None:
    """The finished prepare ``operation``, if its profile is not registered (any more).

    The profile file of a successful prepare can be removed by hand.
    """
    if operation.action is not OperationAction.PREPARE or not operation.state.terminal:
        return None
    started = prepare_started(journal, operation.id)
    if started is None or generated.exists(started[0]):
        return None
    return UnregisteredPrepare(*started, tuple(operation.node_ids))


def _profiles_removed_from_nodes(
    journal: OperationJournal,
    operations: Iterable[OperationRecord],
    draft_ids: Collection[str],
) -> set[str]:
    """Profile ids whose recipe directories a delete of a draft removed everywhere."""
    return {
        event.details["profile_id"]
        for operation in operations
        if operation.action is OperationAction.DELETE_RECIPE
        and operation.request.get("draft_id") in draft_ids
        for event in journal.events(operation.id)
        if event.code in {"profile_deleted", "prepare_directory_removed"}
        and "profile_id" in event.details
    }


def drafts_with_node_files_left(
    journal: OperationJournal,
    generated: GeneratedProfileStore,
    draft_ids: Collection[str],
) -> set[str]:
    """Those of ``draft_ids`` an earlier prepare may have left a recipe directory for.

    That prepare's own cleanup was incomplete, it ended ``needs-attention`` and
    left node files alone, or it succeeded and its profile file is gone.
    """
    # The Recipes page polls this, and the journal keeps every operation.
    operations = journal.list_operations(actions=RECIPE_ACTIONS)
    removed = _profiles_removed_from_nodes(journal, operations, draft_ids)
    drafts: set[str] = set()
    for operation in operations:
        draft_id = str(operation.request.get("draft_id"))
        if draft_id not in draft_ids or draft_id in drafts:
            continue
        prepare = _unregistered_prepare(journal, generated, operation)
        if prepare is None or prepare.profile_id in removed:
            continue
        cleaned_up = operation.state in {
            OperationState.FAILED,
            OperationState.CANCELLED,
        } and not any(
            event.code == "prepare_cleanup_incomplete"
            for event in journal.events(operation.id)
        )
        if not cleaned_up:
            drafts.add(draft_id)
    return drafts


def unregistered_prepares(
    journal: OperationJournal, generated: GeneratedProfileStore, draft_id: str
) -> list[UnregisteredPrepare]:
    """Finished prepares of a draft whose profile is not registered (any more).

    A node can be unreachable or busy while a failed prepare cleans up, so
    delete retries those directories and leaves nothing behind.
    """
    prepares = (
        _unregistered_prepare(journal, generated, operation)
        for operation in journal.list_operations()
        if operation.request.get("draft_id") == draft_id
    )
    return [prepare for prepare in prepares if prepare is not None]
