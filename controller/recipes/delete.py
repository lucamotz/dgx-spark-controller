# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Journaled recipe deletion: generated profiles, node files and artifacts.

A delete removes every generated profile of a recipe with its recipe directory
on each node, then the directories that earlier unregistered prepares left.
With ``remove_artifacts`` it also removes the weights, the runtime image and
the cache volume that nothing else on a node still needs.

It holds node leases (never the cluster lease) while it removes files a
lifecycle operation could use, and refuses while a deployment of one of the
recipe's profiles is not stopped. Every removal step is idempotent, so a
delete that failed or was interrupted can simply run again.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from controller.domain import ModelProfile, NodeConfig, ProfileOrigin
from controller.operations import (
    LockConflict,
    OperationAction,
    OperationPhase,
    OperationRecord,
    OperationState,
)
from controller.persistence import OperationJournal
from controller.recipes.artifacts import (
    ArtifactReference,
    artifact_candidates,
    artifact_references,
    deployment_reference,
)
from controller.recipes.generated import (
    GeneratedProfile,
    GeneratedProfileStore,
    read_profiles,
)
from controller.recipes.journaling import (
    UnregisteredPrepare,
    finish_cancelled,
    finish_unless_terminal,
    note,
    operation_error,
    prepared_profile_ids,
    unregistered_prepares,
)
from controller.recipes.nodeops import RecipeNodeOps
from controller.recipes.removal_scripts import RemovalResult
from controller.recipes.render import working_directory_for
from controller.recipes.spec import (
    BUSY_STATES,
    DRAFT_STATES,
    RecipeDraft,
    RecipeError,
)
from controller.recipes.store import RecipeStore

LIFECYCLE_ACTIONS = frozenset(
    {OperationAction.LOAD, OperationAction.UNLOAD, OperationAction.RECOVER}
)
DELETE_LEASE_SECONDS = 900.0
_ARTIFACT_LABELS = {
    "weights": "weights",
    "image": "runtime image",
    "cache-volume": "cache volume",
}
_REPAIR = (
    "Repair or remove each file, restore each folder and unload each deployment that "
    "is named here"
)
_ARTIFACT_OUTCOMES = {
    "removed": "removed",
    "absent": "already absent",
    "in-use": "kept: another recipe, profile or deployment on this node uses it",
}


def _short_name(path: Path) -> str:
    """The end of a path, enough to tell the config from the data directory."""
    return str(Path(*path.parts[-4 if path.suffix else -3 :]))


def delete_options(body: Mapping[str, Any]) -> bool:
    """Validate a delete request body and return its ``remove_artifacts`` flag."""
    if not isinstance(body, Mapping) or set(body) - {"remove_artifacts"}:
        raise RecipeError(
            "invalid_request", "Send only the optional 'remove_artifacts' flag."
        )
    value = body.get("remove_artifacts", False)
    if not isinstance(value, bool):
        raise RecipeError("invalid_request", "remove_artifacts must be true or false.")
    return value


@dataclass(frozen=True)
class _DeleteRun:
    """What one delete removes, read once at its start."""

    operation_id: str
    draft: RecipeDraft
    ops: RecipeNodeOps
    nodes: Mapping[str, NodeConfig]
    profiles: Mapping[str, GeneratedProfile]
    leftovers: list[UnregisteredPrepare]

    @property
    def node_ids(self) -> list[str]:
        """Every configured node that may hold files of the recipe."""
        node_ids = set(self.draft.placement.node_ids)
        node_ids.update(*(item.node_ids for item in self.profiles.values()))
        node_ids.update(*(item.node_ids for item in self.leftovers))
        return sorted(node_ids & self.nodes.keys())


@dataclass(frozen=True)
class _PossibleUsers:
    """Everything that may need weights or an image at this moment."""

    profiles: list[ModelProfile]
    drafts: list[RecipeDraft]
    deployments: list[ArtifactReference]
    unreadable: str  # names what may need them too, but cannot be read


@dataclass(frozen=True, kw_only=True)
class DeleteRunner:
    """Runs delete-recipe operations on the recipe worker thread."""

    journal: OperationJournal
    store: RecipeStore
    generated: GeneratedProfileStore
    nodes: Callable[[], Mapping[str, NodeConfig]]
    node_ops: Callable[[], RecipeNodeOps]
    stopping: threading.Event
    profile_dirs: tuple[Path, ...]
    on_profiles_removed: Callable[[list[str]], None]

    def run(self, operation_id: str) -> None:
        """Run a queued delete to a terminal record, unless shutting down."""
        record: OperationRecord | None = None
        leased = False
        try:
            if self.stopping.is_set():
                return
            record, claimed = self.journal.claim_operation(operation_id)
            if not claimed:
                if record.state.terminal:
                    self.settle_draft(record, "Deletion was cancelled.")
                return
            run = self._plan(record)
            self.journal.advance(
                operation_id,
                phase=OperationPhase.DELETING,
                code="delete_started",
                message=(
                    f"Deleting {run.draft.display_name} and {len(run.profiles)} "
                    f"generated profile(s) on {len(run.node_ids)} node(s)."
                ),
                details={"profile_ids": sorted(run.profiles)},
            )
            self._lease_nodes(run)
            leased = True
            # Checked again under the node leases: a lifecycle operation that
            # was queued after the request was accepted cannot slip through.
            self.require_not_in_use(run.draft, run.profiles)
            self.require_own_profiles(run.draft)
            remove_artifacts = record.request.get("remove_artifacts") is True
            if remove_artifacts:
                self.require_readable_files()
            deleted, kept = self._delete_profiles(run)
            kept_directories = self._delete_unregistered_directories(run)
            artifacts: list[dict[str, str]] = []
            if remove_artifacts:
                artifacts = self._delete_artifacts(run, deleted)
            result = {
                "draft_id": run.draft.draft_id,
                "deleted_profiles": deleted,
                "artifacts": artifacts,
            }
            if kept or kept_directories:
                self._finish_incomplete(record, kept, kept_directories, result)
                return
            with contextlib.suppress(RecipeError):
                self.store.delete(run.draft.draft_id)
            self.journal.finish(
                operation_id,
                state=OperationState.SUCCEEDED,
                code="delete_succeeded",
                message=(
                    f"Deleted the recipe and {len(deleted)} generated profile(s)."
                ),
                result=result,
            )
        except Exception as error:
            if not self.stopping.is_set():
                self._fail(operation_id, record, error)
        finally:
            if leased:
                with contextlib.suppress(Exception):
                    self.journal.release_locks(operation_id)

    def _plan(self, record: OperationRecord) -> _DeleteRun:
        draft = self.store.get(str(record.request.get("draft_id", "")))
        ops = self.node_ops()
        nodes = self.nodes()
        # After a failed reload or a shutdown there are no nodes. Both change the
        # node operations, so the same ones mean there was neither in between.
        if self.node_ops() is not ops:
            raise RecipeError(
                "setup_required",
                "The configuration was reloaded while the delete started.",
                "Delete the recipe again.",
            )
        return _DeleteRun(
            operation_id=record.id,
            draft=draft,
            ops=ops,
            nodes=nodes,
            profiles=self.generated.for_draft(draft),
            leftovers=unregistered_prepares(
                self.journal, self.generated, draft.draft_id
            ),
        )

    def _fail(
        self, operation_id: str, record: OperationRecord | None, error: Exception
    ) -> None:
        if record is not None:
            self.settle_draft(record, "Deletion did not finish.")
        failure = operation_error(
            error,
            code="delete_failed",
            message="Recipe deletion failed.",
            remediation="Inspect the operation events, then delete again.",
        )
        finish_unless_terminal(
            self.journal, operation_id, failure, code="delete_failed"
        )

    def cancel_queued(self, operation_id: str) -> bool:
        """Cancel a delete that has not started; False if there is none."""
        record = self.journal.get_operation(operation_id)
        if record is None or record.action is not OperationAction.DELETE_RECIPE:
            return False
        # Claiming is atomic, so the worker can never start a delete that was
        # cancelled here, and a delete the worker already claimed stays running.
        record, claimed = self.journal.claim_operation(operation_id)
        if not claimed:
            return False
        self.settle_draft(record, "Deletion was cancelled.")
        finish_cancelled(
            self.journal,
            operation_id,
            record.request.get("draft_id"),
            code="operation_cancelled",
            message="Deletion cancelled before anything was removed.",
        )
        return True

    def finish_interrupted(self, record: OperationRecord) -> None:
        """End a delete that a controller restart cut off while it ran."""
        self.journal.release_locks(record.id)
        self.settle_draft(record, "Deletion was interrupted by a controller restart.")
        self.journal.finish(
            record.id,
            state=OperationState.NEEDS_ATTENTION,
            code="delete_interrupted",
            message="Deletion was interrupted by a controller restart.",
            error_code="delete_interrupted",
            remediation="Delete the recipe again. Finished steps are skipped.",
        )

    def settle_draft(self, record: OperationRecord, message: str) -> None:
        """Return a draft from ``deleting`` to the state its files now support."""
        draft_id = str(record.request.get("draft_id", ""))
        previous = str(record.request.get("previous_status", "draft"))
        with contextlib.suppress(RecipeError):
            draft = self.store.get(draft_id)
            if draft.status != "deleting" or draft.last_operation_id != record.id:
                return
            remaining = self.generated.for_draft(draft)
            profile_id = draft.profile_id if draft.profile_id in remaining else None
            status = (
                previous
                if previous in DRAFT_STATES and previous not in BUSY_STATES
                else "draft"
            )
            if status == "prepared" and profile_id is None:
                status = "draft"
            self.store.save(
                draft.with_status(status, message=message, profile_id=profile_id)
            )

    def _own_profile_ids(self, draft: RecipeDraft) -> set[str]:
        """The profile ids of ``draft``, also of profiles that cannot be read."""
        profile_ids = prepared_profile_ids(self.journal, draft.draft_id)
        if draft.profile_id:
            profile_ids.add(draft.profile_id)  # in case the journal was deleted
        return profile_ids

    def require_not_in_use(
        self, draft: RecipeDraft, profile_ids: Collection[str]
    ) -> None:
        """Refuse while a deployment or lifecycle operation uses a profile.

        ``profile_ids`` are the registered profiles of ``draft``. One whose file is
        gone may still be loaded, so it counts too.
        """
        reason = self._in_use(self._own_profile_ids(draft).union(profile_ids))
        if reason:
            raise RecipeError(
                "profile_in_use",
                reason,
                "Unload the deployment and let its operations finish, then delete "
                "the recipe.",
            )

    def require_own_profiles(self, draft: RecipeDraft) -> None:
        """Refuse while a profile of ``draft`` cannot be read.

        A delete would not see it, and would leave it and its node files behind.
        """
        _profiles, unreadable = read_profiles(self.generated.directory)
        if not unreadable:
            return
        own = {self.generated.directory}
        own.update(map(self.generated.path, self._own_profile_ids(draft)))
        names = [_short_name(path) for path in unreadable if path in own]
        if names:
            raise RecipeError(
                "invalid_recipe",
                f"{', '.join(names)} cannot be read, so this recipe's profiles are "
                "not known.",
                "Repair or remove each file and restore each folder that is named "
                "here, then delete again.",
            )

    def require_readable_files(self) -> None:
        """Refuse to remove weights that something unreadable may need."""
        unreadable = self._possible_users().unreadable
        if unreadable:
            raise RecipeError(
                "invalid_recipe",
                f"{unreadable} cannot be read and may need the same weights or image.",
                f"{_REPAIR}, or delete this recipe without its weights.",
            )

    def _possible_users(self) -> _PossibleUsers:
        """Read all recipes, profiles and loaded deployments.

        The files come from disk, because the host may not have loaded the latest
        ones. A deployment counts by itself: its profile file may be edited or gone.
        """
        drafts, unreadable = self.store.scan()
        profiles: list[ModelProfile] = []
        for directory in self.profile_dirs:
            found, failed = read_profiles(directory)
            profiles += found.values()
            unreadable += failed
        names = [_short_name(path) for path in unreadable]
        deployments: list[ArtifactReference] = []
        for deployment in self.journal.list_deployments(include_stopped=False):
            reference = deployment_reference(deployment)
            if reference is None:
                names.append(f"the record of deployment {deployment.id}")
            else:
                deployments.append(reference)
        return _PossibleUsers(profiles, drafts, deployments, ", ".join(names))

    def _in_use(self, profile_ids: Collection[str]) -> str | None:
        """Why one of ``profile_ids`` cannot be deleted now, if it cannot."""
        if not profile_ids:
            return None
        for deployment in self.journal.list_deployments(include_stopped=False):
            if deployment.profile_id in profile_ids:
                return (
                    f"Deployment {deployment.id} of profile {deployment.profile_id} "
                    f"is {deployment.observed_state}, not stopped."
                )
        for operation in self.journal.list_operations(
            states=[OperationState.QUEUED, OperationState.RUNNING]
        ):
            if operation.action not in LIFECYCLE_ACTIONS:
                continue
            profile_id = self._lifecycle_profile_id(operation)
            if profile_id in profile_ids:
                return (
                    f"A {operation.action.value} operation for profile {profile_id} "
                    f"is {operation.state.value}."
                )
        return None

    def _lifecycle_profile_id(self, operation: OperationRecord) -> str | None:
        deployment = operation.request.get("deployment")
        if isinstance(deployment, Mapping):
            value = deployment.get("profile_id")
            return value if isinstance(value, str) else None
        deployment_id = operation.request.get("deployment_id")
        if isinstance(deployment_id, str):
            record = self.journal.get_deployment(deployment_id)
            return record.profile_id if record is not None else None
        return None

    def _lease_nodes(self, run: _DeleteRun) -> None:
        """Take or renew this delete's node leases (never the cluster lease)."""
        if not run.node_ids:
            return
        try:
            self.journal.acquire_locks(
                run.operation_id,
                run.node_ids,
                lease_seconds=DELETE_LEASE_SECONDS,
                cluster=False,
            )
        except LockConflict as error:
            raise RecipeError(
                "profile_in_use",
                f"{error.resource} is locked by lifecycle operation "
                f"{error.owner_operation_id}.",
                "Wait for that operation to finish, then delete the recipe again.",
            ) from error

    def _finish_incomplete(
        self,
        record: OperationRecord,
        kept: list[str],
        kept_directories: list[str],
        result: dict[str, Any],
    ) -> None:
        reasons = []
        if kept:
            reasons.append(
                f"Profile(s) {', '.join(kept)} were kept because "
                "their node files could not be removed."
            )
        if kept_directories:
            reasons.append(
                "Recipe directories of an earlier prepare were kept on "
                f"{', '.join(kept_directories)}."
            )
        self.settle_draft(record, "Deletion did not finish.")
        self.journal.finish(
            record.id,
            state=OperationState.FAILED,
            code="delete_failed",
            message=" ".join(reasons),
            result=result,
            error_code="recipe_delete_incomplete",
            remediation=(
                "Fix the reason in the operation events (for example an "
                "unreachable node or a container that still exists), then "
                "delete the recipe again."
            ),
        )

    def _skip_unconfigured(
        self, run: _DeleteRun, node_id: str, profile_id: str
    ) -> bool:
        """Whether ``node_id`` left the configuration; its files stay untouched."""
        if node_id in run.nodes:
            return False
        note(
            self.journal,
            run.operation_id,
            "delete_node_skipped",
            f"{node_id} is no longer configured. Files of {profile_id} "
            "there are left untouched.",
        )
        return True

    def _delete_profiles(self, run: _DeleteRun) -> tuple[list[str], list[str]]:
        """Remove each profile's node directories, then its profile file.

        A profile file is removed only after every configured node's directory
        is gone, so a failed delete leaves a registered profile that can be
        deleted again rather than files nothing points to.

        Returns:
            The deleted and the kept profile ids.

        """
        deleted: list[str] = []
        kept: list[str] = []
        homes: dict[str, str] = {}
        for profile_id, generated in sorted(run.profiles.items()):
            problems = self._remove_profile_directories(run, generated, homes)
            if problems:
                kept.append(profile_id)
                note(
                    self.journal,
                    run.operation_id,
                    "profile_kept",
                    f"Kept {profile_id}: its recipe directory could not be removed "
                    f"on {', '.join(problems)}.",
                )
                continue
            generated.path.unlink(missing_ok=True)
            deleted.append(profile_id)
            note(
                self.journal,
                run.operation_id,
                "profile_deleted",
                f"Deleted generated profile {profile_id} and its recipe directories.",
                {"profile_id": profile_id},
            )
        if deleted:
            # A reload problem is reported by the host; the files are gone.
            with contextlib.suppress(Exception):
                self.on_profiles_removed(deleted)
        return deleted, kept

    def _remove_profile_directories(
        self, run: _DeleteRun, generated: GeneratedProfile, homes: dict[str, str]
    ) -> list[str]:
        """Remove one profile's directory on each node; return what refused.

        ``homes`` caches the home directory per node.
        """
        profile_id = generated.profile_id
        problems: list[str] = []
        for node_id in generated.node_ids:
            if self._skip_unconfigured(run, node_id, profile_id):
                continue
            self._lease_nodes(run)
            if node_id not in homes:
                try:
                    homes[node_id] = run.ops.remote_home(node_id)
                except Exception:
                    problems.append(f"{node_id} (unreachable)")
                    continue
            expected = working_directory_for(homes[node_id], profile_id)
            if generated.profile.runner.working_directory != expected:
                problems.append(f"{node_id} (working-directory-mismatch)")
                continue
            result = run.ops.remove_recipe_directory(
                node_id, homes[node_id], profile_id, prepare_id=generated.prepare_id
            )
            if not result.ok:
                problems.append(f"{node_id} ({result.detail})")
        return problems

    def _delete_unregistered_directories(self, run: _DeleteRun) -> list[str]:
        """Remove directories earlier prepares left; return the nodes that refused."""
        problems: list[str] = []
        homes: dict[str, str] = {}
        for profile_id, prepare_id, node_ids in run.leftovers:
            removed: list[str] = []
            earlier_problems = len(problems)
            for node_id in node_ids:
                if self._skip_unconfigured(run, node_id, profile_id):
                    continue
                self._lease_nodes(run)
                try:
                    if node_id not in homes:
                        homes[node_id] = run.ops.remote_home(node_id)
                    result = run.ops.remove_recipe_directory(
                        node_id, homes[node_id], profile_id, prepare_id=prepare_id
                    )
                except Exception:
                    result = RemovalResult("failed", "unreachable")
                if result.state == "removed":
                    removed.append(node_id)
                elif not result.ok:
                    problems.append(f"{node_id} ({result.detail})")
            if removed:
                note(
                    self.journal,
                    run.operation_id,
                    "prepare_directory_removed",
                    "Removed the recipe directory an earlier prepare left on "
                    f"{', '.join(removed)}.",
                    # Only once no node has it any more.
                    {"profile_id": profile_id}
                    if len(problems) == earlier_problems
                    else None,
                )
        return problems

    def _delete_artifacts(
        self, run: _DeleteRun, deleted: list[str]
    ) -> list[dict[str, str]]:
        """Remove weights, images and the cache volume nothing else needs."""
        ops = run.ops
        deleted_profiles = [run.profiles[profile_id] for profile_id in deleted]
        candidates = artifact_candidates(run.nodes, run.draft, deleted_profiles)
        users = self._possible_users()
        references = users.deployments + artifact_references(
            # Deleting profiles made the host reload; if that failed, it has no nodes.
            self.nodes() or run.nodes,
            users.profiles,
            [item for item in users.drafts if item.draft_id != run.draft.draft_id],
        )
        if users.unreadable:
            note(
                self.journal,
                run.operation_id,
                "artifact_refused",
                "Weights, images and the cache volume are kept, because "
                f"{users.unreadable} cannot be read and may need them. {_REPAIR} "
                "before the next delete.",
            )
        report: list[dict[str, str]] = []

        def remove(
            node_id: str, kind: str, needed: bool, removal: Callable[[], RemovalResult]
        ) -> None:
            if needed:
                result = RemovalResult("in-use")
            elif users.unreadable:
                result = RemovalResult("refused", "usage-unknown")
            else:
                result = removal()
            record(node_id, kind, result)

        def record(node_id: str, kind: str, result: RemovalResult) -> None:
            report.append({"node_id": node_id, "kind": kind, "state": result.state})
            outcome = _ARTIFACT_OUTCOMES.get(result.state, f"kept ({result.detail})")
            note(
                self.journal,
                run.operation_id,
                "artifact_" + result.state.replace("-", "_"),
                f"{node_id}: {_ARTIFACT_LABELS[kind]} {outcome}.",
            )

        for node_id in run.node_ids:
            self._lease_nodes(run)
            if node_id in candidates.outside:
                record(
                    node_id, "weights", RemovalResult("refused", "outside-model-root")
                )
            needed_paths = {
                path
                for reference in references
                if reference.covers(node_id)
                for path in reference.paths
            }
            for model_root, model_dir in sorted(candidates.models.get(node_id, ())):
                model_path = f"{model_root}/{model_dir}"
                remove(
                    node_id,
                    "weights",
                    any(ref.needs_model(node_id, model_path) for ref in references),
                    partial(
                        ops.remove_model_directory,
                        node_id,
                        model_root,
                        model_dir,
                        needed_paths,
                    ),
                )
            for image in sorted(candidates.images.get(node_id, ())):
                remove(
                    node_id,
                    "image",
                    any(ref.needs_image(node_id, image) for ref in references),
                    partial(ops.remove_image, node_id, image),
                )
            # Not only after this run deleted a profile: an earlier one that did not
            # finish may have deleted it.
            still_used = any(
                profile.origin is ProfileOrigin.GENERATED
                and node_id in profile.node_selector.allowed_node_ids
                for profile in users.profiles
            )
            if not still_used:
                remove(
                    node_id,
                    "cache-volume",
                    False,
                    partial(ops.remove_cache_volume, node_id),
                )
        return report
