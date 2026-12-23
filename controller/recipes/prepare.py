# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Journaled prepare runs: install, start, poll, register, and clean up.

A prepare installs ``prepare.sh`` into a new directory on every selected node,
runs it in a ``systemd --user`` unit and polls the status file it writes. Once
every node succeeded, it renders the recipe from the facts they reported,
installs the start and stop scripts and registers the generated profile. A
local image is first built on the head and copied to every worker, so that each
rank runs the same build.

A failed or cancelled prepare stops its units and removes only its own node
directory; weights and images stay for the next prepare. A controller shutdown
leaves the units and the operation running, and :meth:`PrepareRunner.resume`
reattaches to them after the restart.
"""

from __future__ import annotations

import contextlib
import re
import secrets
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from controller.domain import DIGEST_RE, SHA256_RE, NodeConfig
from controller.operations import (
    OperationError,
    OperationPhase,
    OperationState,
)
from controller.persistence import OperationJournal
from controller.recipes.generated import GeneratedProfileStore
from controller.recipes.journaling import (
    finish_cancelled,
    finish_unless_terminal,
    note,
    operation_error,
    prepare_started,
)
from controller.recipes.local_images import LocalBuild
from controller.recipes.nodeops import PrepareStatus, RecipeNodeOps
from controller.recipes.removal_scripts import RemovalResult
from controller.recipes.render import (
    GIB,
    NodeFacts,
    environment_text,
    expected_files_text,
    model_path_for,
    prepare_environment,
    profile_id_for,
    render_recipe,
    resolve_placement,
    single_home,
    template_bytes,
    working_directory_for,
)
from controller.recipes.spec import RecipeDraft, RecipeError, RecipeRuntime
from controller.recipes.store import RecipeStore
from controller.resources import bounded_node_progress
from controller.transport.base import CommandResult

VERSION_RE = re.compile(r"[A-Za-z0-9._+-]{1,64}\Z")
MANIFEST_PATHS = frozenset({"config.json", "model.safetensors.index.json"})
# Consecutive polls without a reported state after which a unit counts as lost.
MAX_MISSING_POLLS = 6


class _Detached(Exception):
    """The controller is shutting down; leave the node-side prepare running."""


@dataclass
class _PrepareRun:
    """One prepare: what it prepares, on which nodes, and how far it got."""

    operation_id: str
    draft: RecipeDraft
    cancel: threading.Event
    ops: RecipeNodeOps
    nodes: Mapping[str, NodeConfig]
    selected: list[NodeConfig]
    model_root: str
    home: str
    prepare_id: str
    touched: list[str] = field(default_factory=list)
    started: list[str] = field(default_factory=list)

    @property
    def node_ids(self) -> list[str]:
        return [node.node_id for node in self.selected]

    @property
    def profile_id(self) -> str:
        return profile_id_for(self.draft, self.prepare_id)

    @property
    def directory(self) -> str:
        return working_directory_for(self.home, self.profile_id)

    def files(self) -> dict[str, tuple[bytes, int]]:
        """``prepare.sh`` plus this run's environment and expected weight files."""
        expected_files = f"expected-files-{self.prepare_id}.txt"
        environment = prepare_environment(
            self.draft,
            prepare_id=self.prepare_id,
            model_root=self.model_root,
            status_file=f"{self.directory}/prepare-{self.prepare_id}.status",
            expected_files=f"{self.directory}/{expected_files}",
        )
        return {
            "prepare.sh": (template_bytes("prepare.sh"), 0o755),
            f"prepare-{self.prepare_id}.env": (
                environment_text(environment).encode(),
                0o600,
            ),
            expected_files: (expected_files_text(self.draft).encode(), 0o600),
        }


@dataclass(frozen=True, kw_only=True)
class PrepareRunner:
    """Runs and reattaches prepare operations on the recipe worker thread."""

    journal: OperationJournal
    store: RecipeStore
    generated: GeneratedProfileStore
    nodes: Callable[[], Mapping[str, NodeConfig]]
    node_ops: Callable[[], RecipeNodeOps]
    stopping: threading.Event
    on_profile_generated: Callable[[str], None]
    local_build: Callable[[RecipeRuntime], LocalBuild]
    poll_interval_seconds: float
    prepare_timeout_seconds: float
    progress_interval_seconds: float

    def run(self, operation_id: str, draft_id: str, cancel: threading.Event) -> None:
        """Run a queued prepare to a terminal record, unless shutting down."""
        run: _PrepareRun | None = None
        try:
            if self.stopping.is_set():
                return
            _record, claimed = self.journal.claim_operation(operation_id)
            if not claimed:
                return
            if cancel.is_set():
                self._finish_cancelled(operation_id, draft_id)
                return
            draft = self.store.get(draft_id)
            run = self._plan(operation_id, draft, cancel)
            self._require_lingering(run)
            files = run.files()
            build = (
                None
                if draft.runtime.local_image is None
                else self.local_build(draft.runtime)
            )
            self.journal.advance(
                operation_id,
                phase=OperationPhase.PREPARING,
                code="prepare_started",
                message=(
                    f"Preparing {draft.model.repo_id}@{draft.model.revision[:8]} "
                    f"with vLLM {draft.runtime.release_tag} "
                    f"on {len(run.selected)} node(s)."
                ),
                details={"profile_id": run.profile_id, "prepare_id": run.prepare_id},
            )
            for node_id in run.node_ids:
                run.touched.append(node_id)
                _require_ok(run.ops.install_files(node_id, run.directory, files))
            if build is not None and not self._build_local_image(run, build):
                self._cancel(run)
                return
            for node_id in run.node_ids:
                run.started.append(node_id)
                _require_ok(
                    run.ops.start_prepare(node_id, run.directory, run.prepare_id)
                )
            self._complete(run)
        except _Detached:
            return
        except Exception as error:  # every failure becomes a durable terminal record
            self._fail(operation_id, draft_id, run, error)

    def resume(self, operation_id: str, draft_id: str, cancel: threading.Event) -> None:
        """Reattach to a prepare that a controller restart interrupted."""
        run: _PrepareRun | None = None
        try:
            if self.stopping.is_set():
                return
            record = self.journal.get_operation(operation_id)
            if record is None or record.state.terminal:
                return
            started = prepare_started(self.journal, operation_id)
            if started is None:
                self._finish_unstarted(operation_id, draft_id)
                return
            profile_id, prepare_id = started
            if self.generated.exists(profile_id):
                # The profile was registered before the restart; only the
                # journal and draft updates are missing.
                self._finish_registered(operation_id, draft_id, profile_id)
                return
            try:
                run = self._plan(
                    operation_id, self.store.get(draft_id), cancel, prepare_id
                )
                if run.profile_id != profile_id:
                    raise RecipeError(
                        "prepare_mismatch", "The recipe changed during the restart."
                    )
                statuses = self._poll(run)
            except Exception as error:
                reason = getattr(error, "message", None) or error
                self._finish_unchecked(
                    operation_id,
                    draft_id,
                    "The prepare units could not be checked after a controller "
                    f"restart: {reason}",
                )
                return
            unknown = [
                node_id
                for node_id, status in statuses.items()
                if status.state not in {"running", "succeeded", "failed", "absent"}
            ]
            if unknown:
                self._finish_unchecked(
                    operation_id,
                    draft_id,
                    "The prepare units could not be checked after a controller "
                    f"restart on {', '.join(unknown)}.",
                )
                return
            self._continue(run, statuses, record.phase)
        except _Detached:
            return
        except Exception as error:
            self._fail(operation_id, draft_id, run, error)

    def _continue(
        self,
        run: _PrepareRun,
        statuses: Mapping[str, PrepareStatus],
        phase: OperationPhase,
    ) -> None:
        """Finish a reattached prepare whose every node reported its state.

        Any failure from here on is a normal one: stop what runs, remove the
        directory, and say why.
        """
        run.touched = run.node_ids
        run.started = run.node_ids
        self.journal.advance(
            run.operation_id,
            code="prepare_reattached",
            message="Reattached to the prepare units after a controller "
            f"restart on {len(run.selected)} node(s).",
        )
        absent = [
            node_id for node_id, status in statuses.items() if status.state == "absent"
        ]
        if absent:
            raise RecipeError(
                "prepare_interrupted",
                f"{absent[0]}: the prepare unit is not running and reported no result.",
                "Prepare again. Complete downloads are reused.",
            )
        if phase is not OperationPhase.COMMITTING:
            self._complete(run)
        elif all(status.state == "succeeded" for status in statuses.values()):
            self._commit(run, statuses)
        else:
            raise RecipeError(
                "prepare_interrupted",
                "Preparation was interrupted while registering the profile.",
                "Prepare again. Complete downloads are reused.",
            )

    def settle_draft(
        self, draft_id: str, operation_id: str, status: str, message: str
    ) -> None:
        """Move a draft out of ``preparing`` if this operation still owns it."""
        with contextlib.suppress(RecipeError):
            draft = self.store.get(draft_id)
            if draft.status == "preparing" and draft.last_operation_id == operation_id:
                self.store.save(draft.with_status(status, message=message))

    def _plan(
        self,
        operation_id: str,
        draft: RecipeDraft,
        cancel: threading.Event,
        prepare_id: str | None = None,
    ) -> _PrepareRun:
        """Read-only planning: placement, home directory and prepare id."""
        ops = self.node_ops()
        nodes = self.nodes()
        selected, model_root = resolve_placement(draft, nodes)
        return _PrepareRun(
            operation_id=operation_id,
            draft=draft,
            cancel=cancel,
            ops=ops,
            nodes=nodes,
            selected=selected,
            model_root=model_root,
            home=single_home([ops.remote_home(node.node_id) for node in selected]),
            prepare_id=prepare_id or self._new_prepare_id(draft),
        )

    def _new_prepare_id(self, draft: RecipeDraft) -> str:
        """A prepare id whose profile id names no existing profile or directory.

        Failure cleanup removes the node directory of its own profile id, so
        that id must never belong to a profile that is already registered.
        """
        taken = self.generated.file_ids()
        taken.update(item.profile_id for item in self.store.list() if item.profile_id)
        for _attempt in range(16):
            prepare_id = secrets.token_hex(5)
            if profile_id_for(draft, prepare_id) not in taken:
                return prepare_id
        raise RecipeError("prepare_failed", "No unused profile id could be chosen.")

    def _require_lingering(self, run: _PrepareRun) -> None:
        """Fail before any node mutation unless every node user lingers.

        Prepare runs for minutes in a ``systemd --user`` unit, which survives
        the controller's SSH session only when lingering is enabled.
        """
        missing: list[tuple[str, str]] = []
        for node in run.selected:
            status = run.ops.check_linger(node.node_id)
            if not status.enabled:
                missing.append((node.node_id, status.user or node.ssh.user))
        if not missing:
            return
        node_names = _join_and([node_id for node_id, _user in missing])
        users = {user for _node_id, user in missing}
        if len(users) == 1:
            commands = f"`sudo loginctl enable-linger {users.pop()}` on {node_names}"
        else:
            commands = _join_and(
                [
                    f"`sudo loginctl enable-linger {user}` on {node_id}"
                    for node_id, user in missing
                ]
            )
        raise RecipeError(
            "linger_required",
            f"Lingering is not enabled for the node user on {node_names}, so the "
            "prepare unit would stop when the controller's SSH session ends.",
            f"Run {commands}, then prepare again.",
        )

    def _build_local_image(self, run: _PrepareRun, build: LocalBuild) -> bool:
        """Build the local image on the head and copy it to every worker.

        A worker that already holds the head's image content keeps it.

        Returns:
            False once the prepare is cancelled.

        """
        ops = run.ops
        runtime = run.draft.runtime
        image = runtime.image
        head, *workers = run.node_ids

        def stop() -> bool:
            return run.cancel.is_set() or self.stopping.is_set()

        self.journal.advance(
            run.operation_id,
            code="local_image_building",
            message=f"Building {image} on {head}.",
        )
        built = ops.build_image(
            head, runtime.reference, image, build.dockerfile, build.archive, stop
        )
        if self._cancel_requested(run):
            return False
        _require_ok(built)
        head_content = ops.image_content(head, image)
        if head_content is None:
            raise RecipeError(
                "image_build_failed", f"{head}: the built local image is missing."
            )
        for worker in workers:
            if self._cancel_requested(run):
                return False
            if ops.image_content(worker, image) == head_content:
                continue
            self.journal.advance(
                run.operation_id,
                code="local_image_copying",
                message=f"Copying {image} from {head} to {worker}.",
            )
            copied = ops.copy_image(head, worker, image, stop)
            if self._cancel_requested(run):
                return False
            _require_ok(copied)
            if ops.image_content(worker, image) != head_content:
                raise RecipeError(
                    "prepare_mismatch",
                    f"{worker}: the copied local image differs from the one on {head}.",
                    "Prepare again.",
                )
        return True

    def _cancel_requested(self, run: _PrepareRun) -> bool:
        """Whether the operator cancelled; a shutdown raises :class:`_Detached`."""
        if self.stopping.is_set():
            raise _Detached
        return run.cancel.is_set()

    def _complete(self, run: _PrepareRun) -> None:
        statuses = self._wait(run)
        if statuses is None:
            self._cancel(run)
        else:
            self._commit(run, statuses)

    def _commit(self, run: _PrepareRun, statuses: Mapping[str, PrepareStatus]) -> None:
        """Install the rendered recipe on every node and register its profile."""
        facts = {
            node_id: _node_facts(node_id, status, run.home)
            for node_id, status in statuses.items()
        }
        rendered = render_recipe(run.draft, run.nodes, facts, prepare_id=run.prepare_id)
        if rendered.working_directory != run.directory:
            raise RecipeError(
                "prepare_mismatch",
                "The prepared recipe directory changed unexpectedly.",
            )
        for node_id in run.node_ids:
            _require_ok(run.ops.install_files(node_id, run.directory, rendered.files()))
        self.journal.advance(
            run.operation_id,
            phase=OperationPhase.COMMITTING,
            code="profile_generated",
            message=f"Registering generated profile {run.profile_id}.",
            details={"profile_id": run.profile_id},
        )
        self.generated.write(run.profile_id, rendered.profile_document)
        self._finish_registered(run.operation_id, run.draft.draft_id, run.profile_id)

    def _finish_registered(
        self, operation_id: str, draft_id: str, profile_id: str
    ) -> None:
        with contextlib.suppress(RecipeError):
            self.store.save(
                self.store.get(draft_id).with_status(
                    "prepared",
                    message=(
                        f"Prepared as profile {profile_id}. "
                        "Load it from Models when ready."
                    ),
                    profile_id=profile_id,
                )
            )
        self.journal.finish(
            operation_id,
            state=OperationState.SUCCEEDED,
            code="prepare_succeeded",
            message=f"Recipe prepared. Profile {profile_id} is ready to load.",
            result={"profile_id": profile_id, "draft_id": draft_id},
        )
        self.on_profile_generated(profile_id)

    def _finish_unstarted(self, operation_id: str, draft_id: str) -> None:
        """End a prepare that a restart cut off before it touched a node."""
        message = (
            "The controller restarted before preparation reached the nodes. "
            "Prepare again."
        )
        self.settle_draft(draft_id, operation_id, "draft", message)
        finish_cancelled(
            self.journal,
            operation_id,
            draft_id,
            code="prepare_interrupted",
            message=message,
        )

    def _finish_cancelled(self, operation_id: str, draft_id: str) -> None:
        self.settle_draft(draft_id, operation_id, "draft", "Preparation was cancelled.")
        finish_cancelled(
            self.journal,
            operation_id,
            draft_id,
            code="prepare_cancelled",
            message=(
                "Preparation was cancelled. Downloaded weights and the runtime "
                "image are kept for a later prepare."
            ),
        )

    def _cancel(self, run: _PrepareRun) -> None:
        """End a prepare that the operator cancelled after it touched a node."""
        self._stop_and_clean_up(run)
        self._finish_cancelled(run.operation_id, run.draft.draft_id)

    def _fail(
        self,
        operation_id: str,
        draft_id: str,
        run: _PrepareRun | None,
        error: Exception,
    ) -> None:
        if self.stopping.is_set():
            # Shutting down: leave nodes and journal alone; the next start
            # reattaches to or settles this operation.
            return
        if run is not None:
            # Not from the journal: the clean-up below must not depend on it.
            profile_id: str | None = run.profile_id
        else:
            started = prepare_started(self.journal, operation_id)
            profile_id = started[0] if started else None
        if profile_id is not None and self.generated.exists(profile_id):
            # The recipe is prepared, so only writing its end or the reload failed.
            record = self.journal.get_operation(operation_id)
            if record is not None and not record.state.terminal:
                self._finish_registered(operation_id, draft_id, profile_id)
            return
        if run is not None:
            self._stop_and_clean_up(run)
        failure = operation_error(
            error,
            code="prepare_failed",
            message="Recipe preparation failed.",
            remediation="Inspect the operation events, fix the cause, and prepare "
            "again.",
        )
        self.settle_draft(draft_id, operation_id, "failed", failure.message)
        finish_unless_terminal(
            self.journal, operation_id, failure, code="prepare_failed"
        )

    def _finish_unchecked(self, operation_id: str, draft_id: str, message: str) -> None:
        """End a prepare whose units may still run but cannot be observed."""
        self.settle_draft(draft_id, operation_id, "failed", message)
        finish_unless_terminal(
            self.journal,
            operation_id,
            OperationError(
                "prepare_interrupted",
                message,
                "Check SSH access to the node, then prepare again. A prepare "
                "unit may still be running there. Downloads resume when you "
                "prepare again.",
            ),
            code="prepare_interrupted",
            state=OperationState.NEEDS_ATTENTION,
        )

    def _stop_and_clean_up(self, run: _PrepareRun) -> None:
        """Stop this prepare's units, then remove its own node directories.

        Weights and the image stay: downloads resume on the next prepare and
        are shared by every recipe of the same model revision and release.
        """
        for node_id in run.started:
            with contextlib.suppress(Exception):
                run.ops.stop_prepare(node_id, run.prepare_id)
        if self.generated.exists(run.profile_id):
            return  # registered: the directory now belongs to a profile
        removed: list[str] = []
        kept: list[str] = []
        for node_id in run.touched:
            try:
                result = run.ops.remove_recipe_directory(
                    node_id, run.home, run.profile_id, prepare_id=run.prepare_id
                )
            except Exception:
                result = RemovalResult("failed", "unreachable")
            if result.ok:
                removed.append(node_id)
            else:
                kept.append(f"{node_id} ({result.detail})")
        if kept:
            note(
                self.journal,
                run.operation_id,
                "prepare_cleanup_incomplete",
                f"This prepare's recipe directory was kept on {', '.join(kept)}. "
                "Deleting the recipe removes it once its prepare unit has stopped.",
            )
        elif removed:
            note(
                self.journal,
                run.operation_id,
                "prepare_directory_removed",
                f"Removed this prepare's recipe directory on {len(removed)} "
                "node(s). Downloaded weights and the runtime image are kept for "
                "the next prepare.",
            )

    def _wait(self, run: _PrepareRun) -> dict[str, PrepareStatus] | None:
        """Poll until every node succeeded; ``None`` once cancelled.

        Raises:
            _Detached: The controller is shutting down.
            RecipeError: A node failed or went silent, or the prepare timed out.

        """
        last_progress_at = time.monotonic()
        deadline = last_progress_at + self.prepare_timeout_seconds
        last_report: dict[str, str] = {}
        missing_polls = dict.fromkeys(run.node_ids, 0)
        while not self._cancel_requested(run):
            statuses = self._poll(run)
            if self.stopping.is_set():
                raise _Detached
            _require_progressing(statuses, missing_polls)
            finished = all(status.state == "succeeded" for status in statuses.values())
            now = time.monotonic()
            report = {
                node_id: f"{status.step}:{status.state}"
                for node_id, status in statuses.items()
            }
            if (
                finished
                or report != last_report
                or now - last_progress_at >= self.progress_interval_seconds
            ):
                self._journal_progress(run, statuses)
                last_report = report
                last_progress_at = now
            if finished:
                return statuses
            if now >= deadline:
                raise RecipeError(
                    "prepare_timeout",
                    "Preparation did not finish in time.",
                    "Prepare again. Completed downloads are reused.",
                )
            self.stopping.wait(self.poll_interval_seconds)
        return None

    @staticmethod
    def _poll(run: _PrepareRun) -> dict[str, PrepareStatus]:
        model_path = model_path_for(run.model_root, run.draft)
        return {
            node_id: run.ops.prepare_status(
                node_id, run.directory, run.prepare_id, model_path
            )
            for node_id in run.node_ids
        }

    def _journal_progress(
        self, run: _PrepareRun, statuses: Mapping[str, PrepareStatus]
    ) -> None:
        """Journal one progress event with bounded, path-free per-node details."""
        total = run.draft.model.weight_bytes
        progress = bounded_node_progress(
            {
                node_id: {
                    "state": status.state,
                    "step": status.step or status.state,
                    "downloaded_bytes": status.downloaded_bytes,
                    "total_bytes": total,
                }
                for node_id, status in statuses.items()
            },
            run.node_ids,
        )
        parts = []
        for node_id, item in progress.items():
            detail = str(item["step"])
            downloaded = item["downloaded_bytes"]
            if item["step"] == "downloading" and isinstance(downloaded, int):
                detail += f" {downloaded / GIB:.1f}/{total / GIB:.1f} GiB"
            parts.append(f"{node_id}: {detail}")
        self.journal.advance(
            run.operation_id,
            phase=OperationPhase.PREPARING,
            code="prepare_progress",
            message=" · ".join(parts),
            details={"progress_by_node": progress},
        )


def _require_progressing(
    statuses: Mapping[str, PrepareStatus], missing_polls: dict[str, int]
) -> None:
    """Raise for a failed node or one whose unit stopped reporting."""
    for node_id, status in statuses.items():
        if status.state == "failed":
            raise RecipeError(
                "prepare_failed",
                f"{node_id}: {status.message or 'prepare failed'}",
                "Check free disk space, Docker access, and (for gated models) "
                "`hf auth login` on that node.",
            )
        missing_polls[node_id] = (
            missing_polls[node_id] + 1 if status.state in {"absent", "unknown"} else 0
        )
        if missing_polls[node_id] >= MAX_MISSING_POLLS:
            raise RecipeError(
                "prepare_unobservable",
                f"{node_id}: the prepare unit stopped reporting progress.",
                "Check SSH connectivity and the node's user systemd manager, "
                "then prepare again.",
            )


def _node_facts(node_id: str, status: PrepareStatus, home: str) -> NodeFacts:
    """Validate the facts a succeeded prepare reported for one node."""
    facts = status.facts
    image_id = facts.get("IMAGE_ID", "")
    manifest = facts.get("MANIFEST_SHA256", "")
    manifest_path = facts.get("MANIFEST_PATH", "")
    version = facts.get("VLLM_VERSION", "")
    memory = facts.get("MEM_TOTAL", "")
    if (
        not DIGEST_RE.fullmatch(image_id)
        or not SHA256_RE.fullmatch(manifest)
        or manifest_path not in MANIFEST_PATHS
        or not VERSION_RE.fullmatch(version)
        or not memory.isdecimal()
    ):
        raise RecipeError(
            "prepare_incomplete",
            f"{node_id}: prepare reported incomplete or malformed results.",
        )
    return NodeFacts(
        node_id=node_id,
        home=facts.get("HOME_DIR") or home,
        image_id=image_id,
        vllm_version=version,
        manifest_sha256=manifest,
        manifest_path=manifest_path,
        memory_total_bytes=int(memory),
    )


def _require_ok(result: CommandResult) -> None:
    """Turn a failed remote prepare step into a :class:`RecipeError`."""
    if not result.ok:
        raise RecipeError(
            result.code or "prepare_failed",
            result.message or "A remote prepare step failed.",
        )


def _join_and(items: list[str]) -> str:
    """Join names for a sentence: ``a``, ``a and b``, ``a, b and c``."""
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"
