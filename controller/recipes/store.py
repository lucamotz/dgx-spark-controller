# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Local persistence for recipe drafts (one JSON file per draft)."""

from __future__ import annotations

import json
import logging
import secrets
import threading
from pathlib import Path

from controller.operations import utc_now
from controller.paths import list_json_files, write_private_json
from controller.recipes.spec import DRAFT_ID_RE, RecipeDraft, RecipeError
from controller.resources import redact_secrets

logger = logging.getLogger(__name__)


class RecipeStore:
    """Atomic, private JSON files under the controller's data directory."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self._mutex = threading.RLock()
        self._logged: set[Path] = set()  # the Recipes page polls the list

    @staticmethod
    def new_draft_id() -> str:
        return "r-" + secrets.token_hex(6)

    def _path(self, draft_id: str) -> Path:
        if not DRAFT_ID_RE.fullmatch(draft_id):
            raise RecipeError(
                "invalid_recipe_id",
                "The recipe id is invalid.",
                "Choose a recipe from the list.",
            )
        return self.directory / f"{draft_id}.json"

    def get(self, draft_id: str) -> RecipeDraft:
        path = self._path(draft_id)
        with self._mutex:
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                raise _not_found() from None
            except (OSError, ValueError) as error:
                raise RecipeError(
                    "invalid_recipe",
                    f"The stored recipe cannot be read: {type(error).__name__}.",
                ) from error
        return RecipeDraft.from_dict(raw)

    def scan(self) -> tuple[list[RecipeDraft], list[Path]]:
        """Every readable draft, and what cannot be read.

        That is a draft file, or the directory itself if it is missing or cannot be
        listed.
        """
        with self._mutex:
            try:
                paths = list_json_files(self.directory)
            except OSError:
                return [], [self.directory]
            drafts = self.list()
        readable = {draft.draft_id for draft in drafts}
        return drafts, [
            path
            for path in paths
            if DRAFT_ID_RE.fullmatch(path.stem) and path.stem not in readable
        ]

    def list(self) -> list[RecipeDraft]:
        """Every readable draft, the last saved first."""
        drafts: list[RecipeDraft] = []
        with self._mutex:
            try:
                paths = list_json_files(self.directory)
            except FileNotFoundError:
                return []
            except OSError as error:
                raise RecipeError(
                    "invalid_recipe",
                    f"The recipe folder cannot be read: {error.strerror}.",
                    "Restore the access to the folder recipes in the controller's "
                    "data directory.",
                ) from error
            for path in paths:
                if not path.name.startswith("r-"):
                    continue
                try:
                    drafts.append(self.get(path.stem))
                except RecipeError as error:
                    if path not in self._logged:
                        self._logged.add(path)
                        logger.warning("recipe %s is left out: %s", path, error)
        return sorted(drafts, key=lambda draft: draft.updated_at, reverse=True)

    def save(self, draft: RecipeDraft) -> RecipeDraft:
        now = utc_now()
        stored = draft.with_status(
            draft.status,
            # A failure message can quote an exception or the output of a node.
            message=redact_secrets(draft.message),
            created_at=draft.created_at or now,
            updated_at=now,
        )
        path = self._path(stored.draft_id)
        with self._mutex:
            write_private_json(path, stored.to_dict())
        return stored

    def delete(self, draft_id: str) -> None:
        path = self._path(draft_id)
        with self._mutex:
            try:
                path.unlink()
            except FileNotFoundError:
                raise _not_found() from None


def _not_found() -> RecipeError:
    return RecipeError(
        "recipe_not_found", "The recipe does not exist.", "Refresh the recipe list."
    )
