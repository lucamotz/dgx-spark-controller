# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Generated profile files that successful prepares register.

Only a file whose name has the exact generated-profile shape, that parses as a
profile with that id and whose origin is ``generated`` counts; anything else in
the data directory is ignored.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from controller.config import ConfigError, load_profile
from controller.domain import ModelProfile, ProfileOrigin
from controller.paths import list_json_files, write_private_json
from controller.recipes.render import PREPARE_ID_RE, is_generated_profile_id
from controller.recipes.spec import RecipeDraft


@dataclass(frozen=True)
class GeneratedProfile:
    """A generated profile file in the data directory and its parsed contents."""

    path: Path
    profile: ModelProfile

    @property
    def profile_id(self) -> str:
        return self.profile.profile_id

    @property
    def node_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self.profile.node_selector.allowed_node_ids))

    @property
    def draft_id(self) -> str | None:
        return self.profile.provenance.get("draft_id")

    @property
    def prepare_id(self) -> str | None:
        value = self.profile.provenance.get("prepare_id", "")
        return value if PREPARE_ID_RE.fullmatch(value) else None

    def belongs_to(self, draft: RecipeDraft) -> bool:
        """Whether a prepare of ``draft`` registered this profile."""
        return self.draft_id == draft.draft_id or self.profile_id == draft.profile_id


def read_profiles(directory: Path) -> tuple[dict[Path, ModelProfile], list[Path]]:
    """The valid profiles in ``directory`` by path, and what cannot be read.

    That is a file, or ``directory`` itself if it is missing or cannot be listed.
    """
    try:
        paths = list_json_files(directory)
    except OSError:
        return {}, [directory]
    profiles: dict[Path, ModelProfile] = {}
    unreadable: list[Path] = []
    for path in paths:
        try:
            profiles[path] = load_profile(path)
        except (ConfigError, ValueError, OSError):
            # The controller writes a hidden file first and then renames it.
            if not path.name.startswith(".") and _is_listed(path):
                unreadable.append(path)
    return profiles, unreadable


def _is_listed(path: Path) -> bool:
    """Whether ``path`` was not deleted; also true for a link to a missing file."""
    try:
        return path in list_json_files(path.parent)
    except OSError:
        return True


class GeneratedProfileStore:
    """The generated profile files in one data directory."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)

    def path(self, profile_id: str) -> Path:
        return self.directory / f"{profile_id}.json"

    def exists(self, profile_id: str) -> bool:
        return self.path(profile_id).exists()

    def file_ids(self) -> set[str]:
        """The id of every profile file, whether or not it is valid."""
        return {path.stem for path in self.directory.glob("*.json")}

    def load(self) -> dict[str, GeneratedProfile]:
        """Valid generated profiles, by profile id."""
        return {
            profile.profile_id: GeneratedProfile(path, profile)
            for path, profile in read_profiles(self.directory)[0].items()
            if is_generated_profile_id(path.stem)
            and profile.profile_id == path.stem
            and profile.origin is ProfileOrigin.GENERATED
        }

    def for_draft(self, draft: RecipeDraft) -> dict[str, GeneratedProfile]:
        """Valid generated profiles that prepares of ``draft`` registered."""
        return {
            profile_id: item
            for profile_id, item in self.load().items()
            if item.belongs_to(draft)
        }

    def write(self, profile_id: str, document: Mapping[str, Any]) -> None:
        write_private_json(self.path(profile_id), document)
