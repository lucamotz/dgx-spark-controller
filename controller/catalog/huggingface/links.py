# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Parse a pasted Hugging Face model link or ``org/name[@revision]`` id."""

from __future__ import annotations

import re
import urllib.parse
from dataclasses import dataclass

from controller.catalog.http import CatalogError

LINK_HOSTS = frozenset({"huggingface.co", "www.huggingface.co", "hf.co"})
MAX_LINK_LENGTH = 2048

_REPO_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_REVISION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")
_COMMIT_LINK_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_NON_MODEL_SECTIONS = {
    "datasets": "Dataset links are not models.",
    "spaces": "Space links are not models.",
    "collections": "Collection links are not models. Paste one model's link.",
}
_RESERVED_FIRST_SEGMENTS = frozenset(
    {
        "api",
        "blog",
        "chat",
        "docs",
        "enterprise",
        "join",
        "learn",
        "login",
        "models",
        "new",
        "notifications",
        "oauth",
        "organizations",
        "papers",
        "posts",
        "pricing",
        "search",
        "settings",
        "tasks",
    }
)
_LINK_REMEDIATION = (
    "Paste a model page link such as huggingface.co/Qwen/Qwen3-8B, "
    "an 'org/name' id, or 'org/name@revision'."
)


@dataclass(frozen=True)
class HFReference:
    """A validated model repository id and optional requested revision."""

    repo_id: str
    revision: str | None


def _invalid_link(message: str) -> CatalogError:
    return CatalogError("invalid_model_link", message, _LINK_REMEDIATION)


def check_repo_part(part: str, label: str) -> str:
    if (
        not _REPO_PART_RE.fullmatch(part)
        or ".." in part
        or "--" in part
        or part.endswith((".", "-"))
        or part.lower().endswith(".git")
    ):
        raise _invalid_link(
            f"The {label} must be 1-96 letters, digits, '.', '_' or '-', start "
            "with a letter or digit, contain no '..' or '--', and not end with "
            "'.', '-' or '.git'."
        )
    return part


def _validate_revision(revision: str) -> str:
    if (
        not _REVISION_RE.fullmatch(revision)
        or ".." in revision
        or "//" in revision
        or revision.endswith("/")
    ):
        raise _invalid_link(
            "The revision must be a branch, tag or commit of 1-128 letters, "
            "digits, '.', '_', '-' or '/' and must not contain '..'."
        )
    return revision


def _check_first_segment(segment: str) -> None:
    lowered = segment.lower()
    if lowered in _NON_MODEL_SECTIONS:
        raise _invalid_link(_NON_MODEL_SECTIONS[lowered])
    if lowered in _RESERVED_FIRST_SEGMENTS:
        raise _invalid_link("The link is not a model page.")


def _reference(org: str, name: str, revision: str | None) -> HFReference:
    _check_first_segment(org)
    check_repo_part(org, "organization")
    check_repo_part(name, "model name")
    if revision is not None:
        _validate_revision(revision)
    return HFReference(repo_id=f"{org}/{name}", revision=revision)


def _url_segments(value: str) -> list[str]:
    parts = urllib.parse.urlsplit(value)
    if parts.scheme.lower() not in ("http", "https"):
        raise _invalid_link("Only https links to huggingface.co models are accepted.")
    if "@" in parts.netloc:
        raise _invalid_link("Model links must not contain credentials.")
    if ":" in parts.netloc:
        raise _invalid_link("Model links must not contain a port.")
    if parts.netloc.lower() not in LINK_HOSTS:
        raise _invalid_link("Only huggingface.co and hf.co model links are accepted.")
    path = parts.path
    if not path.startswith("/") or path == "/":
        raise _invalid_link("The link does not name a model.")
    segments = path[1:].split("/")
    if segments[-1] == "":
        segments.pop()
    if any(segment == "" for segment in segments):
        raise _invalid_link("The link contains an empty path segment.")
    try:
        decoded = [
            urllib.parse.unquote(segment, encoding="utf-8", errors="strict")
            for segment in segments
        ]
    except UnicodeDecodeError:
        raise _invalid_link("The link has an invalid percent-encoding.") from None
    if any(segment in ("", ".", "..") for segment in decoded):
        raise _invalid_link("The link must not contain '.' or '..' segments.")
    return decoded


def _parse_url(value: str) -> HFReference:
    decoded = _url_segments(value)
    _check_first_segment(decoded[0])
    if len(decoded) < 2:
        raise _invalid_link(
            "The link must include the organization, e.g. huggingface.co/org/name."
        )
    org, name, rest = decoded[0], decoded[1], decoded[2:]
    revision: str | None = None
    if rest:
        section = rest[0]
        if section in ("tree", "blob", "resolve"):
            if len(rest) < 2:
                raise _invalid_link(f"The {section} link does not name a revision.")
            revision = rest[1]
        elif section == "commit":
            if len(rest) != 2 or not _COMMIT_LINK_RE.fullmatch(rest[1]):
                raise _invalid_link(
                    "A commit link must end with a 7-40 character hex commit id."
                )
            revision = rest[1].lower()
        else:
            raise _invalid_link(
                "Only model page, tree, blob, resolve and commit links are supported."
            )
    return _reference(org, name, revision)


def _parse_plain(value: str) -> HFReference:
    repo, separator, revision = value.partition("@")
    if separator and not revision:
        raise _invalid_link("The revision after '@' is empty.")
    segments = repo.split("/")
    _check_first_segment(segments[0])
    if len(segments) == 1:
        raise _invalid_link("The model id must include the organization: org/name.")
    if len(segments) != 2:
        raise _invalid_link("A model id has exactly one '/', for example org/name.")
    return _reference(segments[0], segments[1], revision if separator else None)


def parse_hf_link(text: str) -> HFReference:
    """Parse a pasted Hugging Face model link or ``org/name[@revision]`` id.

    Accepted forms: ``https://huggingface.co/org/name`` and its ``http``,
    ``www.``, ``hf.co`` and scheme-less equivalents (a trailing slash, query
    and fragment are ignored), optionally followed by ``/tree/<rev>[/...]``,
    ``/blob/<rev>/<file>``, ``/resolve/<rev>/<file>`` or ``/commit/<sha>``;
    plain ``org/name``; and ``org/name@rev``. Path segments are
    percent-decoded exactly once, so ``refs%2Fpr%2F1`` becomes ``refs/pr/1``.

    Args:
        text: Untrusted operator input.

    Returns:
        The validated reference; ``revision`` is ``None`` when not given.

    Raises:
        CatalogError: ``invalid_model_link`` for datasets, spaces,
            collections, other hosts, credentials, ports, ``..``, ``--``, a
            ``.git`` suffix, ids without an organization, or characters
            outside the Hub's repository and revision syntax.

    """
    if not isinstance(text, str):
        raise _invalid_link("The model link must be text.")
    value = text.strip()
    if not value:
        raise _invalid_link("The model link is empty.")
    if len(value) > MAX_LINK_LENGTH:
        raise _invalid_link("The model link is too long.")
    if (
        any(ord(char) <= 0x20 or 0x7F <= ord(char) <= 0x9F for char in value)
        or "\\" in value
    ):
        raise _invalid_link(
            "The model link must not contain spaces, control characters or backslashes."
        )
    schemeless_prefixes = tuple(f"{host}/" for host in LINK_HOSTS)
    if "://" not in value and value.lower().startswith(schemeless_prefixes):
        value = "https://" + value
    if "://" in value:
        return _parse_url(value)
    return _parse_plain(value)
