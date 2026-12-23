# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Parsers for the ``KEY=VALUE`` output of fixed remote scripts.

Remote output is evidence, not trusted input. A value that decides whether a
node is free, owned or ready is read with a ``required_`` function, which raises
``UnreadableOutput``: a probe that did not work never looks like a free node.
Any other value that is missing or malformed is unknown, never zero.
"""

from __future__ import annotations

import base64
from collections.abc import Iterable, Mapping


class UnreadableOutput(ValueError):
    """A script's output lacks a value that a decision rests on."""

    def __init__(self, key: str) -> None:
        super().__init__(f"the node answered without a readable {key}")


class ToolDidNotAnswer(UnreadableOutput):
    """The output lacks what a tool of the node, such as docker, should have said."""

    def __init__(self, tools: str) -> None:
        # Skips the parent's constructor on purpose: its text names a key.
        ValueError.__init__(self, f"{tools} did not answer on the node")


def parse_key_values(items: Iterable[str]) -> dict[str, str]:
    """Split each item on its first ``=``; a repeated key keeps its last value."""
    fields: dict[str, str] = {}
    for item in items:
        key, separator, value = item.partition("=")
        if separator and key:
            fields[key] = value
    return fields


def parse_fields(text: str) -> dict[str, str]:
    return parse_key_values(text.splitlines())


def decode_b64(value: str) -> str:
    """Decode one base64 field as UTF-8 text, or return ``""`` if malformed."""
    try:
        return base64.b64decode(value, validate=True).decode("utf-8", errors="replace")
    except (ValueError, UnicodeError):
        return ""


def parse_int(value: str | None) -> int | None:
    """Read a count, which awk may print as ``1.28e+11``; None if there is none."""
    try:
        number = float(value or "")
    except ValueError:
        return None
    return int(number) if number >= 0 and number.is_integer() else None


def require_tool_answers(fields: Mapping[str, str]) -> None:
    """Raise if a tool that the script asked did not answer.

    The script then reports nothing found, which is no proof that nothing is there.
    """
    tools = required_text(fields, "NO_ANSWER", may_be_empty=True).split()
    if tools:
        raise ToolDidNotAnswer(" and ".join(tools))


def required_int(fields: Mapping[str, str], key: str) -> int:
    value = parse_int(fields.get(key))
    if value is None:
        raise UnreadableOutput(key)
    return value


def required_text(
    fields: Mapping[str, str], key: str, *, may_be_empty: bool = False
) -> str:
    """Read a text; ``may_be_empty`` is for scripts that print "" for nothing."""
    value = fields.get(key)
    if value is None or not (value or may_be_empty):
        raise UnreadableOutput(key)
    return value


def required_flag(fields: Mapping[str, str], key: str) -> bool:
    """Read ``1`` or ``true``, ``0`` or ``false``."""
    value = {"1": True, "true": True, "0": False, "false": False}.get(
        fields.get(key, "")
    )
    if value is None:
        raise UnreadableOutput(key)
    return value
