# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Lenient parsers for the ``KEY=VALUE`` output of fixed remote scripts.

Remote output is evidence, not trusted input: malformed lines are skipped and
malformed values decode to an empty or zero value instead of raising.
"""

from __future__ import annotations

import base64
from collections.abc import Iterable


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


def parse_int(value: str | None) -> int:
    """Read a number without its fraction; a missing or malformed one is 0."""
    try:
        return int(float(value or "0"))
    except ValueError:
        return 0
