# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""The one way the onboarding wizard runs a local command."""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Mapping, Sequence
from typing import Any

Runner = Callable[..., Any]
"""``subprocess.run`` compatible callable, injectable for tests."""


def run_captured(
    runner: Runner,
    argv: Sequence[str],
    *,
    timeout: float,
    input: str | None = None,
    env: Mapping[str, str] | None = None,
) -> Any:
    """Run a fixed argv without a shell and return the completed process.

    A non-zero exit never raises, so each caller maps it to its own safe error.
    Without ``input`` stdin is ``DEVNULL``: a tool that would prompt (for example
    ``ssh-keygen`` before an overwrite) reads EOF instead of waiting on a terminal.

    A banner or a ``known_hosts`` comment can hold any bytes. What is not UTF-8
    becomes U+FFFD, which is valid in JSON but never part of a key or a line break.
    """
    options: dict[str, Any] = {
        "capture_output": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout,
        "check": False,
    }
    if input is None:
        options["stdin"] = subprocess.DEVNULL
    else:
        options["input"] = input
    if env is not None:
        options["env"] = env
    return runner(list(argv), **options)
