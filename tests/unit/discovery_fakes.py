# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""A local command runner and an error assertion shared by the discovery tests."""

from __future__ import annotations

import subprocess
import sys
import unittest
from collections.abc import Mapping
from contextlib import AbstractContextManager
from typing import Any

from harness import raises_code

from controller.discovery.commands import Runner
from controller.discovery.network import DiscoveryError

ED25519 = "AAAAC3NzaC1lZDI1NTE5AAAAIAABAgMEBQYHCAkKCwwNDg8QERITFBUWFxgZGhscHR4f"
"""A throwaway public key; its private half was discarded."""


class FakeRunner:
    """Answer ``subprocess.run`` calls by command name and record them.

    An answer is stdout text, an exit status, or an exception. A command without
    an answer is not installed.
    """

    def __init__(self, answers: Mapping[str, str | int | BaseException]) -> None:
        self.answers = answers
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        self.calls.append((argv, kwargs))
        command = argv[0].rsplit("/", 1)[-1]
        answer = self.answers.get(command, FileNotFoundError(command))
        if isinstance(answer, BaseException):
            raise answer
        if isinstance(answer, int):
            return subprocess.CompletedProcess(argv, answer, "", "remote text")
        return subprocess.CompletedProcess(argv, 0, answer, "remote text")


def printing_runner(stdout: bytes, stderr: bytes = b"") -> Runner:
    """Return a runner whose child process really prints these bytes."""
    script = (
        f"import sys; sys.stdout.buffer.write({stdout!r}); "
        f"sys.stderr.buffer.write({stderr!r})"
    )

    def run(_argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-c", script], **kwargs)

    return run


def assert_discovery_error(
    test: unittest.TestCase, code: str
) -> AbstractContextManager[Any]:
    return raises_code(test, DiscoveryError, code)
