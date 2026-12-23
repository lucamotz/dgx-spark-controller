# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""The base class of every failure the API reports to the operator."""

from __future__ import annotations


class ControllerError(Exception):
    """A user-facing failure.

    Attributes:
        code: Stable machine-readable code.
        message: Explanation without secrets or untrusted remote text.
        remediation: Next step for the operator, possibly empty.

    """

    def __init__(self, code: str, message: str, remediation: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.remediation = remediation
