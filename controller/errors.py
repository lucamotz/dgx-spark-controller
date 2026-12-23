# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""The base class of failures that carry a code and a next step."""

from __future__ import annotations


class ControllerError(Exception):
    """A user-facing failure.

    Attributes:
        code: Stable machine-readable code.
        message: Explanation. It can quote a node, so pass it through
            ``resources.safe_text`` before display.
        remediation: Next step for the operator, possibly empty.

    """

    def __init__(self, code: str, message: str, remediation: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.remediation = remediation
