# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Require the project SPDX header at the top of every Python file."""

import sys
from pathlib import Path

HEADER = """\
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project
"""


def has_header(text: str) -> bool:
    if text.startswith("#!"):
        text = text.partition("\n")[2]
    return text.startswith(HEADER)


def main(names: list[str]) -> int:
    missing = [
        name
        for name in names
        if (text := Path(name).read_text(encoding="utf-8")).strip()
        and not has_header(text)
    ]
    for name in missing:
        print(f"missing SPDX header: {name}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
