# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""The application icons.

They are committed outputs of :mod:`controller.assets.generate_icon`, so installing
the controller never needs an image toolchain.
"""

from __future__ import annotations

from pathlib import Path

_ASSETS_DIR = Path(__file__).resolve().parent
# 1024 px: source of the macOS bundle icon, and the Dock icon.
ICON_PNG = _ASSETS_DIR / "dgx-spark-controller.png"
# 256 px: Linux hicolor theme and GTK/Qt window icon.
ICON_PNG_256 = _ASSETS_DIR / "dgx-spark-controller-256.png"
