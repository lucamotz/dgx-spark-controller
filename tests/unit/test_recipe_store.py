# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Recipe drafts on disk (controller/recipes/store.py)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from controller.recipes.spec import RecipeError
from controller.recipes.store import RecipeStore


class UnreadableDraftTests(unittest.TestCase):
    def test_a_damaged_draft_is_left_out_and_logged_once(self) -> None:
        for content in (b"{not json", '{"display_name": "Größe"}'.encode("latin-1")):
            with self.subTest(content), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "r-0123456789ab.json"
                path.write_bytes(content)
                store = RecipeStore(Path(directory))

                with self.assertLogs("controller.recipes.store", "WARNING") as logs:
                    self.assertEqual([], store.list())
                    self.assertEqual([], store.list())
                self.assertEqual(1, len(logs.output))
                self.assertIn(str(path), logs.output[0])
                with self.assertRaises(RecipeError) as raised:
                    store.get(path.stem)
                self.assertEqual("invalid_recipe", raised.exception.code)


if __name__ == "__main__":
    unittest.main()
