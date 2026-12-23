# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Static checks of the browser UI: they need neither a server nor a browser."""

from __future__ import annotations

import re
import unittest
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEBUI = ROOT / "controller" / "webui"


class ShellParser(HTMLParser):
    """Collects the shell's element ids, asset links and button labels."""

    def __init__(self):
        super().__init__()
        self.ids: set[str] = set()
        self.assets: set[str] = set()
        self.buttons: list[str] = []
        self._in_button = False

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        self.ids.add(attributes.get("id", ""))
        if tag in {"script", "link"}:
            self.assets.add(attributes.get("src") or attributes.get("href", ""))
        if tag == "button":
            self._in_button = True
            self.buttons.append("")

    def handle_data(self, data):
        if self._in_button:
            self.buttons[-1] += data

    def handle_endtag(self, tag):
        if tag == "button":
            self._in_button = False


class UIShellStaticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = (WEBUI / "index.html").read_text(encoding="utf-8")
        cls.css = (WEBUI / "styles.css").read_text(encoding="utf-8")
        cls.docs = (ROOT / "docs" / "UI.md").read_text(encoding="utf-8")
        cls.scripts = {
            path.name: path.read_text(encoding="utf-8") for path in WEBUI.glob("*.js")
        }
        cls.shell = ShellParser()
        cls.shell.feed(cls.index)

    def test_shell_references_all_zero_build_assets(self):
        self.assertLessEqual({"/styles.css", "/app.js"}, self.shell.assets)
        imported = {
            module
            for source in self.scripts.values()
            for module in re.findall(r'from "\./([^"]+)"', source)
        }
        self.assertEqual(imported | {"app.js"}, set(self.scripts))
        self.assertLessEqual(
            {
                "summary-grid",
                "node-grid",
                "model-grid",
                "operation-list",
                "operation-detail",
                "warning-list",
                "deploy-modal",
                "log-modal",
                "confirm-modal",
            },
            self.shell.ids,
        )

    def test_shell_has_accessible_navigation_and_dialogs(self):
        for marker in (
            'aria-live="polite"',
            'role="dialog"',
            'aria-modal="true"',
            "Skip to main content",
        ):
            self.assertIn(marker, self.index)
        self.assertGreaterEqual(len(self.shell.buttons), 10)
        self.assertLessEqual({"Dashboard", "Diagnostics"}, set(self.shell.buttons))

    def test_visual_shell_has_focus_responsive_and_reduced_motion_rules(self):
        for rule in (
            ":focus-visible",
            "@media (max-width: 720px)",
            "@media (max-width: 430px)",
            "@media (prefers-reduced-motion: reduce)",
        ):
            self.assertIn(rule, self.css)

    def test_ui_contract_documents_routes_payloads_and_safety(self):
        for route in (
            "GET /api/health",
            "GET /api/v1/bootstrap",
            "GET /api/v1/operations/{id}",
            "GET /api/v1/operations/{id}/logs",
            "POST /api/v1/deployments",
            "DELETE /api/v1/deployments/{id}",
            "POST /api/v1/recover",
        ):
            self.assertIn(route, self.docs)
        for term in (
            "idempotency-key",
            "observed state",
            "redacted",
            "closing the app",
            "snake_case",
        ):
            self.assertIn(term, self.docs.lower())

    def test_no_frontend_runtime_dependency_or_build_marker(self):
        self.assertNotIn("<script>", self.index)
        for name, source in {
            "index.html": self.index,
            "styles.css": self.css,
            **self.scripts,
        }.items():
            with self.subTest(asset=name):
                self.assertNotRegex(
                    source, r"(?:react|vue|svelte|webpack|vite|npm run build)"
                )

    def test_scripts_respect_the_content_security_policy_and_dialogs(self):
        # The CSP drops a style="" attribute and blocks eval; confirmations use
        # the in-page dialog.
        for name, source in self.scripts.items():
            with self.subTest(script=name):
                self.assertNotRegex(source, r"\bstyle=|eval\(|window\.confirm")


if __name__ == "__main__":
    unittest.main()
