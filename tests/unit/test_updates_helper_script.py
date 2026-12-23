# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""The root update helper, exercised only as a non-root user and as text."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from harness import install_stubs

from controller.updates import nodeops
from controller.updates.node_reports import parse_run_status

SCRIPT = (
    Path(nodeops.__file__).with_name("templates") / "dgx-spark-controller-update.sh"
)
SOURCE = SCRIPT.read_text(encoding="utf-8")
BASH = shutil.which("bash") or ""
HELPER = "/usr/local/sbin/dgx-spark-controller-update"


@unittest.skipUnless(BASH, "bash is required")
class HelperScriptTests(unittest.TestCase):
    def run_bash(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [BASH, *args],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            env={"PATH": "/usr/bin:/bin"},
        )

    def test_script_parses(self) -> None:
        result = self.run_bash("-n", str(SCRIPT))
        self.assertEqual(0, result.returncode, result.stderr)

    def test_version_needs_no_privileges(self) -> None:
        result = self.run_bash(str(SCRIPT), "version")
        self.assertEqual((0, "HELPER_VERSION=1\n"), (result.returncode, result.stdout))

    def test_anything_but_one_known_subcommand_is_a_usage_error(self) -> None:
        for args in ((), ("status", "extra"), ("shell",), ("",), ("--help",)):
            with self.subTest(args=args):
                result = self.run_bash(str(SCRIPT), *args)
                self.assertEqual(
                    (64, "ERROR=usage\n"), (result.returncode, result.stdout)
                )

    @unittest.skipIf(os.geteuid() == 0, "the helper must not run as root here")
    def test_privileged_subcommands_refuse_a_non_root_user(self) -> None:
        for subcommand in (
            "check",
            "download",
            "apply",
            "status",
            "reboot",
            "install",
            "uninstall",
            "run-download",
            "run-apply",
        ):
            with self.subTest(subcommand=subcommand):
                result = self.run_bash(str(SCRIPT), subcommand)
                self.assertEqual(
                    (77, "ERROR=not-root\n"), (result.returncode, result.stdout)
                )

    def test_sudoers_rule_allows_only_the_unprivileged_entry_points(self) -> None:
        block = re.search(r"\n  \{\n(.*?)\n  \} >\"\$tmp_sudoers\"", SOURCE, re.S)
        assert block is not None
        result = self.run_bash("-c", f"HELPER={HELPER}\nuser=spark\n{block[1]}")

        rule = result.stdout.splitlines()[-1]
        allowed = ", ".join(
            f"{HELPER} {command}"
            for command in ("check", "download", "apply", "status", "reboot")
        )
        self.assertEqual(f"spark ALL=(root) NOPASSWD: {allowed}", rule)


@unittest.skipUnless(BASH, "bash is required")
class FirmwareRefreshTests(unittest.TestCase):
    """The helper's firmware_refresh, run against stub relay and fwupdmgr."""

    def refresh(self, fwupd_status: int) -> int:
        function = re.search(r"^firmware_refresh\(\) \{.*?^\}\n", SOURCE, re.S | re.M)
        assert function is not None
        with tempfile.TemporaryDirectory() as work:
            bin_dir = Path(work, "bin")
            bin_dir.mkdir()
            install_stubs(bin_dir, {"fwupdmgr": f"exit {fwupd_status}"})
            script = (
                f'FIRMWARE_DIR="{work}/fw"\n'
                "LVFS_METADATA_URL=x LVFS_REMOTE=lvfs\n"
                'relay_get() { : > "$2"; }\n' + function.group(0) + "firmware_refresh\n"
            )
            return subprocess.run(
                [BASH, "-c", script],
                env={"PATH": f"{bin_dir}:/usr/bin:/bin"},
                timeout=30,
                check=False,
            ).returncode

    def test_metadata_fwupd_already_holds_is_not_a_failure(self) -> None:
        # fwupd exits 2 when the node already has this signed metadata.
        self.assertEqual(0, self.refresh(2))

    def test_metadata_fwupd_rejects_fails(self) -> None:
        self.assertEqual(1, self.refresh(1))


@unittest.skipUnless(BASH, "bash is required")
class RunningUpdateTests(unittest.TestCase):
    """The whole helper in a scratch directory, as root to its stub ``id``.

    The stub systemctl prints the ActiveState of the update unit or the reboot
    timer, or fails like the real one when systemd does not answer.
    """

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ("bin", "sbin", "sudoers.d", "lib", "log"):
            (self.root / name).mkdir()
        install_stubs(
            self.root / "bin",
            {
                "id": "echo 0",
                "curl": "echo online",
                "systemd-run": f'echo "$*" >> {self.root}/started',
                "systemctl": """state=$STUB_UNIT
case "$*" in *.timer*) state=$STUB_TIMER ;; esac
[ -n "$state" ] || exit 1
case "$1" in
  is-active) [ "$state" = active ] ;;
  show) echo "$state" ;;
esac""",
            },
        )
        source = SOURCE.replace("export PATH=/usr/sbin:/usr/bin:/sbin:/bin\n", "")
        for path, scratch in (
            ("/usr/local/sbin", "sbin"),
            ("/etc/sudoers.d", "sudoers.d"),
            ("/var/lib", "lib"),
            ("/var/log", "log"),
            ("/proc/sys/kernel/random/boot_id", "boot_id"),
        ):
            source = source.replace(path, f"{self.root}/{scratch}")
        self.helper = self.root / "sbin" / "dgx-spark-controller-update"
        self.helper.write_text(source)
        (self.root / "boot_id").write_text("boot-1\n")
        self.state = self.root / "lib" / "dgx-spark-controller-update" / "state"
        self.state.parent.mkdir()
        self.state.write_text("STATE=running\nMODE=apply\n")

    def helper_output(self, command: str, unit: str, timer: str = "inactive") -> str:
        return subprocess.run(
            [BASH, str(self.helper), command],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            env={
                "PATH": f"{self.root}/bin:/usr/bin:/bin",
                "SUDO_USER": "spark",
                "STUB_UNIT": unit,
                "STUB_TIMER": timer,
            },
        ).stdout

    def assert_untouched(self) -> None:
        self.assertFalse((self.root / "started").exists())
        self.assertIn("STATE=running\n", self.state.read_text())
        self.assertEqual([], list((self.root / "sudoers.d").iterdir()))
        self.assertTrue(self.helper.exists())

    def test_a_run_is_interrupted_only_once_its_unit_is_gone(self) -> None:
        for unit, state in (
            ("active", "running"),
            ("activating", "running"),
            ("deactivating", "running"),
            ("", "running"),
            ("inactive", "interrupted"),
            ("failed", "interrupted"),
        ):
            with self.subTest(unit=unit):
                status = parse_run_status(self.helper_output("status", unit))
                self.assertEqual(state, status.state)

    def test_a_run_that_ends_during_the_status_call_keeps_its_result(self) -> None:
        systemctl = self.root / "bin" / "systemctl"
        for result in ("succeeded", "failed"):
            self.state.write_text("STATE=running\nMODE=apply\n")
            systemctl.write_text(
                "#!/bin/sh\n"
                f"printf 'STATE={result}\\nMODE=apply\\nPACKAGES=3\\n' > {self.state}\n"
                "echo inactive\n"
            )
            with self.subTest(result):
                status = parse_run_status(self.helper_output("status", "inactive"))
                self.assertEqual((result, 3), (status.state, status.packages))

    def test_nothing_starts_or_changes_while_systemd_does_not_answer(self) -> None:
        commands = ("check", "download", "apply", "reboot", "install", "uninstall")
        for command in commands:
            with self.subTest(command):
                self.assertEqual(
                    "ERROR=systemd-unavailable\n", self.helper_output(command, "")
                )
                self.assert_untouched()

    def test_nothing_starts_or_changes_while_a_run_is_active_or_stops(self) -> None:
        for unit in ("active", "deactivating"):
            for command in ("check", "reboot", "install", "uninstall"):
                with self.subTest(command, unit=unit):
                    self.assertEqual(
                        "ERROR=update-running\n", self.helper_output(command, unit)
                    )
                    self.assert_untouched()
            with self.subTest("apply", unit=unit):
                output = self.helper_output("apply", unit)
                self.assertTrue(output.startswith("ALREADY_RUNNING=1\nSTATE=running\n"))
                self.assert_untouched()

    def test_a_reboot_is_scheduled_once(self) -> None:
        accepted = "BOOT_ID=boot-1\nREBOOT_SCHEDULED=1\n"
        self.assertEqual(accepted, self.helper_output("reboot", "inactive", "active"))
        self.assert_untouched()
        unknown = self.helper_output("reboot", "inactive", timer="")
        self.assertIn("ERROR=systemd-unavailable\n", unknown)
        self.assert_untouched()

        self.assertEqual(accepted, self.helper_output("reboot", "inactive"))
        self.assertIn("systemctl reboot", (self.root / "started").read_text())


class HelperSourceTests(unittest.TestCase):
    def test_packaged_hash_is_the_hash_of_the_file(self) -> None:
        self.assertEqual(
            hashlib.sha256(SCRIPT.read_bytes()).hexdigest(), nodeops.helper_sha256()
        )

    def test_never_sources_or_evaluates_anything(self) -> None:
        command = re.compile(
            r"(?:^|[;&|(]|\b(?:then|do|else)\b)\s*(?:source|\.|eval)\s"
        )
        self.assertEqual(
            [], [line for line in SOURCE.splitlines() if command.search(line)]
        )
        self.assertNotRegex(SOURCE, r"\beval\b")

    def test_path_is_fixed_before_any_command_runs(self) -> None:
        lines = SOURCE.splitlines()
        export = lines.index("export PATH=/usr/sbin:/usr/bin:/sbin:/bin")
        preamble = [line for line in lines[:export] if line and line[0] != "#"]
        self.assertEqual(["set -euo pipefail", "umask 022"], preamble)

    def test_apt_refuses_insecure_repositories(self) -> None:
        for line in (
            'Acquire::AllowInsecureRepositories "false";',
            'Acquire::AllowDowngradeToInsecureRepositories "false";',
        ):
            self.assertIn(f"\n{line}\n", SOURCE)


class AptSourcesRewriteTests(unittest.TestCase):
    """Run the helper's embedded source rewrite against a temporary /etc/apt."""

    SIGNED = {
        "sources.list": "deb http://ports.ubuntu.com/ubuntu-ports noble main\n",
        "sources.list.d/nvidia.list": "deb https://repo.download.nvidia.com/x r main\n",
    }
    END_TO_END = {
        "sources.list.d/pro.sources": (
            "Types: deb\nURIs: https://esm.ubuntu.com/apps/ubuntu\n"
            "Suites: noble-apps-security\nComponents: main\n"
        ),
        "sources.list.d/local.list": "deb [trusted=yes] https://unsigned.example/ ./\n",
        "sources.list.d/weak.sources": (
            "Types: deb\nURIs: https://weak.example/\nSuites: ./\nAllow-Weak: yes\n"
        ),
    }

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        auth = self.root / "etc/apt/auth.conf.d/90ubuntu-advantage"
        auth.parent.mkdir(parents=True)
        auth.write_text("machine esm.ubuntu.com/apps/ubuntu/ login bearer password x\n")

    def rewrite(self, mode: str, sources: dict[str, str]) -> dict[str, str]:
        etc = self.root / "etc/apt"
        (etc / "sources.list.d").mkdir(exist_ok=True)
        for name, text in sources.items():
            (etc / name).write_text(text)
        target = self.root / mode
        (target / "sources.list.d").mkdir(parents=True)
        program = re.search(r"<<'PY'[^\n]*\n(.*?)\nPY\n", SOURCE, re.S)
        assert program is not None
        subprocess.run(
            [sys.executable, "-I", "-", mode, str(target)],
            input=program[1].replace('"/etc/apt/', f'"{etc}/'),
            text=True,
            check=True,
            timeout=30,
        )
        return {
            str(path.relative_to(target)): path.read_text()
            for path in target.rglob("*")
            if path.is_file()
        }

    def test_signed_sources_reach_the_relay_over_plain_http(self) -> None:
        nvidia = "deb http://repo.download.nvidia.com/x r main\n"
        self.assertEqual(
            {**self.SIGNED, "sources.list.d/nvidia.list": nvidia},
            self.rewrite("online", self.SIGNED),
        )

    def test_credentialed_and_unsigned_sources_stay_end_to_end(self) -> None:
        self.assertEqual(
            {"sources.list": "", **self.END_TO_END},
            self.rewrite("online", self.END_TO_END),
        )
        self.assertEqual(
            {"sources.list": ""}, self.rewrite("directory", self.END_TO_END)
        )

    def test_unsigned_sources_are_recognised_by_any_true_value(self) -> None:
        unsigned = {
            "sources.list.d/true.list": "deb [trusted=true] https://u.example/ ./\n",
            "sources.list.d/one.sources": (
                "Types: deb\nURIs: https://weak.example/\nSuites: ./\nTrusted: 1\n"
            ),
        }
        self.assertEqual({"sources.list": ""}, self.rewrite("directory", unsigned))


if __name__ == "__main__":
    unittest.main()
