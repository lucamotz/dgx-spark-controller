# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Update node primitives: probe parsers, the helper hash gate and the fake."""

from __future__ import annotations

import base64
import hashlib
import os
import re
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock, patch

from harness import BashExecutor, install_stubs, raises_code

from controller.resources import safe_text
from controller.transport.ssh import (
    SSHExecution,
    SSHExecutionError,
    SSHExecutor,
    SSHNode,
)
from controller.updates.node_reports import (
    NodeFacts,
    RunStatus,
    UpdateCheck,
    UpdateNodeError,
    parse_check,
    parse_facts,
    parse_run_status,
)
from controller.updates.nodeops import (
    HELPER_PATH,
    HELPER_STAGING_PATH,
    RELAY_REMOTE_PORT,
    FakeUpdateNodeOps,
    SSHUpdateNodeOps,
    helper_bytes,
    helper_sha256,
    relay_hosts,
    relay_tunnels,
)
from controller.updates.relay import RelaySession, RelayStats

SHA = helper_sha256()
BOOT_ID = "6f0c1d2e-3a4b-4c5d-8e9f-001122334455"
PASSWORD = "correct horse;$(id)"
INSTALL_ARGV = (
    "/usr/bin/env",
    "LC_ALL=C",
    "/usr/bin/sudo",
    "-S",
    "-k",
    "-p",
    "",
    "--",
    "/bin/bash",
    HELPER_STAGING_PATH,
    "install",
)
CLEANUP = f"rm -f -- {HELPER_STAGING_PATH}\n"
RELAY = RelaySession(1234, "5e55" * 8, RelayStats())


class RecordingExecutor:
    """Record every SSH call and answer from queued results."""

    def __init__(self, *results: SSHExecution | Exception) -> None:
        self.results = list(results)
        self.calls: list[tuple[str, str | tuple[str, ...], str | None]] = []

    def _answer(self) -> SSHExecution:
        result = self.results.pop(0) if self.results else SSHExecution(0, "", "")
        if isinstance(result, Exception):
            raise result
        return result

    def run_script(
        self, node_id: str, script: str, *, timeout_seconds: float, check=False
    ) -> SSHExecution:
        self.calls.append(("script", script, None))
        return self._answer()

    def run_argv(
        self, node_id: str, argv: tuple[str, ...], *, stdin: str, timeout_seconds: float
    ) -> SSHExecution:
        self.calls.append(("argv", argv, stdin))
        return self._answer()

    def reverse_tunnel_command(
        self, node_id: str, remote_port: int, local_port: int
    ) -> tuple[str, ...]:
        return ("ssh", "-N", "-R", f"{remote_port}:{local_port}", node_id)


class InstallingExecutor(BashExecutor):
    """Run the scripts in a home directory and accept the staged helper."""

    def __init__(self, home: Path) -> None:
        super().__init__({"PATH": os.environ["PATH"]}, home)
        self.installed: list[tuple[bytes, int]] = []

    def run_argv(
        self, node_id: str, argv: tuple[str, ...], *, stdin: str, timeout_seconds: float
    ) -> SSHExecution:
        staged = self.home / HELPER_STAGING_PATH
        content = staged.read_bytes()
        self.installed.append((content, stat.S_IMODE(staged.stat().st_mode)))
        digest = hashlib.sha256(content).hexdigest()
        return SSHExecution(0, f"INSTALLED=1\nSHA256={digest}\n", "")


NO_LINKS = "LINKS_EXPECTED=0\nLINKS_PRESENT=0\n"


def probe(sha: str = SHA, owner: str = "root:root:755", sudo: str = "1") -> str:
    return (
        f"BOOT_ID={BOOT_ID}\n{NO_LINKS}HELPER_SHA256={sha}\nHELPER_OWNER={owner}\n"
        f"SUDO_OK={sudo}\n"
    )


class ParserTests(unittest.TestCase):
    def test_helper_state_is_decided_from_the_probe(self) -> None:
        for text, state in (
            (f"BOOT_ID={BOOT_ID}\n{NO_LINKS}", "missing"),
            (probe(sha="0" * 64), "outdated"),
            (probe(owner="spark:spark:755"), "outdated"),
            (probe(owner="root:root:757"), "outdated"),
            (probe(sudo=""), "no-sudo"),
            (probe(), "ready"),
        ):
            with self.subTest(state=state):
                self.assertEqual(state, parse_facts("spark-a", text, SHA).helper)

    def test_a_node_is_back_when_it_can_host_a_model(self) -> None:
        # A headless node's boot splash can keep systemd "starting" forever.
        ready = (
            f"BOOT_ID={BOOT_ID}\nSYSTEM_STATE=starting\nBOOT_JOBS=0\n"
            "USER_MANAGER=running\nDOCKER_READY=1\nGPU_READY=1\n"
            "LINKS_EXPECTED=2\nLINKS_PRESENT=2\n"
        )
        self.assertTrue(parse_facts("spark-a", ready, SHA).booted)
        still_booting = ready.replace("BOOT_JOBS=0", "BOOT_JOBS=3")
        self.assertFalse(parse_facts("spark-a", still_booting, SHA).booted)
        link_down = ready.replace("LINKS_PRESENT=2", "LINKS_PRESENT=1")
        self.assertFalse(parse_facts("spark-a", link_down, SHA).booted)
        for missing in (
            "BOOT_JOBS=0",
            "USER_MANAGER=running",
            "DOCKER_READY=1",
        ):
            with self.subTest(missing=missing):
                facts = parse_facts("spark-a", ready.replace(missing, ""), SHA)
                self.assertFalse(facts.booted)

    def test_run_is_read_only_from_prefixed_lines_of_a_ready_helper(self) -> None:
        status = "STATE=failed\nRUN_STATE=running\nRUN_MODE=apply\n"

        run = parse_facts("spark-a", probe() + status, SHA).run
        assert run is not None
        self.assertEqual(("running", "apply"), (run.state, run.mode))
        self.assertIsNone(parse_facts("spark-a", probe(sudo="0") + status, SHA).run)

    def test_source_hosts_keep_valid_names_and_prefer_https(self) -> None:
        sources = (
            "http://ports.ubuntu.com https://ports.ubuntu.com "
            "https://security.ubuntu.com http://security.ubuntu.com "
            "http://PPA.launchpadcontent.net http://repo.example.com:8080 "
            "http://user@evil.example http://10.0.0.1 http://localhost "
            "ftp://ftp.example.org http://.."
        )
        text = f"BOOT_ID={BOOT_ID}\n{NO_LINKS}SOURCES={sources}\n"
        facts = parse_facts("spark-a", text, SHA)
        self.assertEqual(
            {
                "ports.ubuntu.com": "https",
                "ppa.launchpadcontent.net": "http",
                "security.ubuntu.com": "https",
            },
            facts.source_hosts,
        )

    def test_relay_hosts_merge_nodes_and_prefer_https(self) -> None:
        nodes = [
            NodeFacts("spark-a", True, source_hosts={"ports.ubuntu.com": "http"}),
            NodeFacts("spark-b", True, source_hosts={"ports.ubuntu.com": "https"}),
            NodeFacts("spark-c", True, source_hosts={"ports.ubuntu.com": "http"}),
        ]
        self.assertEqual({"ports.ubuntu.com": "https"}, relay_hosts(nodes))

    def test_hostile_run_status_values_are_dropped(self) -> None:
        text = (
            "STATE=pwned\nMODE=install\nSTEP=apt;reboot\nPACKAGES=1e9\n"
            "FIRMWARE=-1\nFAILED_STEP=../../etc/shadow\nLOG_TAIL=%%%\n"
        )
        self.assertEqual(RunStatus(state="unknown"), parse_run_status(text))

    def test_an_install_is_known_only_from_readable_counts(self) -> None:
        for counts, installed in (
            ("PACKAGES=0\nFIRMWARE=0\nREBOOT_REQUIRED=0\n", False),
            ("PACKAGES=0\nFIRMWARE=0\nREBOOT_REQUIRED=1\n", True),
            ("PACKAGES=3\nFIRMWARE=x\nREBOOT_REQUIRED=\n", True),
            ("PACKAGES=x\nFIRMWARE=0\nREBOOT_REQUIRED=0\n", None),
            ("PACKAGES=0\nREBOOT_REQUIRED=0\n", None),
            ("PACKAGES=0\nFIRMWARE=0\nREBOOT_REQUIRED=\n", None),
        ):
            with self.subTest(counts):
                self.assertIs(installed, parse_run_status(counts).installed)

    def test_a_run_names_the_boot_that_reported_it(self) -> None:
        status = f"STATE=succeeded\nRUN_BOOT_ID=x\nCURRENT_BOOT_ID={BOOT_ID}\n"
        self.assertEqual(BOOT_ID, parse_run_status(status).boot_id)

    def test_log_tail_is_bounded(self) -> None:
        tail = "\n".join([f"line {number}" for number in range(40)] + ["x" * 400])
        encoded = base64.b64encode(tail.encode()).decode()

        log_tail = parse_run_status(f"STATE=failed\nLOG_TAIL={encoded}\n").log_tail
        self.assertEqual(30, len(log_tail))
        self.assertEqual(("line 11", "x" * 300), (log_tail[0], log_tail[-1]))

    def test_oversized_numbers_are_dropped(self) -> None:
        self.assertIsNone(parse_run_status("PACKAGES=" + "9" * 5000).packages)

    def test_check_reports_pending_updates(self) -> None:
        text = "PACKAGES=12\nFIRMWARE=1\nREBOOT_REQUIRED=0\n"
        self.assertEqual(UpdateCheck(12, 1, False), parse_check(text))

    def test_a_check_without_a_readable_value_is_not_up_to_date(self) -> None:
        text = "PACKAGES=0\nFIRMWARE=0\nREBOOT_REQUIRED=0\n"
        self.assertEqual(UpdateCheck(0, 0, False), parse_check(text))
        for key in ("PACKAGES", "FIRMWARE", "REBOOT_REQUIRED"):
            for damaged in ("", f"{key}=\n", f"{key}=x\n", f"{key}=1e3\n"):
                with self.subTest(key, damaged=damaged):
                    with raises_code(
                        self, UpdateNodeError, "update_check_failed"
                    ) as caught:
                        parse_check(text.replace(f"{key}=0\n", damaged))
                    self.assertIn(key, caught.exception.message)

    def test_failed_check_carries_a_safe_error_code(self) -> None:
        for text, code in (
            ("ERROR=relay-unreachable\n", "relay_unreachable"),
            ("ERROR=$(reboot)\n", "update_check_failed"),
            ("PACKAGES=3\n", "update_check_failed"),
        ):
            with self.subTest(text), raises_code(self, UpdateNodeError, code):
                parse_check(text)

    def test_a_check_during_an_earlier_run_says_that_the_helper_is_busy(self) -> None:
        with raises_code(self, UpdateNodeError, "update_running") as caught:
            parse_check("ERROR=update-running\n")
        self.assertIn("still busy", caught.exception.message)

    def test_a_check_names_a_systemd_that_does_not_answer(self) -> None:
        with raises_code(self, UpdateNodeError, "systemd_unavailable") as caught:
            parse_check("ERROR=systemd-unavailable\n")
        self.assertIn("systemd on the node", caught.exception.message)


class HelperCallTests(unittest.TestCase):
    def test_a_node_without_a_boot_id_or_readable_links_is_not_observable(
        self,
    ) -> None:
        for key in ("BOOT_ID", "LINKS_EXPECTED", "LINKS_PRESENT"):
            for damaged in ("", f"{key}=x\n", f"{key}=2.0\n"):
                text = re.sub(rf"{key}=.*\n", damaged, probe())
                executor = RecordingExecutor(SSHExecution(0, text, ""))
                with self.subTest(key, damaged=damaged):
                    facts = SSHUpdateNodeOps(executor, {}).facts("spark-a")
                    self.assertFalse(facts.reachable)
                    self.assertIn(key, facts.message)

    def test_a_lost_connection_is_not_an_unreadable_answer(self) -> None:
        lost = SSHExecution(255, "PACKAGES=3\n", "")
        ops = SSHUpdateNodeOps(RecordingExecutor(lost), {})
        with raises_code(self, UpdateNodeError, "node_unreachable") as caught:
            ops.check("spark-a")
        self.assertIn("SSH connection to spark-a failed", caught.exception.message)

    def test_a_scheduled_reboot_is_accepted_whatever_ends_the_connection(self) -> None:
        answer = f"BOOT_ID={BOOT_ID}\nREBOOT_SCHEDULED=1\n"
        for status in (0, 1, 255):
            executor = RecordingExecutor(SSHExecution(status, answer, ""))
            with self.subTest(status=status):
                SSHUpdateNodeOps(executor, {}).reboot("spark-a", BOOT_ID)

    def test_a_reboot_without_its_answer_is_unknown_or_refused(self) -> None:
        LOST = "node_unreachable"  # noqa: N806
        for status, answer, code in (
            (255, f"BOOT_ID={BOOT_ID}\n", LOST),
            (0, "ERROR=not-root\nSYSTEM_STATE=running\n", "not_root"),
            # Possible again once the run's unit has stopped or systemd answers.
            (0, "ERROR=update-running\nSYSTEM_STATE=running\n", LOST),
            (0, "ERROR=systemd-unavailable\nSYSTEM_STATE=running\n", LOST),
            (0, "SYSTEM_STATE=degraded\n", "reboot_failed"),
            # Going down, perhaps for an earlier request whose answer was lost.
            (0, "ERROR=reboot-schedule-failed\nSYSTEM_STATE=stopping\n", LOST),
            (0, "SYSTEM_STATE=\n", LOST),
            (0, "SYSTEM_STATE=maintenance\n", LOST),
        ):
            executor = RecordingExecutor(SSHExecution(status, answer, ""))
            with self.subTest(answer), raises_code(self, UpdateNodeError, code):
                SSHUpdateNodeOps(executor, {}).reboot("spark-a", BOOT_ID)

    def test_a_probe_that_loses_its_connection_is_not_observable(self) -> None:
        # Without its last lines the helper would read as missing.
        for output in (f"BOOT_ID={BOOT_ID}\n", f"BOOT_ID={BOOT_ID}\n{NO_LINKS}"):
            executor = RecordingExecutor(SSHExecution(255, output, ""))
            with self.subTest(output):
                facts = SSHUpdateNodeOps(executor, {}).facts("spark-a")
                self.assertFalse(facts.reachable)
                self.assertEqual("the SSH connection was lost", facts.message)

    def test_every_helper_call_checks_the_hash_before_sudo(self) -> None:
        calls = {
            "check": lambda ops: ops.check("spark-a"),
            "download": lambda ops: ops.start_run("spark-a", "download"),
            "apply": lambda ops: ops.start_run("spark-a", "apply"),
            "status": lambda ops: ops.run_status("spark-a"),
            "reboot": lambda ops: ops.reboot("spark-a", BOOT_ID),
        }
        for subcommand, call in calls.items():
            answer = "ERROR=helper-mismatch\nSYSTEM_STATE=running\n"
            mismatch = SSHExecution(3, answer, "")
            executor = RecordingExecutor(mismatch)
            with (
                self.subTest(subcommand),
                raises_code(self, UpdateNodeError, "helper_mismatch"),
            ):
                call(SSHUpdateNodeOps(executor, {}))
            [(_kind, script, _stdin)] = executor.calls
            assert isinstance(script, str)
            self.assertLess(script.index(f"!= {SHA}"), script.index("sudo"))
            self.assertIn(f'exec sudo -n "$helper" {subcommand}\n', script)
            self.assertEqual(1, script.count("sudo"))

    def test_start_run_accepts_only_download_and_apply(self) -> None:
        executor = RecordingExecutor()
        for mode in ("check", "install", "run-apply", "apply; reboot"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                SSHUpdateNodeOps(executor, {}).start_run("spark-a", mode)
        self.assertEqual([], executor.calls)

    def test_probe_asks_sudo_for_status_only_after_the_hash_matches(self) -> None:
        executor = RecordingExecutor(SSHExecution(0, f"BOOT_ID={BOOT_ID}\n", ""))
        SSHUpdateNodeOps(executor, {}).facts("spark-a")

        [(_kind, script, _stdin)] = executor.calls
        assert isinstance(script, str)
        self.assertIn(f"expected={SHA}\n", script)
        self.assertEqual(1, script.count("sudo"))
        self.assertLess(
            script.index('[ "$actual" = "$expected" ] && '), script.index("sudo -n")
        )

    def test_closing_the_relay_ends_every_tunnel(self) -> None:
        processes = [FakeTunnelProcess(), FakeTunnelProcess()]
        token = SSHExecution(0, f"{RELAY.token}\n", "")
        executor = RecordingExecutor(token, token)
        with patch(
            "controller.updates.nodeops.subprocess.Popen", side_effect=processes
        ) as popen:
            tunnels = SSHUpdateNodeOps(executor, {}).open_relay(["a", "b"], RELAY)
        self.assertEqual(
            [
                list(executor.reverse_tunnel_command(node_id, RELAY_REMOTE_PORT, 1234))
                for node_id in ("a", "b")
            ],
            [call.args[0] for call in popen.call_args_list],
        )
        self.assertEqual(subprocess.PIPE, popen.call_args.kwargs["stdin"])

        tunnels.close()
        for process in processes:
            process.stdin.close.assert_called_once_with()
            self.assertTrue(process.terminated)

    def test_tunnel_must_reach_this_relay_session(self) -> None:
        process = FakeTunnelProcess()
        clock = Mock(monotonic=Mock(side_effect=[0, 0, 31]))
        executor = RecordingExecutor(SSHExecution(0, "online\n", ""))
        with (
            patch("controller.updates.nodeops.subprocess.Popen", return_value=process),
            patch("controller.updates.nodeops.time", clock),
            raises_code(self, UpdateNodeError, "relay_tunnel_failed") as caught,
        ):
            SSHUpdateNodeOps(executor, {}).open_relay(["spark-a"], RELAY)
        self.assertIn("relay. Another program may hold", caught.exception.message)
        self.assertTrue(process.terminated)

    def test_open_relay_closes_every_tunnel_when_one_fails(self) -> None:
        alive, closed = FakeTunnelProcess(), FakeTunnelProcess(returncode=255)
        executor = RecordingExecutor(SSHExecution(0, f"{RELAY.token}\n", ""))
        with (
            patch(
                "controller.updates.nodeops.subprocess.Popen",
                side_effect=[alive, closed],
            ),
            raises_code(self, UpdateNodeError, "relay_tunnel_failed"),
        ):
            SSHUpdateNodeOps(executor, {}).open_relay(["spark-a", "spark-b"], RELAY)

        self.assertTrue(alive.terminated)


class FakeTunnelProcess:
    def __init__(self, returncode: int | None = None) -> None:
        self.returncode = returncode
        self.terminated = False
        self.stdin = Mock()

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15

    def wait(self, timeout: float | None = None) -> int | None:
        return self.returncode


@unittest.skipUnless(os.access("/bin/bash", os.X_OK), "bash is required")
class HelperGateScriptTests(unittest.TestCase):
    """Run the helper call script under stub ``sha256sum`` and ``sudo``."""

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.sudo_log = self.root / "sudo.log"
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        install_stubs(
            bin_dir,
            {
                "sha256sum": 'printf "%s  %s\\n" "$INSTALLED" "$1"',
                "sudo": 'echo "$*" >> "$SUDO_LOG"\n${ANSWER:-echo STATE=idle}',
                "cat": "echo $BOOT",
                "systemctl": "echo running",
            },
        )
        self.path = f"{bin_dir}:{os.environ['PATH']}"

    def ops(self, installed: str, **environment: str) -> SSHUpdateNodeOps:
        environment |= {
            "PATH": self.path,
            "INSTALLED": installed,
            "SUDO_LOG": str(self.sudo_log),
        }
        return SSHUpdateNodeOps(BashExecutor(environment), {})

    def test_runs_sudo_when_the_installed_hash_matches(self) -> None:
        self.assertEqual("idle", self.ops(SHA).run_status("spark-a").state)
        self.assertEqual(f"-n {HELPER_PATH} status\n", self.sudo_log.read_text())

    def test_a_reboot_request_ends_only_the_boot_it_names(self) -> None:
        accept = "echo REBOOT_SCHEDULED=1"
        self.ops(SHA, BOOT=BOOT_ID[::-1], ANSWER=accept).reboot("spark-a", BOOT_ID)
        self.assertFalse(self.sudo_log.exists())

        for boot in (BOOT_ID, ""):
            with self.subTest(boot=boot):
                self.ops(SHA, BOOT=boot, ANSWER=accept).reboot("spark-a", BOOT_ID)
                self.assertEqual(
                    f"-n {HELPER_PATH} reboot\n", self.sudo_log.read_text()
                )
                self.sudo_log.unlink()

    def test_a_refused_reboot_is_reported_by_a_node_that_stays_up(self) -> None:
        for installed, answer, code in (
            (SHA, "eval /bin/cat >/dev/null; false", "reboot_failed"),
            ("0" * 64, "false", "helper_mismatch"),
        ):
            ops = self.ops(installed, BOOT=BOOT_ID, ANSWER=answer)
            with self.subTest(code), raises_code(self, UpdateNodeError, code):
                ops.reboot("spark-a", BOOT_ID)

    def test_never_runs_sudo_for_another_hash(self) -> None:
        with raises_code(self, UpdateNodeError, "helper_mismatch"):
            self.ops("0" * 64).run_status("spark-a")
        self.assertFalse(self.sudo_log.exists())


class InstallHelperTests(unittest.TestCase):
    def test_stages_then_sends_the_password_only_on_stdin(self) -> None:
        executor = RecordingExecutor(
            SSHExecution(0, "STAGED=1\n", ""),
            SSHExecution(0, f"INSTALLED=1\nSHA256={SHA}\n", ""),
        )
        SSHUpdateNodeOps(executor, {}).install_helper("spark-a", PASSWORD)

        stage, install, cleanup = executor.calls
        self.assertIn(base64.b64encode(helper_bytes()).decode(), stage[1])
        self.assertEqual(("argv", INSTALL_ARGV, f"{PASSWORD}\n"), install)
        self.assertEqual(("script", CLEANUP, None), cleanup)
        for _kind, command, _stdin in executor.calls:
            words = command if isinstance(command, str) else " ".join(command)
            self.assertNotIn(PASSWORD, words)

    def test_failures_map_to_codes_and_still_remove_the_staged_copy(self) -> None:
        staged = SSHExecution(0, "STAGED=1\n", "")
        helper_error = SSHExecution(1, "ERROR=invalid-sudo-user\n", "")
        other_helper = SSHExecution(0, f"INSTALLED=1\nSHA256={'0' * 64}\n", "")
        for code, results in (
            ("helper_stage_failed", [SSHExecution(1, "", "mktemp: failed\n")]),
            ("node_unreachable", [staged, SSHExecutionError("timed out")]),
            ("invalid_sudo_user", [staged, helper_error]),
            ("helper_mismatch", [staged, other_helper]),
        ):
            executor = RecordingExecutor(*results)
            with self.subTest(code), raises_code(self, UpdateNodeError, code):
                SSHUpdateNodeOps(executor, {}).install_helper("spark-a", PASSWORD)
            self.assertEqual(("script", CLEANUP, None), executor.calls[-1])

    def install_error(
        self, *results: SSHExecution, password: str = PASSWORD
    ) -> UpdateNodeError:
        """The error of an install whose SSH calls return ``results``."""
        with self.assertRaises(UpdateNodeError) as caught:
            SSHUpdateNodeOps(RecordingExecutor(*results), {}).install_helper(
                "spark-a", password
            )
        return caught.exception

    def sudo_error(self, output: str, password: str = PASSWORD) -> UpdateNodeError:
        """The error of an install whose sudo call fails with ``output``."""
        return self.install_error(
            SSHExecution(0, "STAGED=1\n", ""),
            SSHExecution(1, "", output),
            password=password,
        )

    def test_a_failed_connection_is_not_blamed_on_the_password(self) -> None:
        staged = SSHExecution(0, "STAGED=1\n", "")
        lost = SSHExecution(255, "", "ssh: connect to host 192.0.2.10 port 22: ...\n")
        for step, results in (("copy", [lost]), ("sudo", [staged, lost])):
            with self.subTest(step):
                error = self.install_error(*results)
                self.assertEqual("node_unreachable", error.code)
                self.assertIn("SSH connection to spark-a failed", error.message)

    def test_sudo_refuses_a_password_or_a_user(self) -> None:
        # What sudo 1.9.15 prints in the C locale.
        for output in (
            "Sorry, try again.\nsudo: no password was provided\n"
            "sudo: 1 incorrect password attempt\n",
            "sudo: 3 incorrect password attempts\n",
            "spark is not in the sudoers file.\n"
            "This incident has been reported to the administrator.\n",
            "spark is not allowed to run sudo on spark-a.\n",
            "Sorry, user spark may not run sudo on spark-a.\n",
            "Sorry, user spark is not allowed to execute '/bin/bash x install' "
            "as root on spark-a.\n",
        ):
            with self.subTest(output):
                error = self.sudo_error(output)
                self.assertEqual("sudo_authentication_failed", error.code)

    def test_a_failure_after_sudo_names_its_own_reason(self) -> None:
        error = self.sudo_error(
            "We trust you have received the usual lecture.\n"
            "cp: error writing '/usr/local/sbin/.x': No space left on device\n"
        )
        self.assertEqual("helper_install_failed", error.code)
        self.assertIn("No space left on device", error.message)
        self.assertEqual(error.message, safe_text(error.message))

    def test_a_rejected_account_is_named_instead_of_the_password(self) -> None:
        unresolved = "sudo: unable to resolve host spark-a: Name or service not known\n"
        expired = (
            "Account or password is expired, reset your password and try again",
            "Current password: \nsudo: no password was provided\n"
            "sudo: unable to change expired password: "
            "Authentication token manipulation error\n",
        )
        for reason, details in (
            ("account validation failure, is your account locked?", ""),
            ("PAM account management error: Permission denied", ""),
            ("PAM authentication error: Critical error - immediate abort", ""),
            expired,
        ):
            with self.subTest(reason):
                error = self.sudo_error(
                    f"{unresolved}sudo: {reason}\n{details}"
                    "sudo: a password is required\n"
                )
                self.assertEqual("helper_install_failed", error.code)
                self.assertTrue(error.message.endswith(f": sudo: {reason}"))

    def test_an_echoed_password_is_not_shown(self) -> None:
        error = self.sudo_error("zsh:1: command not found: hunter2\n", "hunter2")
        self.assertNotIn("hunter2", error.message)
        self.assertIn("command not found", error.message)

    def test_a_failure_without_a_readable_reason_does_not_guess(self) -> None:
        for output in ("", "bash: line 1: x; password=abc123\n"):
            with self.subTest(output):
                error = self.sudo_error(output)
                self.assertEqual("helper_install_failed", error.code)
                self.assertIn("no readable reason", error.message)
                self.assertNotIn("password", error.message)

    def test_rejects_an_unusable_password_before_any_ssh(self) -> None:
        executor = RecordingExecutor()
        for password in ("", "secret\nreboot", "x" * 257, None):
            with self.subTest(password=password), self.assertRaises(ValueError):
                SSHUpdateNodeOps(executor, {}).install_helper("spark-a", password)
        self.assertEqual([], executor.calls)

    def test_installs_through_the_ssh_executor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            key = Path(directory) / "key"
            key.write_text("not-a-real-private-key")
            node = SSHNode("spark-a", "192.0.2.10", "spark", str(key))
            completed = [
                CompletedProcess([], 0, "STAGED=1\n", ""),
                CompletedProcess([], 0, f"INSTALLED=1\nSHA256={SHA}\n", ""),
                CompletedProcess([], 0, "", ""),
            ]
            with patch(
                "controller.transport.ssh.subprocess.run", side_effect=completed
            ):
                SSHUpdateNodeOps(SSHExecutor({"spark-a": node}), {}).install_helper(
                    "spark-a", PASSWORD
                )


@unittest.skipUnless(os.access("/bin/bash", os.X_OK), "bash is required")
class StageScriptTests(unittest.TestCase):
    """Run the staging script in a temporary home with the real tools."""

    def setUp(self) -> None:
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.executor = InstallingExecutor(self.home)

    def test_stages_the_packaged_helper_privately_and_removes_it(self) -> None:
        SSHUpdateNodeOps(self.executor, {}).install_helper("spark-a", PASSWORD)

        self.assertEqual([(helper_bytes(), 0o600)], self.executor.installed)
        self.assertEqual([], [path for path in self.home.rglob("*") if path.is_file()])

    def test_never_runs_sudo_for_a_staged_copy_with_another_hash(self) -> None:
        ops = SSHUpdateNodeOps(self.executor, {}, expected_sha256="0" * 64)
        with raises_code(self, UpdateNodeError, "helper_stage_failed"):
            ops.install_helper("spark-a", PASSWORD)
        self.assertEqual([], self.executor.installed)
        self.assertEqual([], [path for path in self.home.rglob("*") if path.is_file()])


class ProbeScriptTests(unittest.TestCase):
    """The real probe script, run against stub commands, feeds the parser."""

    def facts(self, *extra_jobs: str) -> NodeFacts:
        bin_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        jobs = "\n".join(
            (
                "212 plymouth-quit-wait.service start running",
                "2 multi-user.target start waiting",
                *extra_jobs,
            )
        )
        install_stubs(
            bin_dir,
            {
                "systemctl": f"""case "$*" in
  is-system-running) echo starting ;;
  "--user is-system-running") echo running ;;
  "list-jobs --no-legend") printf '%s\\n' "{jobs}" ;;
esac""",
                "cat": f'[ "${{1%/*}}" = /etc/apt ] || echo {BOOT_ID}',
                "docker": "exit 0",
                "nvidia-smi": "exit 0",
                "ip": "echo '4: eth inet 10.0.0.1/24 brd 10.0.0.255 scope global'",
            },
        )
        executor = BashExecutor({"PATH": f"{bin_dir}:{os.environ['PATH']}"})
        ops = SSHUpdateNodeOps(executor, {"spark-a": ("10.0.0.1",)})
        return ops.facts("spark-a")

    def test_headless_node_waiting_only_on_the_splash_is_booted(self) -> None:
        facts = self.facts()
        self.assertEqual(
            ("starting", 0, "running"),
            (facts.system_state, facts.boot_jobs, facts.user_manager),
        )
        self.assertTrue(facts.booted)

    def test_another_running_boot_job_means_not_booted(self) -> None:
        facts = self.facts("7 docker.service start running")
        self.assertEqual((1, False), (facts.boot_jobs, facts.booted))


class FakeUpdateNodeOpsTests(unittest.TestCase):
    def test_apply_run_then_reboot_changes_the_boot_id(self) -> None:
        ops = FakeUpdateNodeOps(["spark-a"], polls_per_run=2, reboot_polls=1)
        ops.install_helper("spark-a", PASSWORD)
        with relay_tunnels(ops, ["spark-a"], RELAY):
            ops.start_run("spark-a", "apply")
            self.assertEqual("running", ops.run_status("spark-a").state)
            finished = ops.run_status("spark-a")
        self.assertEqual(
            ("succeeded", True), (finished.state, finished.reboot_required)
        )

        previous = ops.facts("spark-a").boot_id
        ops.reboot("spark-a", previous)
        ops.reboot("spark-a", previous)
        self.assertEqual(1, ops.calls.count(("spark-a", "reboot")))
        self.assertFalse(ops.facts("spark-a").reachable)
        facts = ops.facts("spark-a")
        self.assertTrue(facts.booted)
        self.assertNotEqual(previous, facts.boot_id)

    def test_wrong_password_leaves_the_helper_missing(self) -> None:
        ops = FakeUpdateNodeOps(["spark-a"], password=PASSWORD)
        with raises_code(self, UpdateNodeError, "sudo_authentication_failed"):
            ops.install_helper("spark-a", "wrong")
        self.assertEqual("missing", ops.facts("spark-a").helper)

    def test_downloads_need_an_open_relay(self) -> None:
        ops = FakeUpdateNodeOps(["spark-a"], helper="ready")
        with relay_tunnels(ops, ["spark-a"], RELAY):
            ops.check("spark-a")
        for call in (ops.check, lambda node_id: ops.start_run(node_id, "download")):
            with raises_code(self, UpdateNodeError, "relay_unreachable"):
                call("spark-a")


if __name__ == "__main__":
    unittest.main()
