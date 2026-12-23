# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

import os
import shlex
import tempfile
import time
import traceback
import unittest
from pathlib import Path
from subprocess import CompletedProcess, TimeoutExpired
from unittest.mock import patch

from harness import install_stubs

from controller.resources import safe_text
from controller.transport.ssh import (
    SSHExecution,
    SSHExecutionError,
    SSHExecutor,
    SSHNode,
)


class SSHTransportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.key = self.root / "spark key"
        self.key.write_text("not-a-real-private-key")

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def executor(self, *node_ids: str) -> SSHExecutor:
        return SSHExecutor(
            {
                node_id: SSHNode(node_id, "192.0.2.10", "operator", str(self.key), 7)
                for node_id in node_ids or ("spark-1",)
            }
        )

    def test_command_is_argument_array_and_remote_script_is_stdin(self) -> None:
        executor = self.executor()
        with patch(
            "controller.transport.ssh.subprocess.run",
            return_value=CompletedProcess([], 0, "ready\n", ""),
        ) as run:
            result = executor.run_script(
                "spark-1", "printf '%s\\n' ready\n", timeout_seconds=5, check=True
            )
        self.assertTrue(result.ok)
        command = run.call_args.args[0]
        self.assertEqual(command[-2:], ["operator@192.0.2.10", "bash -s"])
        self.assertEqual(command[command.index("-i") + 1], str(self.key))
        self.assertEqual(run.call_args.kwargs["input"], "printf '%s\\n' ready\n")

    def test_unknown_node_and_missing_key_fail_before_subprocess(self) -> None:
        executor = self.executor()
        self.key.unlink()
        with patch("controller.transport.ssh.subprocess.run") as run:
            with self.assertRaisesRegex(SSHExecutionError, "unknown configured node"):
                executor.run_script("spark-2", "true\n", timeout_seconds=1)
            with self.assertRaisesRegex(
                SSHExecutionError, "key file for node .* was not found"
            ):
                executor.run_script("spark-1", "true\n", timeout_seconds=1)
        run.assert_not_called()

    def test_remote_failure_is_actionable_when_checking(self) -> None:
        with (
            patch(
                "controller.transport.ssh.subprocess.run",
                return_value=CompletedProcess([], 23, "", "script hash mismatch\n"),
            ),
            self.assertRaisesRegex(SSHExecutionError, "script hash mismatch"),
        ):
            self.executor().run_script(
                "spark-1", "false\n", timeout_seconds=5, check=True
            )

    def _failed_script(self, returncode: int, stdout: str, stderr: str) -> SSHExecution:
        completed = CompletedProcess([], returncode, stdout, stderr)
        with patch("controller.transport.ssh.subprocess.run", return_value=completed):
            return self.executor().run_script("spark-1", "x", timeout_seconds=5)

    def test_a_connection_never_made_names_the_node_and_the_reason(self) -> None:
        refused = "SSH is not accepting connections on this host and port."
        silent = "The node did not answer on the network."
        own = "The controller host's own network is down or has no usable address."
        connect = "ssh: connect to host 192.0.2.10 port 22:"
        for stderr, reason in (
            (f"{connect} Connection refused", refused),
            (f"{connect} Operation timed out", silent),
            (f"{connect} Network is down", own),
            (f"{connect} Can't assign requested address", own),
            (
                "ssh: Could not resolve hostname 192.0.2.10: Name not known",
                "The host name could not be resolved.",
            ),
            (
                "Connection timed out during banner exchange\r\n"
                "Connection to 192.0.2.10 port 22 timed out",
                silent,
            ),
            (
                "kex_exchange_identification: read: Connection reset by peer\r\n"
                "Connection reset by 192.0.2.10 port 22",
                "The node closed the SSH connection.",
            ),
            (
                "Authorized use only. Permission denied to others.\r\n"
                "operator@192.0.2.10: Permission denied (publickey).",
                "The node rejected this SSH key. Authorise the key on the node first.",
            ),
            (
                "No ED25519 host key is known for [192.0.2.10]:2222 and you have "
                "requested strict checking.\r\nHost key verification failed.",
                "The node's SSH host key has not been confirmed yet.",
            ),
        ):
            with self.subTest(stderr):
                message = f"the SSH connection to node spark-1 failed: {reason}"
                result = self._failed_script(255, "", stderr + "\r\n")
                self.assertEqual((255, message), (result.returncode, result.detail))
                self.assertEqual(message, safe_text(message))

    def test_a_failed_connection_is_not_blamed_on_the_script(self) -> None:
        stderr = "ssh: connect to host 192.0.2.10 port 22: Connection refused\r\n"
        failed = CompletedProcess([], 255, "", stderr)
        with (
            patch("controller.transport.ssh.subprocess.run", return_value=failed),
            self.assertRaisesRegex(
                SSHExecutionError, "^the SSH connection to node spark-1 failed: SSH is"
            ),
        ):
            self.executor().run_script("spark-1", "x", timeout_seconds=5, check=True)

    def test_every_other_failure_keeps_its_own_text(self) -> None:
        refused = "ssh: connect to host 192.0.2.10 port 22: Connection refused"
        inner = "ssh: connect to host 192.0.2.101 port 22: Connection refused"
        for returncode, stdout, stderr in (
            (1, "", refused),
            (255, "step 1 done", refused),
            # A script can end with a failed ssh to another node.
            (255, "", inner),
            (255, "", "operator@node-2: Permission denied (publickey)."),
            (
                255,
                "",
                "curl: (7) connect to 192.0.2.10 port 8888 failed: Connection refused\n"
                f"{inner}",
            ),
            (
                255,
                "",
                "sudo: unable to resolve host 192.0.2.10: Name or service not known\n"
                f"{inner}",
            ),
            # The connection was lost while the script ran.
            (255, "", "Read from remote host 192.0.2.10: Operation timed out"),
            (255, "", "Connection to 192.0.2.10 closed by remote host."),
            (255, "", "Timeout, server 192.0.2.10 not responding."),
        ):
            with self.subTest(returncode=returncode, stderr=stderr):
                result = self._failed_script(returncode, stdout, stderr)
                self.assertEqual(
                    (returncode, stderr), (result.returncode, result.detail)
                )

    def test_a_changed_host_key_keeps_the_warning_of_openssh(self) -> None:
        warning = (
            "@    WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!     @\r\n"
            "SHA256:0123456789abcdef.\r\n"
            "Host key for 192.0.2.10 has changed and you have requested strict "
            "checking.\r\nHost key verification failed."
        )
        for stderr in (
            warning,
            f"{warning}\r\noperator@192.0.2.10: Permission denied (publickey).",
        ):
            with self.subTest(stderr):
                self.assertEqual(stderr, self._failed_script(255, "", stderr).detail)

    def test_reverse_tunnel_binds_node_loopback_and_ends_with_stdin(self) -> None:
        executor = self.executor()
        self.assertEqual(
            (
                *executor.command_for("spark-1")[:-2],
                "-o",
                "ExitOnForwardFailure=yes",
                "-o",
                "ControlMaster=no",
                "-o",
                "ControlPath=none",
                "-R",
                "127.0.0.1:18877:127.0.0.1:45678",
                "operator@192.0.2.10",
                "cat >/dev/null",
            ),
            executor.reverse_tunnel_command("spark-1", 18877, 45678),
        )

    def test_every_command_uses_a_port_other_than_22(self) -> None:
        def executor(port: int) -> SSHExecutor:
            node = SSHNode("spark-1", "192.0.2.10", "operator", "/key", port=port)
            return SSHExecutor({"spark-1": node})

        for command in (
            lambda ssh: ssh.command_for("spark-1"),
            lambda ssh: ssh.reverse_tunnel_command("spark-1", 18877, 45678),
        ):
            default, custom = command(executor(22)), command(executor(2222))
            self.assertNotIn("-p", default)
            before_key = default.index("-i")
            self.assertEqual(
                (*default[:before_key], "-p", "2222", *default[before_key:]), custom
            )

    def test_reverse_tunnel_rejects_out_of_range_ports(self) -> None:
        executor = self.executor()
        for remote, local in (
            (1023, 45678),
            (65536, 45678),
            (18877, 0),
            (18877, 65536),
        ):
            with (
                self.subTest(remote=remote, local=local),
                self.assertRaises(ValueError),
            ):
                executor.reverse_tunnel_command("spark-1", remote, local)

    def test_run_argv_quotes_each_word_and_sends_stdin_on_the_pipe(self) -> None:
        argv = ("sudo", "-S", "--", "/bin/echo", "a b; reboot", "$(id)")
        with patch(
            "controller.transport.ssh.subprocess.run",
            return_value=CompletedProcess([], 0, "ok\n", ""),
        ) as run:
            result = self.executor().run_argv(
                "spark-1", argv, stdin="hunter2\n", timeout_seconds=5
            )
        self.assertTrue(result.ok)
        command = run.call_args.args[0]
        self.assertEqual(["operator@192.0.2.10", shlex.join(argv)], command[-2:])
        self.assertEqual(list(argv), shlex.split(command[-1]))
        self.assertEqual("hunter2\n", run.call_args.kwargs["input"])
        self.assertNotIn("hunter2", " ".join(command))

    def test_run_argv_rejects_missing_and_unsafe_words_before_ssh(self) -> None:
        executor = self.executor()
        with patch("controller.transport.ssh.subprocess.run") as run:
            for argv in ((), ("sudo", "true\nreboot"), ("sudo", "true\0")):
                with self.subTest(argv=argv), self.assertRaises(ValueError):
                    executor.run_argv("spark-1", argv, stdin="", timeout_seconds=5)
        run.assert_not_called()

    def test_run_argv_timeout_does_not_reveal_stdin(self) -> None:
        def time_out(command: list[str], **kwargs: object) -> None:
            raise TimeoutExpired(command, 5)

        with (
            patch("controller.transport.ssh.subprocess.run", side_effect=time_out),
            self.assertRaises(SSHExecutionError) as caught,
        ):
            self.executor().run_argv(
                "spark-1", ("sudo", "-S", "true"), stdin="hunter2\n", timeout_seconds=5
            )
        rendered = "".join(traceback.format_exception(caught.exception))
        self.assertIn("TimeoutExpired", rendered)
        self.assertNotIn("hunter2", rendered)

    def test_output_that_is_not_utf8_is_replaced_and_input_is_not(self) -> None:
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        # Run the remote command locally, as the node's login shell would.
        install_stubs(bin_dir, {"ssh": 'exec bash -c "${@: -1}"'})
        latin1 = r"printf 'f\374r\r\nOK=\303\274\205\n'; printf 'f\374r\n' >&2"
        executor = self.executor()
        with patch.dict("os.environ", {"PATH": f"{bin_dir}:{os.environ['PATH']}"}):
            for result in (
                executor.run_script("spark-1", latin1, timeout_seconds=10),
                executor.run_argv(
                    "spark-1", ("bash", "-c", latin1), stdin="", timeout_seconds=10
                ),
            ):
                self.assertTrue(result.ok)
                self.assertEqual("f\ufffdr\nOK=ü\ufffd\n", result.stdout)
                self.assertEqual("f\ufffdr\n", result.stderr)
            with self.assertRaises(UnicodeEncodeError):
                executor.run_argv(
                    "spark-1", ("cat",), stdin="hunter\ud800", timeout_seconds=10
                )

    def test_pipeline_streams_between_nodes_and_stops_on_request(self) -> None:
        executor = self.executor("head", "worker")
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        # Run the remote command locally, as the node's login shell would.
        (bin_dir / "ssh").write_text('#!/usr/bin/env bash\nexec bash -c "${@: -1}"\n')
        (bin_dir / "ssh").chmod(0o755)
        received = self.root / "received"
        save = f"cat > {shlex.quote(str(received))}"
        # Reads everything first, so that SIGPIPE cannot stop the stage before it.
        fail = "cat > /dev/null; exit 4"
        with patch.dict("os.environ", {"PATH": f"{bin_dir}:{os.environ['PATH']}"}):
            for stages, data, expected in (
                ((("head", "tr a-z A-Z"), ("worker", save)), b"image", (0, "IMAGE")),
                ((("head", "exit 3"), ("worker", save)), b"", (3, "")),
                ((("head", "cat"), ("worker", fail)), b"image", (4, "")),
                ((("head", "cat; exit 3"), ("worker", fail)), b"image", (3, "")),
                ((("head", save),), b"context", (0, "context")),
            ):
                received.write_text("")
                with self.subTest(stages=stages):
                    result = executor.pipeline(
                        stages, data=data, timeout_seconds=10, stop=lambda: False
                    )
                    self.assertEqual(
                        expected, (result.returncode, received.read_text())
                    )
            started = time.monotonic()
            with self.assertRaisesRegex(SSHExecutionError, "stopped"):
                executor.pipeline(
                    [("head", "sleep 30"), ("worker", "cat")],
                    data=b"",
                    timeout_seconds=60,
                    stop=lambda: time.monotonic() - started > 0.5,
                )
            self.assertLess(time.monotonic() - started, 5)


if __name__ == "__main__":
    unittest.main()
