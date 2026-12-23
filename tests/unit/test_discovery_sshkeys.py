# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Tests for SSH client-key discovery, validation, and generation.

Every test uses a temporary HOME; ``~/.ssh`` of the real user is never touched.
"Private keys" here are placeholder text, never real key material.
"""

import hashlib
import os
import shlex
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from discovery_fakes import ED25519, assert_discovery_error

from controller.discovery import sshkeys
from controller.discovery.identify import NodeIdentity
from controller.discovery.setup import FakeDiscoveryBackend, SetupService
from controller.discovery.sshkeys import (
    KeyCandidate,
    copy_id_command,
    find_key_candidates,
    generate_key,
    nvidia_sync_key_paths,
    public_key_text,
    validate_username,
)
from controller.paths import AppPaths

PUBLIC_LINE = f"ssh-ed25519 {ED25519} operator@laptop"
PLACEHOLDER = "placeholder, not a private key\n"
SYNC_SUFFIX = Path("NVIDIA", "Sync", "config", "nvsync.key")


def write(path: Path, text: str, mode: int = 0o600) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    os.chmod(path, mode)
    return path


class TempHomeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.outside = root / "outside"
        self.home = root / "home"
        self.ssh = self.home / ".ssh"
        self.ssh.mkdir(mode=0o700, parents=True)


class NvidiaSyncPathTests(TempHomeTestCase):
    def test_macos(self) -> None:
        self.assertEqual(
            nvidia_sync_key_paths(home=self.home, platform="darwin", env={}),
            [self.home / "Library" / "Application Support" / SYNC_SUFFIX],
        )

    def test_linux_candidates(self) -> None:
        xdg_config = self.outside / "cfg"
        xdg_data = self.outside / "data"
        self.assertEqual(
            nvidia_sync_key_paths(
                home=self.home,
                platform="linux",
                env={
                    "XDG_CONFIG_HOME": str(xdg_config),
                    "XDG_DATA_HOME": str(xdg_data),
                },
            ),
            [
                xdg_config / SYNC_SUFFIX,
                self.home / ".config" / SYNC_SUFFIX,
                xdg_data / SYNC_SUFFIX,
                self.home / ".local" / "share" / SYNC_SUFFIX,
            ],
        )

    def test_linux_ignores_relative_or_duplicate_xdg(self) -> None:
        self.assertEqual(
            nvidia_sync_key_paths(
                home=self.home,
                platform="linux",
                env={
                    "XDG_CONFIG_HOME": "relative",
                    "XDG_DATA_HOME": str(self.home / ".local/share"),
                },
            ),
            [
                self.home / ".config" / SYNC_SUFFIX,
                self.home / ".local" / "share" / SYNC_SUFFIX,
            ],
        )


class FindKeyCandidatesTests(TempHomeTestCase):
    def populate(self) -> None:
        write(self.home / "Library" / "Application Support" / SYNC_SUFFIX, PLACEHOLDER)
        # Mode 0000: reading the private key would fail.
        write(self.ssh / "id_ed25519", PLACEHOLDER, 0o000)
        write(self.ssh / "id_ed25519.pub", PUBLIC_LINE + "\n", 0o644)
        write(self.ssh / "work", PLACEHOLDER)
        write(self.ssh / "work.pub", "garbage-type!! AAAA\n", 0o644)
        write(self.ssh / "id_rsa", PLACEHOLDER)
        write(self.ssh / "orphan.pub", PUBLIC_LINE, 0o644)
        for name in ("known_hosts", "known_hosts.old", "config", "authorized_keys"):
            write(self.ssh / name, "x", 0o644)
            write(self.ssh / f"{name}.pub", "x", 0o644)
        (self.ssh / "subdir").mkdir()
        write(self.ssh / "subdir.pub", "x", 0o644)
        outside_key = write(self.outside / "escaped", PLACEHOLDER)
        (self.ssh / "escaped").symlink_to(outside_key)
        write(self.ssh / "escaped.pub", PUBLIC_LINE, 0o644)
        inside_key = write(self.home / "keys" / "real", PLACEHOLDER)
        (self.ssh / "linked").symlink_to(inside_key)
        write(self.ssh / "linked.pub", PUBLIC_LINE, 0o644)
        (self.ssh / "dangling").symlink_to(self.home / "missing")
        write(self.ssh / "dangling.pub", PUBLIC_LINE, 0o644)

    def test_order_filters_and_fields(self) -> None:
        """NVIDIA Sync first, then ~/.ssh pairs by name, then the controller key."""
        self.populate()
        controller_dir = self.home / "controller-ssh"
        write(controller_dir / "id_ed25519", PLACEHOLDER)
        candidates = find_key_candidates(
            home=self.home, platform="darwin", env={}, controller_key_dir=controller_dir
        )
        self.assertEqual(
            [(c.display_path, c.source) for c in candidates],
            [
                (
                    "~/Library/Application Support/NVIDIA/Sync/config/nvsync.key",
                    "nvidia-sync",
                ),
                ("~/.ssh/id_ed25519", "ssh-dir"),
                ("~/.ssh/linked", "ssh-dir"),
                ("~/.ssh/work", "ssh-dir"),
                ("~/controller-ssh/id_ed25519", "controller"),
            ],
        )
        sync, ed25519, linked, work, controller = candidates
        self.assertFalse(sync.has_public_key)
        self.assertIsNone(sync.key_type)
        self.assertEqual(ed25519.key_type, "ssh-ed25519")
        self.assertTrue(ed25519.has_public_key)
        self.assertEqual(ed25519.path, str(self.ssh / "id_ed25519"))
        resolved = str((self.ssh / "id_ed25519").resolve())
        self.assertEqual(ed25519.id, hashlib.sha256(resolved.encode()).hexdigest()[:12])
        self.assertEqual(linked.key_type, "ssh-ed25519")
        self.assertIsNone(work.key_type)
        self.assertTrue(work.has_public_key)
        self.assertFalse(controller.has_public_key)
        self.assertEqual(len({c.id for c in candidates}), len(candidates))

    def test_deduplicates_by_resolved_path(self) -> None:
        """A controller dir equal to ~/.ssh does not list a key twice."""
        write(self.ssh / "id_ed25519", PLACEHOLDER)
        write(self.ssh / "id_ed25519.pub", PUBLIC_LINE, 0o644)
        candidates = find_key_candidates(
            home=self.home, platform="linux", env={}, controller_key_dir=self.ssh
        )
        self.assertEqual([c.source for c in candidates], ["ssh-dir"])

    def test_missing_ssh_dir_and_serialization(self) -> None:
        shutil.rmtree(self.ssh)
        self.assertEqual(
            find_key_candidates(home=self.home, platform="linux", env={}), []
        )
        candidate = KeyCandidate(
            "abc", "/h/.ssh/k", "~/.ssh/k", "ssh-dir", True, "ssh-ed25519"
        )
        self.assertEqual(
            candidate.to_dict(),
            {
                "id": "abc",
                "path": "/h/.ssh/k",
                "display_path": "~/.ssh/k",
                "source": "ssh-dir",
                "has_public_key": True,
                "key_type": "ssh-ed25519",
            },
        )


class FakeKeygen:
    """Imitate ``ssh-keygen`` by writing placeholder files."""

    def __init__(
        self,
        *,
        mode: int = 0o600,
        write_public: bool = True,
        write_private: bool = True,
        returncode: int = 0,
        error: BaseException | None = None,
    ) -> None:
        self.mode = mode
        self.write_public = write_public
        self.write_private = write_private
        self.returncode = returncode
        self.error = error
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(
        self, argv: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append((argv, kwargs))
        if self.error is not None:
            raise self.error
        path = Path(argv[argv.index("-f") + 1])
        if self.write_private:
            write(path, PLACEHOLDER, self.mode)
        if self.write_public:
            write(Path(f"{path}.pub"), PUBLIC_LINE + "\n", 0o644)
        return subprocess.CompletedProcess(argv, self.returncode, "", "")


class GenerateKeyTests(TempHomeTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.directory = self.home / "Library" / "Application Support" / "Ctl" / "ssh"

    def test_success(self) -> None:
        runner = FakeKeygen()
        candidate = generate_key(self.directory, runner=runner, home=self.home)
        private = self.directory / "id_ed25519"
        argv, kwargs = runner.calls[0]
        self.assertEqual(
            argv,
            [
                "ssh-keygen",
                "-q",
                "-t",
                "ed25519",
                "-N",
                "",
                "-C",
                "dgx-spark-controller",
                "-f",
                str(private),
            ],
        )
        self.assertIs(kwargs["stdin"], subprocess.DEVNULL)
        self.assertEqual(kwargs["timeout"], 30)
        self.assertEqual(stat.S_IMODE(self.directory.stat().st_mode), 0o700)
        self.assertEqual(candidate.source, "controller")
        self.assertEqual(candidate.path, str(private))
        self.assertEqual(
            candidate.display_path, "~/Library/Application Support/Ctl/ssh/id_ed25519"
        )
        self.assertEqual(candidate.key_type, "ssh-ed25519")
        self.assertTrue(candidate.has_public_key)

    def test_never_overwrites(self) -> None:
        for existing in ("id_ed25519", "id_ed25519.pub"):
            with self.subTest(existing=existing):
                shutil.rmtree(self.directory, ignore_errors=True)
                write(self.directory / existing, "keep me")
                runner = FakeKeygen()
                with assert_discovery_error(self, "ssh_key_exists"):
                    generate_key(self.directory, runner=runner)
                self.assertEqual(runner.calls, [])
                self.assertEqual((self.directory / existing).read_text(), "keep me")

    def test_failures(self) -> None:
        for outcome, code in (
            ({"error": FileNotFoundError("x")}, "ssh_key_generation_failed"),
            ({"error": subprocess.TimeoutExpired("x", 1)}, "ssh_key_generation_failed"),
            ({"returncode": 1}, "ssh_key_generation_failed"),
            ({"write_private": False}, "ssh_key_generation_failed"),
            ({"write_public": False}, "ssh_key_generation_failed"),
            ({"mode": 0o644}, "ssh_key_permissions"),
        ):
            shutil.rmtree(self.directory, ignore_errors=True)
            with self.subTest(outcome=outcome), assert_discovery_error(self, code):
                generate_key(self.directory, runner=FakeKeygen(**outcome))

    def test_invalid_directories(self) -> None:
        runner = FakeKeygen()
        for directory in (Path("relative/dir"), write(self.home / "file", "x")):
            with (
                self.subTest(directory=directory),
                assert_discovery_error(self, "invalid_ssh_key_path"),
            ):
                generate_key(directory, runner=runner)
        self.assertEqual(runner.calls, [])

    @unittest.skipUnless(shutil.which("ssh-keygen"), "OpenSSH ssh-keygen not installed")
    def test_real_ssh_keygen_in_temporary_directory(self) -> None:
        candidate = generate_key(self.directory, home=self.home)
        private = self.directory / "id_ed25519"
        self.assertEqual(stat.S_IMODE(private.stat().st_mode), 0o600)
        self.assertEqual(candidate.key_type, "ssh-ed25519")
        line = public_key_text(private)
        self.assertTrue(line.startswith("ssh-ed25519 "))
        self.assertTrue(line.endswith(" dgx-spark-controller"))
        with assert_discovery_error(self, "ssh_key_exists"):
            generate_key(self.directory, home=self.home)


class PublicKeyTextTests(TempHomeTestCase):
    def test_valid_lines(self) -> None:
        key = self.ssh / "id_ed25519"
        for text in (
            PUBLIC_LINE + "\n",
            f"ssh-ed25519 {ED25519}",
            f"  {PUBLIC_LINE}  \n",
        ):
            with self.subTest(text=text):
                write(Path(f"{key}.pub"), text, 0o644)
                self.assertEqual(public_key_text(key), text.strip())

    def test_missing(self) -> None:
        """No .pub file, or a directory, is ``public_key_missing``."""
        key = self.ssh / "id_ed25519"
        with assert_discovery_error(self, "public_key_missing"):
            public_key_text(key)
        Path(f"{key}.pub").mkdir()
        with assert_discovery_error(self, "public_key_missing"):
            public_key_text(key)

    def test_invalid_content(self) -> None:
        key = self.ssh / "id_ed25519"
        for content in (
            b"",
            b"garbage",
            f"{PUBLIC_LINE}\n{PUBLIC_LINE}\n".encode(),
            b"ssh-ed25519 !!!notbase64",
            f"ssh-rsa {ED25519}".encode(),
            f"ssh-ed25519 {ED25519} bad\x01comment".encode(),
            b"ssh-ed25519 " + ED25519.encode() + b" \xff\xfe",
            b"ssh-ed25519 " + b"A" * 20000,
        ):
            Path(f"{key}.pub").write_bytes(content)
            with (
                self.subTest(content=content[:30]),
                assert_discovery_error(self, "public_key_invalid"),
            ):
                public_key_text(key)


class CopyIdAndUserTests(unittest.TestCase):
    def test_copy_id_command(self) -> None:
        key = Path("/Users/operator/Library/Application Support/Ctl/ssh/id_ed25519")
        command = copy_id_command("operator", "Spark-1A2B.local", key)
        self.assertEqual(
            command,
            "ssh-copy-id -i "
            "'/Users/operator/Library/Application Support/Ctl/ssh/id_ed25519.pub' "
            "operator@spark-1a2b.local",
        )
        self.assertEqual(
            shlex.split(copy_id_command("svc_1", "192.168.1.20", key, port=2222)),
            ["ssh-copy-id", "-i", f"{key}.pub", "-p", "2222", "svc_1@192.168.1.20"],
        )

    def test_rejected_key_gets_a_copy_id_command_for_the_probed_port(self) -> None:
        key = KeyCandidate(
            "0123456789ab", "/home/u/.ssh/id_ed25519", "~/.ssh/id_ed25519", "", True, ""
        )

        class RejectingBackend(FakeDiscoveryBackend):
            def identify(self, target, *, known_hosts_options):
                return NodeIdentity.failed(target, "auth_failed", "rejected")

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(sshkeys, "find_key_candidates", return_value=[key]),
        ):
            root = Path(directory)
            setup = SetupService(
                paths=AppPaths(root / "config", root / "data", root / "logs"),
                backend=RejectingBackend(),
            )
            result = setup.identify(
                {"host": "192.168.1.20", "port": 2222, "user": "u", "key_id": key.id}
            )
        self.assertEqual(
            shlex.split(result["copy_id_command"]),
            ["ssh-copy-id", "-i", f"{key.path}.pub", "-p", "2222", "u@192.168.1.20"],
        )

    def test_copy_id_validation(self) -> None:
        key = Path("/home/u/.ssh/id_ed25519")
        for args, kwargs, code in (
            (("Root", "spark"), {}, "invalid_ssh_user"),
            (("operator", "-oProxyCommand=x"), {}, "invalid_host"),
            (("operator", "spark; rm -rf ~"), {}, "invalid_host"),
            (("operator", "spark"), {"port": 0}, "invalid_port"),
            (("operator", "spark"), {"port": True}, "invalid_port"),
        ):
            with (
                self.subTest(args=args, kwargs=kwargs),
                assert_discovery_error(self, code),
            ):
                copy_id_command(*args, key, **kwargs)

    def test_validate_username(self) -> None:
        for name in ("operator", "_svc", "a-b_c1", "a" * 32):
            with self.subTest(name=name):
                self.assertEqual(validate_username(name), name)
        for bad in (
            "",
            "Operator",
            "1abc",
            "-x",
            "a" * 33,
            "root$",
            "a b",
            "a@b",
            "operator\n",
            None,
        ):
            with (
                self.subTest(bad=bad),
                assert_discovery_error(self, "invalid_ssh_user"),
            ):
                validate_username(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
