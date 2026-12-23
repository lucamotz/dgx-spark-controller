# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Interpretation of recorded read-only identify probe outputs.

The fixtures mirror what the probe's ``emit`` prints on a DGX OS node: one
``KEY=<base64>`` line per fact. Docker 29 on DGX OS often exposes the GPU only
through CDI, without a registered ``nvidia`` runtime.
"""

from __future__ import annotations

import base64
import json
import shutil
import socket
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from discovery_fakes import FakeRunner, assert_discovery_error, printing_runner
from harness import install_stubs

from controller.discovery.identify import (
    LINK_SCRIPT_TEMPLATE,
    PROBE_SCRIPT,
    SSHTarget,
    check_cluster_links,
    classify_ssh_failure,
    interpret_probe,
    probe_identity,
)

TARGET = SSHTarget(host="192.0.2.10", user="spark", key_path="/tmp/id_ed25519")

RUNC_ONLY = (
    '{"io.containerd.runc.v2":{"path":"runc","status":{"org.opencontainers.runtime-'
    'spec.features":"{}"}},"runc":{"path":"runc"}}'
)
WITH_NVIDIA = (
    '{"io.containerd.runc.v2":{"path":"runc"},"nvidia":{"path":'
    '"nvidia-container-runtime"},"runc":{"path":"runc"}}'
)
CDI_JSON = (
    '[{"Source":"cdi","ID":"nvidia.com/gpu=0"},'
    '{"Source":"cdi","ID":"nvidia.com/gpu=GPU-00000000-1111-2222-3333-444444444444"},'
    '{"Source":"cdi","ID":"nvidia.com/gpu=all"}]'
)
# ``docker info`` text on Docker versions whose template lacks DiscoveredDevices;
# the probe keeps only the ``cdi:`` lines.
CDI_TEXT = (
    "  cdi: nvidia.com/gpu=0\n"
    "  cdi: nvidia.com/gpu=GPU-00000000-1111-2222-3333-444444444444\n"
    "  cdi: nvidia.com/gpu=all"
)
GPU_WARNING = "neither the NVIDIA runtime nor an NVIDIA CDI device"


def probe_output(**overrides: str) -> str:
    """Encode facts exactly like the probe's ``emit`` shell function."""
    facts = {
        "HOSTNAME": "spark-1a2b",
        "OS_PRETTY": "Ubuntu 24.04.3 LTS",
        "ARCH": "aarch64",
        "PRODUCT_NAME": "NVIDIA DGX Spark",
        "GPU": "NVIDIA GB10, 580.95.05",
        "CUDA": "CUDA Version: 13.0",
        "MEM_TOTAL": str(128 * 1024**3),
        "HOME_DIR": "/home/spark",
        "DOCKER_VERSION": "29.1.3",
        "DOCKER_RUNTIMES": RUNC_ONLY,
        "DOCKER_CDI_JSON": "",
        "SYSTEMD_USER": "running",
        "LINGER": "yes",
        **overrides,
    }
    return "".join(
        f"{key}={base64.b64encode(value.encode()).decode()}\n"
        for key, value in facts.items()
    )


def gpu_warnings(identity) -> list[str]:
    return [warning for warning in identity.warnings if GPU_WARNING in warning]


# Docker without a DiscoveredDevices template field, plus inert node tools;
# every other probe command runs locally and only reads.
_PROBE_STUBS = {
    "docker": """case "$1 ${3:-}" in
  "version "*) printf '29.1.3' ;;
  *DiscoveredDevices*) printf null ;;
  "info ") printf 'Server:\\n  cdi: nvidia.com/gpu=all\\n' ;;
esac""",
    # GNU base64 takes -w0; BSD base64 does not.
    "base64": 'if [ "${1:-}" = -w0 ]; then shift; fi\n'
    '/usr/bin/base64 "$@" | tr -d "\\n"',
    "systemctl": "exit 1",
    "loginctl": "exit 1",
    "nvidia-smi": "exit 1",
    "ip": "exit 1",
}


class ProbeCommandTests(unittest.TestCase):
    OPTIONS = ("-o", "StrictHostKeyChecking=yes")

    def test_probe_sends_the_fixed_script_with_key_only_ssh(self) -> None:
        runner = FakeRunner({"ssh": probe_output()})
        identity = probe_identity(
            TARGET, known_hosts_options=self.OPTIONS, runner=runner
        )
        self.assertTrue(identity.ok and identity.is_dgx_spark)
        argv, kwargs = runner.calls[0]
        self.assertEqual(PROBE_SCRIPT, kwargs["input"])
        self.assertIn("BatchMode=yes", argv)
        self.assertIn("StrictHostKeyChecking=yes", argv)
        self.assertEqual(["--", TARGET.host, "bash -s"], argv[-3:])

    def test_probe_accepts_a_login_banner_that_is_not_utf8(self) -> None:
        banner = "Nur für Befugte\n".encode("latin-1")
        identity = probe_identity(
            TARGET,
            known_hosts_options=(),
            runner=printing_runner(probe_output().encode(), banner),
        )
        self.assertTrue(identity.ok and identity.is_dgx_spark)

    def test_ssh_failures_have_stable_codes(self) -> None:
        for answer, code in (
            (FileNotFoundError("ssh"), "ssh_missing"),
            (subprocess.TimeoutExpired("ssh", 25), "unreachable"),
            (255, "ssh_failed"),
            (1, "probe_failed"),
        ):
            with self.subTest(answer=answer):
                identity = probe_identity(
                    TARGET, known_hosts_options=(), runner=FakeRunner({"ssh": answer})
                )
                self.assertEqual((False, code), (identity.ok, identity.error_code))
        for stderr, code in (
            ("WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!", "host_key_changed"),
            ("Host key verification failed.", "host_key_untrusted"),
            ("spark@node: Permission denied (publickey).", "auth_failed"),
            ("ssh: Could not resolve hostname node", "host_unresolvable"),
            ("connect to host node port 22: Connection refused", "ssh_refused"),
            ("connect to host node port 22: No route to host", "unreachable"),
            ("connect to host node port 22: Host is down", "unreachable"),
            ("connect to host node port 22: Network is down", "ssh_failed"),
            ("port 22: Can't assign requested address", "ssh_failed"),
            ("Connection reset by node port 22", "ssh_failed"),
        ):
            with self.subTest(stderr=stderr):
                self.assertEqual(code, classify_ssh_failure(255, stderr)[0])

    def test_cluster_links_are_down_unless_the_node_reports_ok(self) -> None:
        peers = ["10.0.0.1", "10.0.0.2", "10.0.0.3"]
        report = "LINK 10.0.0.1 ok\nLINK 10.0.0.2 failed\nLINK 10.9.9.9 ok\n"
        for answer, first_link in ((report, True), (FileNotFoundError("ssh"), False)):
            with self.subTest(answer=answer):
                links = check_cluster_links(
                    TARGET,
                    peers,
                    known_hosts_options=(),
                    runner=FakeRunner({"ssh": answer}),
                )
                self.assertEqual(dict(zip(peers, (first_link, False, False))), links)


class LinkScriptTests(unittest.TestCase):
    """The real script in a local Bash with a stub ``ping``."""

    def setUp(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.env = {"PATH": f"{directory}:/usr/bin:/bin"}
        # One second per ping: more than 30 in turn would exceed the timeout.
        stub = 'sleep 1; case "${@: -1}" in *.3|*.40) exit 1;; esac'
        install_stubs(Path(directory), {"ping": stub})

    def test_one_session_checks_every_peer(self) -> None:
        peers = [f"10.0.0.{i}" for i in range(1, 41)]
        scripts = []

        def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
            scripts.append(kwargs["input"])
            return subprocess.run(["bash", "-s"], env=self.env, **kwargs)

        links = check_cluster_links(
            TARGET, [peers[0], *peers], known_hosts_options=(), runner=run
        )
        dead = {"10.0.0.3", "10.0.0.40"}
        self.assertEqual({peer: peer not in dead for peer in peers}, links)
        self.assertEqual(1, len(scripts))
        self.assertEqual(1, scripts[0].split().count(peers[0]), "pinged once")

    def test_too_many_peers_are_refused_before_ssh(self) -> None:
        """A faulty node must not make another one start thousands of pings."""
        peers = [f"10.0.{i // 256}.{i % 256}" for i in range(257)]
        runner = FakeRunner({"ssh": ""})
        with assert_discovery_error(self, "too_many_cluster_addresses"):
            check_cluster_links(TARGET, peers, known_hosts_options=(), runner=runner)
        self.assertEqual([], runner.calls)
        links = check_cluster_links(
            TARGET, peers[:256], known_hosts_options=(), runner=runner
        )
        self.assertEqual((256, 1), (len(links), len(runner.calls)))

    def test_each_result_is_one_write(self) -> None:
        """So results that are ready at the same time cannot mix within a line."""
        peers = [f"10.0.0.{i}" for i in range(1, 9)]
        # A datagram socket keeps the data of separate writes apart.
        reader, writer = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        with reader, writer:
            subprocess.run(
                ["bash", "-s"],
                input=LINK_SCRIPT_TEMPLATE.format(peers=" ".join(peers)).encode(),
                stdout=writer,
                env=self.env,
                check=True,
            )
            reader.settimeout(5)
            writes = {reader.recv(1024).decode() for _ in peers}
        self.assertEqual(
            {f"LINK {p} {'failed' if p == '10.0.0.3' else 'ok'}\n" for p in peers},
            writes,
        )


class GPUContainerSupportTests(unittest.TestCase):
    def test_container_support_comes_from_the_runtime_or_a_cdi_gpu_device(
        self,
    ) -> None:
        bad_json_list = '[{"Source":"cdi","ID":"nvidia.com/gpu=all; rm"}]'
        for name, overrides, support in (
            (
                "nvidia runtime",
                {"DOCKER_RUNTIMES": WITH_NVIDIA, "DOCKER_CDI_JSON": "null"},
                "runtime",
            ),
            ("CDI JSON", {"DOCKER_CDI_JSON": CDI_JSON}, "cdi"),
            ("CDI docker info text", {"DOCKER_CDI_TEXT": CDI_TEXT}, "cdi"),
            ("no CDI JSON", {"DOCKER_CDI_JSON": ""}, None),
            ("null CDI JSON", {"DOCKER_CDI_JSON": "null"}, None),
            ("empty CDI list", {"DOCKER_CDI_JSON": "[]"}, None),
            (
                "other vendor's CDI device",
                {"DOCKER_CDI_JSON": '[{"Source":"cdi","ID":"vendor/x=0"}]'},
                None,
            ),
            (
                "invalid JSON entry wins over text",
                {"DOCKER_CDI_JSON": bad_json_list, "DOCKER_CDI_TEXT": CDI_TEXT},
                None,
            ),
        ):
            with self.subTest(name):
                identity = interpret_probe(TARGET, probe_output(**overrides))
                self.assertEqual(support, identity.gpu_container_support)
                self.assertEqual(int(support is None), len(gpu_warnings(identity)))

    def test_memory_size_is_a_number_as_awk_prints_it_or_unknown(self) -> None:
        for text, size in (("1.28e+11", 128 * 10**9), ("\u00b2", None)):
            with self.subTest(text):
                identity = interpret_probe(TARGET, probe_output(MEM_TOTAL=text))
                self.assertEqual(size, identity.memory_total_bytes)

    def test_broken_ip_output_has_no_address(self) -> None:
        for addr_info, addresses in (
            ([{"local": "192.0.2.4", "prefixlen": 24}], ("192.0.2.4",)),
            ([{"local": True, "prefixlen": 24}], ()),
            ([{"local": False, "prefixlen": 24}], ()),
            ([{"local": 4, "prefixlen": 24}], ()),
            (True, ()),
            (5, ()),
        ):
            with self.subTest(addr_info=addr_info):
                row = {"ifname": "enp1s0f0np0", "addr_info": addr_info}
                output = probe_output(
                    IP_JSON=json.dumps([row]),
                    NET_DRIVERS="enp1s0f0np0 mlx5_core 200000",
                )
                identity = interpret_probe(TARGET, output)
                self.assertEqual(addresses, identity.cluster_addresses)

    def test_output_that_python_cannot_read_counts_as_missing(self) -> None:
        digits = "9" * 5_000
        for field, value in (
            *(
                (field, value)
                for field in ("DOCKER_RUNTIMES", "DOCKER_CDI_JSON", "IP_JSON")
                for value in (f"[{digits}]", "[" * 100_000)
            ),
            ("MEM_TOTAL", digits),
            ("DISK_FREE", digits),
            ("NET_DRIVERS", f"enp1s0f0np0 mlx5_core {digits}"),
        ):
            with self.subTest(field, value=value[:30]):
                self.assertEqual(
                    interpret_probe(TARGET, probe_output(**{field: ""})),
                    interpret_probe(TARGET, probe_output(**{field: value})),
                )

    def test_no_docker_reports_only_the_docker_warning(self) -> None:
        identity = interpret_probe(
            TARGET, probe_output(DOCKER_VERSION="", DOCKER_RUNTIMES="")
        )
        self.assertIsNone(identity.gpu_container_support)
        self.assertEqual([], gpu_warnings(identity))
        self.assertTrue(any("Docker is not usable" in w for w in identity.warnings))

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_probe_falls_back_to_docker_info_text_without_a_cdi_list(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bin_dir = Path(directory)
            install_stubs(bin_dir, _PROBE_STUBS)
            completed = subprocess.run(
                ["bash", "-s"],
                input=PROBE_SCRIPT,
                capture_output=True,
                text=True,
                env={"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": directory},
                check=False,
            )
        identity = interpret_probe(TARGET, completed.stdout)
        self.assertEqual("cdi", identity.gpu_container_support, completed.stderr)


if __name__ == "__main__":
    unittest.main()
