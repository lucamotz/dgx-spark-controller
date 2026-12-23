# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Contract tests that run the pinned recipe template scripts."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from recipe_fakes import (
    DIGEST,
    IMAGE_ID,
    NODES,
    expert_draft,
    facts,
    make_draft,
    run_template,
    stub_bin,
)

from controller.domain import ModelProfile
from controller.recipes.nodeops import parse_status
from controller.recipes.render import render_recipe
from controller.recipes.spec import RecipePlacement
from controller.transport.vllm_identity import command_has_exact_tokens


@unittest.skipUnless(shutil.which("bash"), "bash is required")
class StartScriptContractTests(unittest.TestCase):
    """Run the pinned start.sh against a stub docker to pin its exact command."""

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        (self.root / "models" / "Qwen--Qwen3-8B-b968826d").mkdir(parents=True)
        (self.root / "models" / "Qwen--Qwen3-8B-b968826d" / "config.json").write_text(
            "{}"
        )
        self.bin_dir = stub_bin(
            self.root,
            "docker",
            'case "$1" in\n'
            "  container) exit 1 ;;\n"
            f"  image) echo {IMAGE_ID} ;;\n"
            '  run) printf "%s\\n" "$@" > "$DOCKER_LOG" ;;\n'
            "esac\n",
        )
        stub_bin(
            self.root,
            "ip",
            "echo '3: enp1s0f0np0    inet 198.51.100.1/24 brd 198.51.100.255'\n"
            "echo '4: enp1s0f1np1    inet 198.51.100.2/24 brd 198.51.100.255'\n",
        )

    def tearDown(self) -> None:
        self.directory.cleanup()

    def _run(self, values: dict[str, str]) -> subprocess.CompletedProcess[str]:
        env_file = self.root / "recipe.env"
        env_file.write_text(
            "".join(f"{key}={value}\n" for key, value in values.items())
        )
        return run_template(
            self.root,
            "start.sh",
            self.bin_dir,
            ENV_FILE=str(env_file),
            DOCKER_LOG=str(self.root / "docker.log"),
        )

    def _single_node_values(self) -> tuple[dict[str, str], ModelProfile]:
        draft = make_draft(
            placement=RecipePlacement(node_ids=("spark-a",), head_node_id="spark-a")
        )
        rendered = render_recipe(
            draft, NODES, {"spark-a": facts("spark-a")}, prepare_id="00aa11bb22"
        )
        values = dict(rendered.base_environment)
        values.update(rendered.node_environment["spark-a"])
        values["MODEL_ROOT"] = str(self.root / "models")
        return values, rendered.profile()

    def test_rendered_identity_matches_the_launched_command(self) -> None:
        values, profile = self._single_node_values()
        result = self._run(values)
        self.assertEqual(0, result.returncode, result.stderr)
        argv = (self.root / "docker.log").read_text().splitlines()
        command = argv[argv.index(values["VLLM_IMAGE"]) + 1 :]
        self.assertTrue(
            command_has_exact_tokens(
                json.dumps(command),
                profile.readiness.process.required_command_fragments,
            )
        )
        self.assertIn(
            "io.github.dgx-spark-controller.deployment=" + values["DEPLOYMENT_LABEL"],
            argv,
        )

    def test_every_multi_node_rank_matches_the_rendered_identity(self) -> None:
        tensor_tail = ["--master-addr", "198.51.100.1", "--master-port", "29501"]
        expert_tail = ["--all2all-backend", "allgather_reducescatter"]
        for draft, node_id, tail, foreign in (
            (make_draft(), "spark-a", tensor_tail, "--enable-expert-parallel"),
            (
                make_draft(),
                "spark-b",
                [*tensor_tail, "--headless"],
                "--enable-expert-parallel",
            ),
            (expert_draft(), "spark-a", expert_tail, "--nnodes"),
            (
                expert_draft(),
                "spark-b",
                [*expert_tail, "--data-parallel-start-rank", "1", "--headless"],
                "--nnodes",
            ),
        ):
            rendered = render_recipe(
                draft,
                NODES,
                {node: facts(node) for node in NODES},
                prepare_id="00aa11bb22",
            )
            values = {
                **rendered.base_environment,
                **rendered.node_environment[node_id],
                "MODEL_ROOT": str(self.root / "models"),
            }
            with self.subTest(draft.settings.parallelism, node_id=node_id):
                result = self._run(values)
                self.assertEqual(0, result.returncode, result.stderr)
                argv = (self.root / "docker.log").read_text().splitlines()
                command = argv[argv.index(values["VLLM_IMAGE"]) + 1 :]
                self.assertTrue(
                    command_has_exact_tokens(
                        json.dumps(command),
                        rendered.profile().readiness.process.required_command_fragments,
                    )
                )
                self.assertEqual(tail, command[-len(tail) :])
                self.assertNotIn(foreign, command)

    def test_values_are_parsed_as_data_never_executed(self) -> None:
        values, _profile = self._single_node_values()
        marker = self.root / "pwned"
        values["MODEL_DIR"] = f"$(touch {marker})"
        result = self._run(values)
        self.assertEqual(2, result.returncode)
        self.assertFalse(marker.exists())
        self.assertFalse((self.root / "docker.log").exists())

    def test_unknown_keys_are_refused(self) -> None:
        values, _profile = self._single_node_values()
        values["LD_PRELOAD"] = "/tmp/x.so"
        self.assertEqual(2, self._run(values).returncode)


@unittest.skipUnless(shutil.which("bash"), "bash is required")
class StopScriptContractTests(unittest.TestCase):
    def _run(self, owner: str) -> tuple[subprocess.CompletedProcess, str]:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bin_dir = stub_bin(
                root,
                "docker",
                'echo "$*" >> "$DOCKER_LOG"\n'
                'if [ "$1 $2" = "container inspect" ] && [ "$3" = --format ]; then '
                f"echo {owner}; fi\n",
            )
            env_file = root / "recipe.env"
            env_file.write_text("CONTAINER_NAME=dgxc-g-x\nDEPLOYMENT_LABEL=dep-g-x\n")
            log = root / "docker.log"
            result = run_template(
                root, "stop.sh", bin_dir, ENV_FILE=str(env_file), DOCKER_LOG=str(log)
            )
            return result, log.read_text() if log.exists() else ""

    def test_removes_only_its_own_labelled_container(self) -> None:
        result, calls = self._run("dep-g-x")
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("rm --force dgxc-g-x", calls)

    def test_refuses_a_container_owned_by_something_else(self) -> None:
        result, calls = self._run("someone-else")
        self.assertEqual(3, result.returncode)
        commands = [line.split()[0] for line in calls.splitlines()]
        self.assertNotIn("rm", commands)
        self.assertNotIn("stop", commands)


@unittest.skipUnless(
    shutil.which("bash") and os.uname().sysname == "Linux",
    "prepare.sh targets GNU coreutils on DGX OS",
)
class PrepareScriptContractTests(unittest.TestCase):
    TARGET = Path("models") / "Org--M-01234567"

    def _prepare(
        self,
        root: Path,
        *,
        nnodes: str = "1",
        check_multinode: str = "0",
        all2all: str = "1",
        check_expert_parallel: str = "0",
        moe_backend: str = "1",
        check_moe_backend: str = "0",
        engram: str = "1",
        check_engram: str = "0",
        local_image: str = "0",
        image_absent: str = "",
        df_output: str | None = None,
    ) -> tuple[subprocess.CompletedProcess[str], dict[str, str], str]:
        """Run prepare.sh against a stub docker; return its result and status."""
        target = root / self.TARGET
        if df_output is not None:
            stub_bin(root, "df", f"printf '%b\\n' {shlex.quote(df_output)}\n")
        bin_dir = stub_bin(
            root,
            "docker",
            'echo "$1" >> "$DOCKER_CALLS"\n'
            'case "$1" in\n'
            "  pull) exit 0 ;;\n"
            f'  image) [ -z "$IMAGE_ABSENT" ] || exit 1; echo {IMAGE_ID} ;;\n'
            '  run) if [[ "$*" == *"importlib.metadata"* ]]; then '
            f"printf 'VERSION=0.31.0\\nNNODES={nnodes}\\nALL2ALL={all2all}\\n"
            f"MOE_BACKEND={moe_backend}\\nENGRAM={engram}\\nCLI=1\\n'; else "
            f"mkdir -p {target}; printf x > {target}/model.safetensors; "
            f"echo '{{}}' > {target}/config.json; fi ;;\n"
            "esac\n",
        )
        status = root / "status"
        expected = root / "expected.txt"
        expected.write_text("1 model.safetensors\n")
        env_file = root / "prepare.env"
        env_file.write_text(
            "PREPARE_ID=0123456789\n"
            f"VLLM_IMAGE=vllm/vllm-openai@{DIGEST}\n"
            "HF_REPO=Org/M\nHF_REVISION=" + "0" * 40 + "\n"
            f"MODEL_ROOT={root / 'models'}\nMODEL_DIR=Org--M-01234567\n"
            f"STATUS_FILE={status}\nEXPECTED_FILES={expected}\n"
            f"REQUIRED_FREE_BYTES=1\nCHECK_MULTINODE={check_multinode}\n"
            f"CHECK_EXPERT_PARALLEL={check_expert_parallel}\n"
            f"CHECK_MOE_BACKEND={check_moe_backend}\nCHECK_ENGRAM={check_engram}\n"
            f"LOCAL_IMAGE={local_image}\n"
        )
        result = run_template(
            root,
            "prepare.sh",
            bin_dir,
            PREPARE_ENV=str(env_file),
            DOCKER_CALLS=str(root / "docker-calls"),
            IMAGE_ABSENT=image_absent,
        )
        return result, *parse_status(status.read_text())

    def test_reports_pinned_facts_after_verifying_weights(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # A cancelled earlier download left a temp file; a live one is fresh.
            download = root / self.TARGET / ".cache" / "huggingface" / "download"
            download.mkdir(parents=True)
            stale = download / "earlier.incomplete"
            stale.write_text("x")
            os.utime(stale, (time.time() - 3600, time.time() - 3600))
            fresh = download / "live.incomplete"
            fresh.write_text("x")
            result, values, state = self._prepare(root)
            stale_kept, fresh_kept = stale.exists(), fresh.exists()
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual("succeeded", state)
        self.assertEqual(IMAGE_ID, values["IMAGE_ID"])
        self.assertEqual("config.json", values["MANIFEST_PATH"])
        self.assertFalse(stale_kept)
        self.assertTrue(fresh_kept)

    def test_multi_node_prepare_needs_a_release_with_nnodes(self) -> None:
        for check_multinode, nnodes, expected in (
            ("0", "0", "succeeded"),
            ("1", "1", "succeeded"),
            ("1", "0", "failed"),
        ):
            with (
                self.subTest(check_multinode=check_multinode, nnodes=nnodes),
                tempfile.TemporaryDirectory() as directory,
            ):
                _result, values, state = self._prepare(
                    Path(directory), nnodes=nnodes, check_multinode=check_multinode
                )
                self.assertEqual(expected, state, values.get("MESSAGE"))

    def test_expert_parallel_prepare_needs_a_release_with_all2all_backend(
        self,
    ) -> None:
        for all2all, expected in (("1", "succeeded"), ("0", "failed")):
            with (
                self.subTest(all2all=all2all),
                tempfile.TemporaryDirectory() as directory,
            ):
                _result, values, state = self._prepare(
                    Path(directory), all2all=all2all, check_expert_parallel="1"
                )
                self.assertEqual(expected, state, values.get("MESSAGE"))

    def test_moe_backend_and_engram_need_their_engine_arguments(self) -> None:
        for check, fact in (
            ("check_moe_backend", "moe_backend"),
            ("check_engram", "engram"),
        ):
            for present, expected in (("1", "succeeded"), ("0", "failed")):
                with (
                    self.subTest(check=check, present=present),
                    tempfile.TemporaryDirectory() as directory,
                ):
                    _result, values, state = self._prepare(
                        Path(directory), **{check: "1", fact: present}
                    )
                    self.assertEqual(expected, state, values.get("MESSAGE"))

    def test_a_local_image_is_never_pulled_and_must_be_present(self) -> None:
        for absent, expected in (("", "succeeded"), ("1", "failed")):
            with (
                self.subTest(absent=absent),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                _result, values, state = self._prepare(
                    root, local_image="1", image_absent=absent
                )
                self.assertEqual(expected, state, values.get("MESSAGE"))
                calls = (root / "docker-calls").read_text().split()
                self.assertNotIn("pull", calls)

    def test_unreadable_free_space_fails_closed(self) -> None:
        for df_output in ("Avail", "Avail\n-1"):
            with (
                self.subTest(df_output=df_output),
                tempfile.TemporaryDirectory() as directory,
            ):
                _result, values, state = self._prepare(
                    Path(directory), df_output=df_output
                )
                self.assertEqual("failed", state)
                self.assertEqual(
                    "free disk space in the model root is unreadable",
                    values.get("MESSAGE"),
                )


if __name__ == "__main__":
    unittest.main()
