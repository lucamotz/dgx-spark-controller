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
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from recipe_fakes import (
    BASE_IMAGE,
    IMAGE_ID,
    NODES,
    expert_draft,
    facts,
    make_draft,
    render,
    run_template,
    start_rank,
    stub_bin,
)

from controller.domain import ModelProfile
from controller.recipes.nodeops import parse_status
from controller.recipes.render import render_recipe
from controller.recipes.spec import NAME_SETTINGS, RecipeDraft, RecipePlacement
from controller.transport.vllm_identity import command_has_exact_tokens


@unittest.skipUnless(shutil.which("bash"), "bash is required")
class StartScriptContractTests(unittest.TestCase):
    """Run the pinned start.sh against a stub docker to pin its exact command."""

    MODEL_DIR = "Qwen--Qwen3-8B-b968826d"

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def _assert_identity(self, command: list[str], profile: ModelProfile) -> None:
        fragments = profile.readiness.process.required_command_fragments
        self.assertTrue(command_has_exact_tokens(json.dumps(command), fragments))

    def _single_node(self) -> tuple[dict[str, str], ModelProfile]:
        draft = make_draft(
            placement=RecipePlacement(node_ids=("spark-a",), head_node_id="spark-a")
        )
        rendered = render_recipe(
            draft, NODES, {"spark-a": facts("spark-a")}, prepare_id="00aa11bb22"
        )
        environment = {
            **rendered.base_environment,
            **rendered.node_environment["spark-a"],
        }
        return environment, rendered.profile()

    def test_rendered_identity_matches_the_launched_command(self) -> None:
        environment, profile = self._single_node()
        result, argv = start_rank(self.root, environment, self.MODEL_DIR)
        self.assertEqual(0, result.returncode, result.stderr)
        self._assert_identity(argv[argv.index(BASE_IMAGE) + 1 :], profile)
        label = environment["DEPLOYMENT_LABEL"]
        self.assertIn(f"io.github.dgx-spark-controller.deployment={label}", argv)

    def test_a_setting_of_none_matches_the_launched_command(self) -> None:
        # start.sh leaves out the option of each of these when its value is none.
        saved = make_draft().to_dict()
        for name in NAME_SETTINGS:
            saved["settings"][name] = "none"
        rendered = render(RecipeDraft.from_dict(saved))
        environment = {
            **rendered.base_environment,
            **rendered.node_environment["spark-a"],
        }
        result, argv = start_rank(self.root, environment, self.MODEL_DIR)
        self.assertEqual(0, result.returncode, result.stderr)
        self._assert_identity(argv[argv.index(BASE_IMAGE) + 1 :], rendered.profile())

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
            rendered = render(draft)
            environment = {
                **rendered.base_environment,
                **rendered.node_environment[node_id],
            }
            with self.subTest(draft.settings.parallelism, node_id=node_id):
                result, argv = start_rank(self.root, environment, self.MODEL_DIR)
                self.assertEqual(0, result.returncode, result.stderr)
                command = argv[argv.index(BASE_IMAGE) + 1 :]
                self._assert_identity(command, rendered.profile())
                self.assertEqual(tail, command[-len(tail) :])
                self.assertNotIn(foreign, command)

    def test_values_are_parsed_as_data_never_executed(self) -> None:
        environment, _profile = self._single_node()
        marker = self.root / "pwned"
        environment["MODEL_DIR"] = f"$(touch {marker})"
        result, argv = start_rank(self.root, environment, self.MODEL_DIR)
        self.assertEqual(2, result.returncode)
        self.assertFalse(marker.exists())
        self.assertEqual([], argv)

    def test_prefix_caching_is_turned_on_or_off_explicitly(self) -> None:
        # vLLM uses prefix caching when neither option is given.
        for enabled, option in (
            (True, "--enable-prefix-caching"),
            (False, "--no-enable-prefix-caching"),
        ):
            with self.subTest(option):
                draft = make_draft()
                settings = replace(draft.settings, enable_prefix_caching=enabled)
                rendered = render(replace(draft, settings=settings))
                environment = {
                    **rendered.base_environment,
                    **rendered.node_environment["spark-a"],
                }
                result, argv = start_rank(self.root, environment, self.MODEL_DIR)
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertEqual(
                    [option], [item for item in argv if "prefix-caching" in item]
                )

    def test_unknown_keys_are_refused(self) -> None:
        environment, _profile = self._single_node()
        environment["LD_PRELOAD"] = "/tmp/x.so"
        result, _argv = start_rank(self.root, environment, self.MODEL_DIR)
        self.assertEqual(2, result.returncode)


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

    def setUp(self) -> None:
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = self.directory

    def _prepare(
        self,
        *,
        image: Mapping[str, str] | None = None,
        image_absent: str = "",
        df_output: str | None = None,
        **settings: str,
    ) -> tuple[subprocess.CompletedProcess[str], dict[str, str], str]:
        """Run prepare.sh against a stub docker; return its result and status.

        ``image`` overrides what the runtime image supports and ``settings``
        the environment file of the prepare.
        """
        target = self.root / self.TARGET
        if df_output is not None:
            stub_bin(self.root, "df", f"printf '%b\\n' {shlex.quote(df_output)}\n")
        supported = {
            "VERSION": "0.31.0",
            **dict.fromkeys(("NNODES", "ALL2ALL", "MOE_BACKEND", "ENGRAM", "CLI"), "1"),
            **(image or {}),
        }
        reported = "\\n".join(f"{key}={value}" for key, value in supported.items())
        bin_dir = stub_bin(
            self.root,
            "docker",
            'echo "$1" >> "$DOCKER_CALLS"\n'
            'case "$1" in\n'
            "  pull) exit 0 ;;\n"
            f'  image) [ -z "$IMAGE_ABSENT" ] || exit 1; echo {IMAGE_ID} ;;\n'
            '  run) if [[ "$*" == *"importlib.metadata"* ]]; then '
            f"printf '{reported}\\n'; else "
            f"mkdir -p {target}; printf x > {target}/model.safetensors; "
            f"echo '{{}}' > {target}/config.json; fi ;;\n"
            "esac\n",
        )
        status = self.root / "status"
        expected = self.root / "expected.txt"
        expected.write_text("1 model.safetensors\n")
        environment = {
            "PREPARE_ID": "0123456789",
            "VLLM_IMAGE": BASE_IMAGE,
            "HF_REPO": "Org/M",
            "HF_REVISION": "0" * 40,
            "MODEL_ROOT": str(target.parent),
            "MODEL_DIR": target.name,
            "STATUS_FILE": str(status),
            "EXPECTED_FILES": str(expected),
            "REQUIRED_FREE_BYTES": "1",
            "CHECK_MULTINODE": "0",
            "CHECK_EXPERT_PARALLEL": "0",
            "CHECK_MOE_BACKEND": "0",
            "CHECK_ENGRAM": "0",
            "LOCAL_IMAGE": "0",
            **settings,
        }
        env_file = self.root / "prepare.env"
        env_file.write_text(
            "".join(f"{key}={value}\n" for key, value in environment.items())
        )
        result = run_template(
            self.root,
            "prepare.sh",
            bin_dir,
            PREPARE_ENV=str(env_file),
            DOCKER_CALLS=str(self.root / "docker-calls"),
            IMAGE_ABSENT=image_absent,
        )
        return result, *parse_status(status.read_text())

    def _assert_state(self, expected: str, **options: Any) -> dict[str, str]:
        """Run a prepare in an empty directory and require its final state."""
        self.root = Path(tempfile.mkdtemp(dir=self.directory))
        _result, values, state = self._prepare(**options)
        self.assertEqual(expected, state, values.get("MESSAGE"))
        return values

    def test_reports_pinned_facts_after_verifying_weights(self) -> None:
        # A cancelled earlier download left a temp file; a live one is fresh.
        download = self.root / self.TARGET / ".cache" / "huggingface" / "download"
        download.mkdir(parents=True)
        stale = download / "earlier.incomplete"
        stale.write_text("x")
        os.utime(stale, (time.time() - 3600, time.time() - 3600))
        fresh = download / "live.incomplete"
        fresh.write_text("x")
        result, values, state = self._prepare()
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual("succeeded", state)
        self.assertEqual(IMAGE_ID, values["IMAGE_ID"])
        self.assertEqual("config.json", values["MANIFEST_PATH"])
        self.assertFalse(stale.exists())
        self.assertTrue(fresh.exists())

    def test_a_requested_feature_needs_an_image_that_has_it(self) -> None:
        for check, feature in (
            ("CHECK_MULTINODE", "NNODES"),
            ("CHECK_EXPERT_PARALLEL", "ALL2ALL"),
            ("CHECK_MOE_BACKEND", "MOE_BACKEND"),
            ("CHECK_ENGRAM", "ENGRAM"),
        ):
            for requested, present, expected in (
                ("0", "0", "succeeded"),
                ("1", "1", "succeeded"),
                ("1", "0", "failed"),
            ):
                with self.subTest(check, requested=requested, present=present):
                    self._assert_state(
                        expected, image={feature: present}, **{check: requested}
                    )

    def test_a_local_image_is_never_pulled_and_must_be_present(self) -> None:
        for absent, expected in (("", "succeeded"), ("1", "failed")):
            with self.subTest(absent=absent):
                self._assert_state(expected, LOCAL_IMAGE="1", image_absent=absent)
                calls = (self.root / "docker-calls").read_text().split()
                self.assertNotIn("pull", calls)

    def test_unreadable_free_space_fails_closed(self) -> None:
        for df_output in ("Avail", "Avail\n-1"):
            with self.subTest(df_output=df_output):
                values = self._assert_state("failed", df_output=df_output)
                self.assertEqual(
                    "free disk space in the model root is unreadable",
                    values.get("MESSAGE"),
                )


if __name__ == "__main__":
    unittest.main()
