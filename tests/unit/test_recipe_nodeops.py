# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Parsers and node scripts of prepare runs and of removals."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

from harness import BashExecutor
from recipe_fakes import DIGEST, IMAGE_ID, stub_bin

from controller.recipes.nodeops import (
    SSHRecipeNodeOps,
    parse_linger,
    parse_status,
)
from controller.recipes.removal_scripts import parse_removal
from controller.resources import bounded_node_progress
from controller.transport.ssh import SSHExecution

# A docker with containers: one file per container, named by its id, that holds the
# container's name, state and label. "rm" refuses one that runs, as Docker does.
DOCKER_WITH_CONTAINERS = r"""
echo "$*" >> "$DOCKER_LOG"
cd "$CONTAINERS_DIR" || exit 1
case "$1 $2" in
  "ps --all")
    [ -z "${DOCKER_IS_DOWN:-}" ] || exit 1
    name=. label= states= names=
    for option in "$@"; do
      case "$option" in
        name=*) name=${option#name=} ;;
        label=*) label=${option#label=} ;;
        status=*) states="$states ${option#status=} " ;;
        "{{.Names}}") names=1 ;;
      esac
    done
    for id in $(ls); do
      read -r its_name its_state its_label < "$id"
      [[ "/$its_name" =~ $name ]] || continue
      [ -z "$label" ] || [ "$label" = "$its_label" ] || continue
      [ -z "$states" ] || [[ "$states" == *" $its_state "* ]] || continue
      if [ -n "$names" ]; then echo "$its_name"; else echo "$id"; fi
    done ;;
  "rm --")
    [ -z "${STARTS_MEANWHILE:-}" ] || exit 1
    grep -Eq " (exited|created|dead) " "$3" && rm "$3" ;;
  "image inspect") echo "sha256:image" ;;
esac
"""


class PrepareStatusTests(unittest.TestCase):
    def test_status_parser_keeps_only_allowlisted_keys(self) -> None:
        values, state = parse_status(
            "STATE=running\nSECRET=x\nSTEP=pulling\nSTATE=succeeded\n"
        )
        self.assertEqual("succeeded", state)
        self.assertNotIn("SECRET", values)

    def test_linger_and_removal_parsers_accept_only_known_values(self) -> None:
        self.assertTrue(parse_linger("USER=spark\nLINGER=yes\n").enabled)
        status = parse_linger("USER=$(id)\nLINGER=maybe\n")
        self.assertEqual(("", ""), (status.user, status.value))
        self.assertEqual("removed", parse_removal("RESULT=removed\nREASON=\n").state)
        refused = parse_removal("RESULT=refused\nREASON=/etc/passwd\n")
        self.assertEqual(("refused", ""), (refused.state, refused.reason))
        self.assertEqual("failed", parse_removal("garbage\n").state)

    def test_a_download_size_that_is_no_number_is_unknown(self) -> None:
        for reported, expected in (("1024", 1024), ("²", None), ("", None)):
            with self.subTest(reported):
                output = f"UNIT_ACTIVE=active\nDOWNLOADED={reported}\n"
                executor = Mock()
                executor.run_script.return_value = SSHExecution(0, output, "")
                status = SSHRecipeNodeOps(executor).prepare_status(
                    "spark-a", "/home/spark/recipe", "00aa11bb22", "/models/weights"
                )
                self.assertEqual("running", status.state)
                self.assertEqual(expected, status.downloaded_bytes)

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_a_systemd_that_does_not_answer_says_nothing_about_the_unit(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        status_file = root / "prepare-00aa11bb22.status"
        no_answer = "echo 'Failed to connect to bus' >&2; exit 1"
        for unit, reported, expected in (
            (no_answer, "STATE=running\nSTEP=downloading\n", "unknown"),
            (no_answer, "", "unknown"),
            (no_answer, "STATE=running\nSTATE=succeeded\n", "succeeded"),
            (no_answer, "STATE=running\nSTATE=failed\n", "failed"),
            ("echo active", "STATE=running\n", "running"),
            ("echo inactive", "STATE=running\n", "failed"),
            ("echo inactive", "", "absent"),
        ):
            with self.subTest(unit, reported=reported):
                bin_dir = stub_bin(root, "systemctl", unit)
                status_file.write_text(reported)
                executor = BashExecutor({"PATH": f"{bin_dir}:/usr/bin:/bin"})
                status = SSHRecipeNodeOps(executor).prepare_status(
                    "spark-a", str(root), "00aa11bb22", "/models/weights"
                )
                self.assertEqual(expected, status.state)

    def test_progress_is_bounded_to_known_nodes_and_fields(self) -> None:
        progress = bounded_node_progress(
            {
                "spark-a": {
                    "state": "running",
                    "step": "/home/spark/models",
                    "downloaded_bytes": -1,
                    "total_bytes": True,
                    "path": "/home/spark",
                },
                "ghost": {"state": "running"},
            },
            ["spark-a", "spark-b"],
        )
        self.assertEqual(
            {
                "spark-a": {
                    "state": "running",
                    "step": "unknown",
                    "downloaded_bytes": None,
                    "total_bytes": None,
                }
            },
            progress,
        )
        self.assertEqual({}, bounded_node_progress(["spark-a"], ["spark-a"]))


@unittest.skipUnless(shutil.which("bash"), "bash is required")
class StopPrepareScriptContractTests(unittest.TestCase):
    """Stopping a prepare ends its download and leaves no container behind.

    On the stub node, the files ``client`` and ``container`` stand for a running
    ``docker run`` and its container. The container ignores SIGTERM, so the unit
    stops only once the container is removed.
    """

    CONTAINER = "dgxc-prepare-00aa11bb22"

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.log = self.root / "docker.log"
        self.client = self.root / "client"
        self.container = self.root / "container"

    def _stop(
        self, *, on_remove: str = "", on_look: str = "", ended_unit: str = "inactive"
    ) -> bool:
        """Run the stop script; the arguments are what else happens on the node.

        ``ended_unit`` is the state that systemd reports for a unit that has ended;
        without one, systemd does not answer at all.
        """
        # Give each hook the number of its call, starting at 1.
        count = 'n=$(grep -c "^$1 " docker.log); '
        stub_bin(
            self.root,
            "docker",
            f'cd {self.root}; echo "$*" >> docker.log; {count}\n'
            'case "$1 $2" in\n'
            f'  "rm --force") {on_remove or "rm -f client container"} ;;\n'
            f'  "ps --all") {on_look or ":"}; [ ! -e container ] || echo 0a1b ;;\n'
            "esac\n",
        )
        stub_bin(
            self.root,
            "systemctl",
            f"cd {self.root}\n"
            f'[ -n "{ended_unit}" ] || exit 1\n'
            'case "$*" in\n'
            '  *"stop --no-block"*) ;;\n'
            "  *stop*) while [ -e client ]; do /bin/sleep 0.1; done ;;\n"
            "  *show*) if [ -e client ]; then echo deactivating;"
            f" else echo {ended_unit}; fi ;;\n"
            "esac\n",
        )
        bin_dir = stub_bin(self.root, "sleep", "exit 0\n")
        executor = BashExecutor({"PATH": f"{bin_dir}:/usr/bin:/bin"})
        ops = SSHRecipeNodeOps(executor)
        return ops.stop_prepare("spark-a", "00aa11bb22").ok

    def test_ends_a_download_that_ignores_sigterm(self) -> None:
        self.client.touch()
        self.container.touch()
        self.assertTrue(self._stop())
        self.assertFalse(self.container.exists())
        calls = self.log.read_text()
        self.assertIn(f"rm --force {self.CONTAINER}\n", calls)
        self.assertIn(f"--filter name=^/{self.CONTAINER}$\n", calls)

    def test_removes_a_container_that_starts_after_the_stop(self) -> None:
        for client_is_alive in (True, False):
            with self.subTest(client_is_alive=client_is_alive):
                self.log.unlink(missing_ok=True)
                if client_is_alive:
                    self.client.touch()
                # Docker creates the container just after the first look for it.
                self.assertTrue(
                    self._stop(
                        on_remove="[ $n = 1 ] || rm -f client container",
                        on_look='[ $n != 1 ] || { trap "touch container" EXIT; }',
                    )
                )
                self.assertFalse(self.container.exists())

    def test_waits_for_an_asynchronous_container_removal(self) -> None:
        self.client.touch()
        self.container.touch()
        self.assertTrue(self._stop(on_remove="[ $n -lt 4 ] || rm -f client container"))
        self.assertFalse(self.container.exists())

    def test_waits_until_the_unit_has_stopped(self) -> None:
        # The container that inspects the image has no name and ends by itself.
        self.client.touch()
        self.assertTrue(self._stop(on_remove="[ $n -lt 4 ] || rm -f client"))
        self.assertFalse(self.client.exists())

    def test_reports_a_container_that_never_goes_away(self) -> None:
        self.container.touch()
        with patch("controller.recipes.nodeops.PREPARE_STOP_SECONDS", 2):
            self.assertFalse(self._stop(on_remove="false"))

    def test_a_unit_that_failed_has_ended(self) -> None:
        self.assertTrue(self._stop(ended_unit="failed"))

    def test_reports_a_node_on_which_docker_or_systemd_does_not_answer(self) -> None:
        with patch("controller.recipes.nodeops.PREPARE_STOP_SECONDS", 2):
            with self.subTest("docker"):
                self.assertFalse(self._stop(on_remove="false", on_look="exit 1"))
            with self.subTest("systemd"):
                self.assertFalse(self._stop(ended_unit=""))


@unittest.skipUnless(shutil.which("bash"), "bash is required")
class RemovalScriptContractTests(unittest.TestCase):
    """Run the bounded removal scripts against stub docker and systemctl."""

    PROFILE = "g-qwen3-8b-00aa11"
    PREPARE = "00aa11bb22"
    IMAGE = f"vllm/vllm-openai@{DIGEST}"

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.home = self.root / "home"
        self.recipes = self.home / ".local/share/dgx-spark-controller/recipes"
        self.models = self.root / "models"
        self.log = self.root / "docker.log"
        stub_bin(
            self.root,
            "docker",
            'echo "$*" >> "$DOCKER_LOG"\n'
            'case "$1 $2" in\n'
            '  "version "*) exit 0 ;;\n'
            '  "ps --all") if [ "$3" = --format ]; then printf "%b" "${CONTAINERS:-}";'
            ' else printf "%b" "${USERS:-}"; fi ;;\n'
            '  "ps --no-trunc") printf "%b" "${RUNNING:-}" ;;\n'
            '  "image inspect") [ -n "${IMAGE_PRESENT:-}" ] || exit 1;'
            f" echo {IMAGE_ID} ;;\n"
            '  "volume inspect") [ -n "${VOLUME_PRESENT:-}" ] || exit 1 ;;\n'
            "esac\n",
        )
        bin_dir = stub_bin(
            self.root,
            "systemctl",
            '[ -z "${SYSTEMD_IS_DOWN:-}" ] || exit 1\n'
            'case "$*" in\n'
            '  *show*) echo "${UNIT_STATE:-inactive}" ;;\n'
            '  *list-units*) printf "%b" "${ACTIVE_PREPARES:-}" ;;\n'
            "esac\n",
        )
        self.environment = {
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "HOME": str(self.home),
            "DOCKER_LOG": str(self.log),
        }

    def ops(self, **environment: str) -> tuple[SSHRecipeNodeOps, BashExecutor]:
        executor = BashExecutor({**self.environment, **environment})
        return SSHRecipeNodeOps(executor), executor

    def recipe_directory(self, name: str = PROFILE) -> Path:
        target = self.recipes / name
        target.mkdir(parents=True)
        (target / "start.sh").write_text("#!/bin/bash\n")
        return target

    def test_removes_exactly_the_generated_recipe_directory(self) -> None:
        target = self.recipe_directory()
        sibling = self.recipe_directory("g-other-000000")
        ops, _executor = self.ops()
        result = ops.remove_recipe_directory(
            "spark-a", str(self.home), self.PROFILE, prepare_id=self.PREPARE
        )
        self.assertEqual("removed", result.state)
        self.assertFalse(target.exists())
        self.assertTrue((sibling / "start.sh").exists())
        again = ops.remove_recipe_directory("spark-a", str(self.home), self.PROFILE)
        self.assertEqual("absent", again.state)

    def test_removing_the_last_recipe_drops_the_empty_controller_directories(
        self,
    ) -> None:
        self.recipe_directory()
        ops, _executor = self.ops()
        result = ops.remove_recipe_directory("spark-a", str(self.home), self.PROFILE)
        self.assertEqual("removed", result.state)
        self.assertFalse(self.recipes.exists())
        self.assertFalse(self.recipes.parent.exists())
        self.assertTrue((self.home / ".local/share").is_dir())

    def test_refuses_symlinks_at_the_target_and_below_home(self) -> None:
        victim = self.root / "victim"
        victim.mkdir()
        (victim / "keep").write_text("x")
        self.recipes.mkdir(parents=True)
        (self.recipes / self.PROFILE).symlink_to(victim)
        ops, _executor = self.ops()
        result = ops.remove_recipe_directory("spark-a", str(self.home), self.PROFILE)
        self.assertEqual(("refused", "symlink"), (result.state, result.reason))
        self.assertTrue((victim / "keep").exists())

        (self.recipes / self.PROFILE).unlink()
        shutil.rmtree(self.recipes)
        outside = self.root / "outside"
        (outside / self.PROFILE).mkdir(parents=True)
        (outside / self.PROFILE / "keep").write_text("x")
        self.recipes.symlink_to(outside)
        result = ops.remove_recipe_directory("spark-a", str(self.home), self.PROFILE)
        self.assertEqual("refused", result.state)
        self.assertTrue((outside / self.PROFILE / "keep").exists())

    def test_refuses_while_its_container_or_prepare_unit_exists(self) -> None:
        target = self.recipe_directory()
        ops, _executor = self.ops(CONTAINERS=f"other\\ndgxc-{self.PROFILE}\\n")
        result = ops.remove_recipe_directory("spark-a", str(self.home), self.PROFILE)
        self.assertEqual(("refused", "container-exists"), (result.state, result.reason))
        for environment, reason in (
            ({"UNIT_STATE": "active"}, "prepare-active"),
            ({"UNIT_STATE": "deactivating"}, "prepare-active"),
            ({"SYSTEMD_IS_DOWN": "1"}, "systemd-unavailable"),
        ):
            with self.subTest(environment):
                ops, _executor = self.ops(**environment)
                result = ops.remove_recipe_directory(
                    "spark-a", str(self.home), self.PROFILE, prepare_id=self.PREPARE
                )
                self.assertEqual(("refused", reason), (result.state, result.reason))
        ops, _executor = self.ops()
        result = ops.remove_recipe_directory(
            "spark-a", str(self.root / "elsewhere"), self.PROFILE
        )
        self.assertEqual(("refused", "home-mismatch"), (result.state, result.reason))
        self.assertTrue(target.exists())

    def _remove_with_container(
        self,
        state: str,
        *,
        label: str = f"dep-{PROFILE}",
        name: str = f"dgxc-{PROFILE}",
        **environment: str,
    ) -> tuple[str, str]:
        """Remove the recipe directory on a node that has one container."""
        stub_bin(self.root, "docker", DOCKER_WITH_CONTAINERS)
        stub_bin(self.root, "systemctl", 'echo "$*" >> "$UNIT_LOG"; echo failed\n')
        self.log.unlink(missing_ok=True)
        self.units = self.root / "units.log"
        self.units.write_text("")
        self.containers = self.root / "containers"
        self.containers.mkdir(exist_ok=True)
        (self.containers / "0a1b").write_text(
            f"{name} {state} io.github.dgx-spark-controller.deployment={label}\n"
        )
        (self.recipes / self.PROFILE).mkdir(parents=True, exist_ok=True)
        self.environment |= {
            "CONTAINERS_DIR": str(self.containers),
            "UNIT_LOG": str(self.units),
        }
        ops, _executor = self.ops(**environment)
        result = ops.remove_recipe_directory(
            "spark-a", str(self.home), self.PROFILE, prepare_id=self.PREPARE
        )
        return result.state, result.reason

    def test_a_dead_container_goes_with_the_recipe_directory(self) -> None:
        for state in ("exited", "created", "dead"):
            with self.subTest(state):
                self.assertEqual(("removed", ""), self._remove_with_container(state))
                self.assertFalse((self.recipes / self.PROFILE).exists())
                self.assertEqual([], list(self.containers.iterdir()))
                self.assertNotIn("--force", self.log.read_text())
                self.assertIn(
                    f"stop --no-block dgx-cluster-dep-{self.PROFILE}.service",
                    self.units.read_text(),
                )
                # Nothing uses the image and the cache volume any more.
                ops, _executor = self.ops()
                image = ops.remove_image("spark-a", self.IMAGE)
                self.assertEqual("removed", image.state)
                self.assertEqual("removed", ops.remove_cache_volume("spark-a").state)

    def test_a_container_that_may_run_or_is_not_ours_keeps_everything(self) -> None:
        for case, options in {
            **{
                state: {"state": state}
                for state in ("running", "restarting", "paused", "removing")
            },
            "another deployment": {"state": "exited", "label": "dep-g-other-00aa11"},
            "no label": {"state": "exited", "label": ""},
            "started meanwhile": {"state": "exited", "STARTS_MEANWHILE": "1"},
        }.items():
            with self.subTest(case):
                self.assertEqual(
                    ("refused", "container-exists"),
                    self._remove_with_container(**options),
                )
                self.assertTrue((self.recipes / self.PROFILE).exists())
                self.assertEqual(1, len(list(self.containers.iterdir())))
                self.assertNotIn("dgx-cluster-", self.units.read_text())
                if case != "started meanwhile":
                    self.assertNotIn("rm --", self.log.read_text())
        with self.subTest("docker does not answer"):
            self.assertEqual(
                ("refused", "docker-unavailable"),
                self._remove_with_container("exited", DOCKER_IS_DOWN="1"),
            )
            self.assertTrue((self.recipes / self.PROFILE).exists())

    def test_removes_the_recipe_directory_of_a_node_without_docker(self) -> None:
        self.recipe_directory()
        (self.root / "bin" / "docker").unlink()
        ops, _executor = self.ops()
        result = ops.remove_recipe_directory("spark-a", str(self.home), self.PROFILE)
        self.assertEqual("removed", result.state)

    def test_the_dead_container_of_another_recipe_stays(self) -> None:
        for name in (f"dgxc-{self.PROFILE}-2", f"my-dgxc-{self.PROFILE}"):
            with self.subTest(name):
                self.assertEqual(
                    ("removed", ""), self._remove_with_container("exited", name=name)
                )
                self.assertEqual(1, len(list(self.containers.iterdir())))

    def test_model_directory_is_kept_while_anything_may_use_it(self) -> None:
        name = "Qwen--Qwen3-8B-b968826d"
        (self.models / name).mkdir(parents=True)
        (self.models / "Other--Model-01234567").mkdir()
        for environment, reason in (
            ({"ACTIVE_PREPARES": "dgx-prepare-x.service loaded active\\n"}, "prepare"),
            ({"SYSTEMD_IS_DOWN": "1"}, "systemd-unavailable"),
            ({"RUNNING": "dgxc-prepare-0123456789 python3\\n"}, "prepare"),
            ({"RUNNING": f'dgxc-g-x "vllm serve /models/{name}"\\n'}, "in-use"),
        ):
            ops, _executor = self.ops(**environment)
            result = ops.remove_model_directory("spark-a", str(self.models), name, ())
            self.assertEqual("refused", result.state)
            self.assertTrue(result.reason.startswith(reason), result.reason)
        ops, _executor = self.ops()
        result = ops.remove_model_directory("spark-a", str(self.models), name, ())
        self.assertEqual("removed", result.state)
        self.assertFalse((self.models / name).exists())
        self.assertTrue((self.models / "Other--Model-01234567").exists())

    def test_model_directory_is_kept_while_a_needed_path_leads_into_it(self) -> None:
        name = "Qwen--Qwen3-8B-b968826d"
        (self.models / name).mkdir(parents=True)
        (self.models / name / "config.json").write_text("{}")
        (self.models / f"{name}-other").mkdir()
        linked_root = self.root / "linked models"
        linked_root.symlink_to(self.models)
        linked_file = self.root / "config.json"
        linked_file.symlink_to(self.models / name / "config.json")

        def remove(model_root: Path, needed_path: object) -> tuple[str, str]:
            ops, _executor = self.ops()
            result = ops.remove_model_directory(
                "spark-a", str(model_root), name, [str(needed_path)]
            )
            return result.state, result.reason

        for needed_path in (
            linked_root / name / "config.json",
            linked_root / name / "not-downloaded-yet.json",
            linked_root / name,
            linked_file,
        ):
            with self.subTest(needed_path.relative_to(self.root)):
                self.assertEqual(
                    ("refused", "in-use"), remove(self.models, needed_path)
                )
        with self.subTest("the node is configured with the linked root"):
            plain_link = self.root / "linked"
            plain_link.symlink_to(self.models)
            needed_path = self.models / name / "config.json"
            self.assertEqual(("refused", "in-use"), remove(plain_link, needed_path))
        for needed_path in (
            linked_root / f"{name}-other" / "config.json",
            self.root / "missing" / name / "config.json",
        ):
            with self.subTest(needed_path.relative_to(self.root)):
                self.assertEqual(("removed", ""), remove(self.models, needed_path))
                (self.models / name).mkdir()
        with self.subTest("a path without a leading slash ends the search too"):
            needed_path = Path("models") / name / "config.json"
            self.assertEqual(("removed", ""), remove(self.models, needed_path))

    def test_too_many_needed_paths_give_their_own_reason(self) -> None:
        name = "Qwen--Qwen3-8B-b968826d"
        (self.models / name).mkdir(parents=True)
        ops, executor = self.ops()
        needed_paths = [
            f"/data/models/{index:0100}/config.json" for index in range(600)
        ]
        result = ops.remove_model_directory(
            "spark-a", str(self.models), name, needed_paths
        )
        self.assertEqual(("refused", "too-many-paths"), (result.state, result.reason))
        self.assertEqual([], executor.calls)

    def test_image_content_digests_what_docker_prints_or_is_none(self) -> None:
        if not shutil.which("sha256sum", path=self.environment["PATH"]):
            # macOS ships shasum, which prints the same "<hex>  -" line.
            stub_bin(self.root, "sha256sum", 'exec shasum -a 256 "$@"\n')
        ops, _executor = self.ops(IMAGE_PRESENT="1")
        expected = "sha256:" + hashlib.sha256(IMAGE_ID.encode()).hexdigest()
        self.assertEqual(expected, ops.image_content("spark-a", self.IMAGE))
        ops, _executor = self.ops()
        self.assertIsNone(ops.image_content("spark-a", self.IMAGE))

    def test_image_is_removed_only_by_its_pinned_reference_when_unused(self) -> None:
        ops, _executor = self.ops(IMAGE_PRESENT="1", USERS="abc123\\n")
        self.assertEqual("refused", ops.remove_image("spark-a", self.IMAGE).state)
        self.assertNotIn("image rm", self.log.read_text())
        ops, _executor = self.ops(IMAGE_PRESENT="1")
        self.assertEqual("removed", ops.remove_image("spark-a", self.IMAGE).state)
        self.assertIn(f"image rm -- {self.IMAGE}", self.log.read_text())
        ops, _executor = self.ops(VOLUME_PRESENT="1", USERS="abc123\\n")
        self.assertEqual("refused", ops.remove_cache_volume("spark-a").state)
        ops, _executor = self.ops(VOLUME_PRESENT="1")
        self.assertEqual("removed", ops.remove_cache_volume("spark-a").state)

    def test_invalid_targets_never_reach_a_node(self) -> None:
        ops, executor = self.ops()
        attempts: list[Callable[[], Any]] = [
            lambda: ops.remove_recipe_directory("n", "/home/../etc", self.PROFILE),
            lambda: ops.remove_recipe_directory("n", "/", self.PROFILE),
            lambda: ops.remove_recipe_directory("n", "/home/spark", "../x"),
            lambda: ops.remove_recipe_directory("n", "/home/spark", "profiles"),
            lambda: ops.remove_model_directory("n", "/", "Org--M-01234567", ()),
            lambda: ops.remove_model_directory("n", "/models/", "Org--M-01234567", ()),
            lambda: ops.remove_model_directory("n", "/models", "x", ()),
            lambda: ops.remove_model_directory("n", "/models", "../--M-01234567", ()),
            lambda: ops.remove_image("n", "vllm/vllm-openai:latest"),
            lambda: ops.remove_image("n", "ubuntu@" + DIGEST),
        ]
        for attempt in attempts:
            with self.assertRaises(ValueError):
                attempt()
        self.assertEqual([], executor.calls)


if __name__ == "__main__":
    unittest.main()
