# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

import copy
import ipaddress
import json
import os
import tempfile
import unittest
from collections.abc import Iterator
from dataclasses import MISSING, fields, is_dataclass
from pathlib import Path
from unittest.mock import patch

from controller.config import (
    ConfigError,
    load_local_images,
    load_nodes,
    load_profile,
    load_profiles,
    parse_local_images_document,
    parse_nodes_document,
    parse_profile_document,
)
from controller.domain import ErrorCode

ROOT = Path(__file__).parents[2]
NODES_PATH = ROOT / "config/examples/nodes.example.json"
PROFILE_PATH = (
    ROOT / "config/examples/profiles/mimo-v26-flash-rl-bf16-884736-c2-shared-vllm.json"
)
LOCAL_IMAGES_PATH = ROOT / "config/examples/local-images.example.json"


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _non_default_fields(record) -> Iterator[str]:
    """Fields of ``record`` and its nested records that differ from their default."""
    for field in fields(record):
        value = getattr(record, field.name)
        if field.default is not MISSING:
            default = field.default
        elif field.default_factory is not MISSING:
            default = field.default_factory()
        else:
            default = value
        if value != default:
            yield f"{type(record).__name__}.{field.name}"
        if is_dataclass(value):
            yield from _non_default_fields(value)


class ConfigContractTests(unittest.TestCase):
    def assert_rejected(self, parse, document, code=ErrorCode.CONFIG_INVALID_VALUE):
        with self.assertRaises(ConfigError) as context:
            parse(document)
        self.assertIs(context.exception.code, code)

    def test_every_committed_example_loads(self):
        examples = ROOT / "config/examples"
        for path in sorted(examples.glob("nodes*.json")):
            with self.subTest(path.name):
                load_nodes(path)
        for path in sorted((examples / "profiles").glob("*.json")):
            with self.subTest(path.name):
                load_profile(path)
        self.assertEqual(
            "vllm-v0.35.0-engram-disk", load_local_images(LOCAL_IMAGES_PATH)[0].image_id
        )

    def test_examples_use_documentation_addresses_only(self):
        # The examples are public; real node addresses stay in private configs.
        documentation = [
            ipaddress.ip_network(network)
            for network in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")
        ]
        for path in sorted((ROOT / "config/examples").glob("nodes*.json")):
            for node in load_nodes(path):
                for text in (
                    node.management_address,
                    node.ssh.address,
                    *node.cluster_addresses,
                ):
                    with self.subTest(path=path.name, address=text):
                        address = ipaddress.ip_address(text)
                        self.assertTrue(any(address in net for net in documentation))

    def test_unknown_keys_are_rejected_at_root_and_nested_levels(self):
        node_data = _json(NODES_PATH)
        node_data["unexpected"] = True
        self.assert_rejected(
            parse_nodes_document, node_data, ErrorCode.CONFIG_UNKNOWN_KEY
        )

        profile_data = _json(PROFILE_PATH)
        profile_data["runner"]["arbitrary_command"] = "rm -rf /"
        self.assert_rejected(
            parse_profile_document, profile_data, ErrorCode.CONFIG_UNKNOWN_KEY
        )

    def test_missing_and_wrong_type_are_rejected(self):
        node_data = _json(NODES_PATH)
        del node_data["nodes"][0]["ssh"]
        self.assert_rejected(
            parse_nodes_document, node_data, ErrorCode.CONFIG_MISSING_KEY
        )

        profile_data = _json(PROFILE_PATH)
        profile_data["node_count"] = True
        self.assert_rejected(parse_profile_document, profile_data)

    def test_schema_version_is_explicit_and_fail_closed(self):
        data = _json(PROFILE_PATH)
        data["schema_version"] = 2
        self.assert_rejected(
            parse_profile_document, data, ErrorCode.CONFIG_SCHEMA_UNSUPPORTED
        )

        data = _json(NODES_PATH)
        del data["schema_version"]
        self.assert_rejected(parse_nodes_document, data, ErrorCode.CONFIG_MISSING_KEY)

    def test_local_images_are_fail_closed(self):
        self.assertEqual((), load_local_images(ROOT / "absent.json"))
        image = _json(LOCAL_IMAGES_PATH)["images"][0]
        for change, code in (
            ({"command": "make"}, ErrorCode.CONFIG_UNKNOWN_KEY),
            ({"context": "../outside"}, ErrorCode.CONFIG_INVALID_VALUE),
            ({"context": "/etc"}, ErrorCode.CONFIG_INVALID_VALUE),
            ({"files": {"../Dockerfile": "1" * 64}}, ErrorCode.CONFIG_INVALID_VALUE),
            ({"files": {"Dockerfile": "unpinned"}}, ErrorCode.CONFIG_INVALID_VALUE),
            ({"dockerfile": "Dockerfile"}, ErrorCode.CONFIG_INVALID_VALUE),
            ({"features": ["privileged"]}, ErrorCode.CONFIG_INVALID_VALUE),
            ({"id": "Engram Disk"}, ErrorCode.CONFIG_INVALID_VALUE),
        ):
            with self.subTest(change=change):
                data = {"schema_version": 1, "images": [{**image, **change}]}
                self.assert_rejected(parse_local_images_document, data, code)
        data = {"schema_version": 1, "images": [image, image]}
        self.assert_rejected(parse_local_images_document, data, ErrorCode.DUPLICATE_ID)

    def test_half_an_emoji_is_replaced_in_a_name_and_refused_elsewhere(self):
        half = "Lab \ud83d"
        nodes, profile = _json(NODES_PATH), _json(PROFILE_PATH)
        nodes["nodes"][0]["display_name"] = half
        profile["display_name"] = profile["artifact"]["display_name"] = half
        images = _json(LOCAL_IMAGES_PATH)
        images["images"][0]["display_name"] = half
        parsed = parse_profile_document(profile)
        for record in (
            *parse_nodes_document(nodes),
            parsed,
            parsed.artifact,
            parse_local_images_document(images)[0],
        ):
            with self.subTest(type(record).__name__):
                self.assertEqual("Lab ?", record.display_name)

        for parse, path, keys in (
            (parse_nodes_document, NODES_PATH, ("nodes", 0, "management_address")),
            (parse_nodes_document, NODES_PATH, ("nodes", 0, "ssh", "user")),
            (parse_profile_document, PROFILE_PATH, ("runner", "working_directory")),
            (
                parse_profile_document,
                PROFILE_PATH,
                ("runner", "required_environment", "MODEL_REVISION"),
            ),
        ):
            with self.subTest(keys):
                data = _json(path)
                parent = data
                for key in keys[:-1]:
                    parent = parent[key]
                parent[keys[-1]] += "\ud83d"
                self.assert_rejected(parse, data, ErrorCode.CONFIG_INVALID_VALUE)

    def test_a_number_with_too_many_digits_names_the_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "local-images.json"
            path.write_text('{"schema_version": ' + "1" * 5_000 + "}")
            with self.assertRaises(ConfigError) as context:
                load_local_images(path)
        self.assertEqual(ErrorCode.CONFIG_INVALID_JSON, context.exception.code)
        self.assertIn(str(path), str(context.exception))

    def test_a_byte_order_mark_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nodes.json"
            path.write_bytes(b"\xef\xbb\xbf" + NODES_PATH.read_bytes())
            self.assertEqual(load_nodes(NODES_PATH), load_nodes(path))

    def test_a_file_nested_too_deeply_is_a_config_error_naming_the_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "nodes.json")
            path.write_text("[" * 200_000)
            with self.assertRaisesRegex(ConfigError, "nodes.json: .*nested"):
                load_nodes(path)

    def test_a_profile_deleted_after_the_listing_is_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("a", "b"):
                document = _json(PROFILE_PATH) | {"profile_id": name}
                Path(directory, f"{name}.json").write_text(json.dumps(document))

            def delete_the_next_one(path: Path):
                Path(directory, "b.json").unlink(missing_ok=True)
                return load_profile(path)

            with patch("controller.config.load_profile", delete_the_next_one):
                profiles = load_profiles(directory)
        self.assertEqual(["a"], [profile.profile_id for profile in profiles])

    @unittest.skipIf(os.geteuid() == 0, "root has access to everything")
    def test_a_profile_without_access_is_an_error(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        Path(directory, "a.json").write_bytes(PROFILE_PATH.read_bytes())
        self.addCleanup(os.chmod, directory, 0o700)
        os.chmod(directory, 0o600)  # It can still be listed.
        with self.assertRaisesRegex(ConfigError, "a.json: .*cannot be read"):
            load_profiles(directory, allow_empty=True)

    def test_a_profile_whose_folder_goes_away_after_the_listing_is_an_error(self):
        with tempfile.TemporaryDirectory() as parent:
            folder = Path(parent, "profiles")
            folder.mkdir()
            Path(folder, "a.json").write_bytes(PROFILE_PATH.read_bytes())

            def lose_the_folder(path: Path):
                folder.rename(Path(parent, "elsewhere"))
                return load_profile(path)

            with (
                patch("controller.config.load_profile", lose_the_folder),
                self.assertRaisesRegex(ConfigError, "a.json"),
            ):
                load_profiles(folder, allow_empty=True)

    def test_a_file_that_is_not_utf8_is_a_config_error_naming_the_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "local-images.json"
            path.write_bytes('{"display_name": "Größe"}'.encode("latin-1"))
            with self.assertRaises(ConfigError) as context:
                load_local_images(path)
        self.assertEqual(
            str(context.exception),
            f"{path}: must be saved as UTF-8 text (config-invalid-json)",
        )

    def test_duplicate_node_ids_are_rejected(self):
        data = _json(NODES_PATH)
        data["nodes"].append(copy.deepcopy(data["nodes"][0]))
        self.assert_rejected(parse_nodes_document, data, ErrorCode.DUPLICATE_ID)

    def test_profile_directory_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = _json(PROFILE_PATH)
            (root / "a.json").write_text(json.dumps(payload), encoding="utf-8")
            (root / "b.json").write_text(json.dumps(payload), encoding="utf-8")

            self.assert_rejected(load_profiles, root, ErrorCode.DUPLICATE_ID)

    def test_the_leftover_of_a_killed_write_is_no_profile(self):
        payload = PROFILE_PATH.read_text(encoding="utf-8")
        for leftover in ("", payload[:900], payload):
            with (
                self.subTest(size=len(leftover)),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                (root / "a.json").write_text(payload, encoding="utf-8")
                (root / ".a-x1y2z3.json").write_text(leftover, encoding="utf-8")
                self.assertEqual((load_profile(PROFILE_PATH),), load_profiles(root))

    def test_a_missing_profile_directory_counts_as_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing"
            link = Path(directory) / "link"
            link.symlink_to(missing)
            self.assertEqual((), load_profiles(missing, link, allow_empty=True))
            self.assertEqual(1, len(load_profiles(missing, PROFILE_PATH.parent)))

    def test_a_profile_directory_that_cannot_be_listed_is_named(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "profiles"
            root.mkdir(mode=0o300)
            with self.assertRaises(ConfigError) as context:
                load_profiles(root, allow_empty=True)
        self.assertEqual(ErrorCode.CONFIG_FILE_NOT_FOUND, context.exception.code)
        self.assertIn(
            f"{root}: profile directory cannot be read", str(context.exception)
        )

    def test_ssh_port_is_optional_and_bounded(self):
        data = _json(NODES_PATH)
        ssh = data["nodes"][0]["ssh"]
        for port in (1, 2222, 65535):
            ssh["port"] = port
            self.assertEqual(port, parse_nodes_document(data)[0].ssh.port)
        for port in (0, 65536, "22", True, None):
            with self.subTest(port=port):
                ssh["port"] = port
                self.assert_rejected(
                    parse_nodes_document, data, ErrorCode.CONFIG_INVALID_VALUE
                )
        del ssh["port"]
        self.assertEqual(22, parse_nodes_document(data)[0].ssh.port)

    def test_omitted_keys_get_the_defaults_of_the_domain_records(self):
        node = {
            "id": "node",
            "display_name": "Node",
            "ssh": {"address": "192.0.2.1", "user": "user", "key_path": "/key"},
            "management_address": "192.0.2.1",
            "model_roots": ["/models"],
        }
        image = _json(LOCAL_IMAGES_PATH)["images"][0]
        del image["features"]
        server = {"executable_path": "/server"}
        profile = parse_profile_document(
            {
                "schema_version": 1,
                "profile_id": "profile",
                "display_name": "Profile",
                "artifact": {
                    "artifact_id": "model",
                    "display_name": "Model",
                    "format": "gguf",
                    "primary_path": "/model",
                    "required_files": ["/model"],
                },
                "api_alias": "model",
                "backend": "llama.cpp",
                "deployment_mode": "independent",
                "node_count": 1,
                "runner": {
                    "kind": "allowlisted-script",
                    "script_id": "script",
                    "script_path": "/script",
                },
                "endpoint": {"port": 8000},
                "readiness": {
                    "process_identity": {
                        **server,
                        "required_command_fragments": ["/server"],
                    }
                },
                "runtime": {"name": "llama.cpp", **server},
                "safety": {},
            }
        )
        self.assertEqual(1, profile.revision)
        self.assertFalse(profile.readiness.completion_canary.enabled)
        records = [
            profile,
            *parse_nodes_document({"schema_version": 1, "nodes": [node]}),
            *parse_local_images_document({"schema_version": 1, "images": [image]}),
        ]
        self.assertEqual(
            # Required in JSON, so the default of the record never applies.
            ["NodeConfig.model_roots"],
            [name for record in records for name in _non_default_fields(record)],
            "config.py and domain.py have different defaults for these fields",
        )

    def test_auto_recover_needs_a_positive_attempt_budget(self):
        data = _json(PROFILE_PATH)
        data["auto_recover"]["max_attempts"] = 0
        self.assert_rejected(parse_profile_document, data)

    def test_quality_watch_needs_a_floor_and_auto_recover_to_recover(self):
        for name, change in (
            ("no floor", {"enabled": True, "min_acceptance_percent": 0}),
            ("window shorter than a minute", {"window_s": 30}),
            ("recovery without the watch", {"enabled": False, "recover": True}),
            ("recovery without auto_recover", {"enabled": True, "recover": True}),
            (
                "copy probe without the watch",
                {"enabled": False, "copy_probe": {"enabled": True, "lines": ["x"]}},
            ),
            (
                "copy probe without lines",
                {"enabled": True, "copy_probe": {"enabled": True}},
            ),
            (
                "copy probe line with a trailing space",
                {"enabled": True, "copy_probe": {"enabled": True, "lines": ["a "]}},
            ),
            (
                "copy probe token limit above what can be read back",
                {"copy_probe": {"max_tokens": 9_000}},
            ),
            (
                "copy probe line with a line break",
                {"enabled": True, "copy_probe": {"enabled": True, "lines": ["a\nb"]}},
            ),
        ):
            with self.subTest(name):
                data = _json(PROFILE_PATH)
                data["quality_watch"].update(change)
                self.assert_rejected(parse_profile_document, data)

    def test_always_enforced_checks_cannot_be_disabled(self):
        for section, key in (
            ("safety", "require_allowlisted_script"),
            ("safety", "require_script_readable"),
            ("safety", "require_script_syntax_check"),
            ("safety", "stop_conflicts_before_start"),
            ("safety", "verify_process_exit_after_stop"),
            ("safety", "verify_endpoint_closed_after_stop"),
            ("safety", "verify_alias_absent_after_stop"),
            ("safety", "verify_memory_recovery_after_stop"),
            ("readiness", "exact_alias_set"),
            ("runner", "syntax_check"),
        ):
            with self.subTest(key):
                data = _json(PROFILE_PATH)
                data[section][key] = False
                self.assert_rejected(parse_profile_document, data)

    def test_safety_hash_requirement_cannot_be_disabled_in_runner(self):
        data = _json(PROFILE_PATH)
        data["runner"]["require_sha256"] = False
        self.assert_rejected(parse_profile_document, data)

    def test_a_hash_in_upper_case_is_the_same_hash(self):
        # The nodes compare it with the lower-case output of sha256sum.
        data = _json(PROFILE_PATH)
        expected = parse_profile_document(data)
        for section, key in (
            ("runner", "expected_sha256"),
            ("runner", "expected_stop_sha256"),
            ("artifact", "manifest_sha256"),
        ):
            data[section][key] = data[section][key].upper()
        self.assertEqual(expected, parse_profile_document(data))

        images = _json(LOCAL_IMAGES_PATH)
        dockerfile = images["images"][0]["dockerfile"]
        images["images"][0]["files"] = {dockerfile: "AB" * 32}
        image = parse_local_images_document(images)[0]
        self.assertEqual({dockerfile: "ab" * 32}, image.files)

    def test_a_git_commit_in_upper_case_is_the_same_commit(self):
        # The nodes compare it with the lower-case output of git rev-parse.
        data = _json(PROFILE_PATH)
        for value, expected in (
            ("AB" * 20, "ab" * 20),
            ("AB" * 32, "ab" * 32),
            ("Release-A", "Release-A"),  # the text of a recipe commit marker
        ):
            with self.subTest(value=value):
                data["runner"]["expected_recipe_commit"] = value
                runner = parse_profile_document(data).runner
                self.assertEqual(expected, runner.expected_recipe_commit)


if __name__ == "__main__":
    unittest.main()
