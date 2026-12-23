# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Strict, fail-closed parsing of the node, profile and local-image JSON files.

Omitted optional keys get their defaults here, the same as those of the domain
records, so no later code has to guess what an omitted value means.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any, NoReturn

from controller.domain import (
    DEFAULT_SSH_PORT,
    ID_RE,
    LOCAL_IMAGE_FEATURES,
    LOCAL_IMAGE_ID_RE,
    ArtifactFormat,
    AutoRecovery,
    Backend,
    CompletionCanary,
    CopyProbe,
    DeploymentMode,
    EndpointContract,
    ErrorCode,
    LaunchMode,
    LocalImage,
    ModelArtifact,
    ModelProfile,
    NodeConfig,
    NodeSelector,
    PortRange,
    ProcessIdentity,
    ProfileOrigin,
    QualityWatch,
    ReadinessContract,
    RunnerKind,
    RuntimeRequirements,
    SafetyContract,
    ScriptRunner,
    SSHConfig,
)
from controller.paths import is_listed, list_json_files

NODE_SCHEMA_VERSION = 1
PROFILE_SCHEMA_VERSION = 1
LOCAL_IMAGES_SCHEMA_VERSION = 1
# Unlike domain.SHA256_RE, this accepts upper case too.
_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")
_GIT_COMMIT_RE = re.compile(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}")
# Plain names joined by "/"; no segment can be "." or "..".
_RELATIVE_PATH_RE = re.compile(
    r"[A-Za-z0-9_][A-Za-z0-9._-]{0,99}(?:/[A-Za-z0-9_][A-Za-z0-9._-]{0,99}){0,15}\Z"
)
# Half of a character outside the basic plane, such as an emoji. JSON can escape it,
# but UTF-8 cannot encode it, so it fails in a command, a file or an answer.
_LONE_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
_REQUIRED: Any = object()  # sentinel: read the key without a default


class ConfigError(ValueError):
    """A safe, user-facing configuration validation error."""

    def __init__(self, code: ErrorCode, path: str, message: str) -> None:
        self.code = code
        self.path = path
        self.message = message
        super().__init__(f"{path}: {message} ({code.value})")


def _invalid(path: str, message: str) -> NoReturn:
    raise ConfigError(ErrorCode.CONFIG_INVALID_VALUE, path, message)


@contextmanager
def _domain_errors(path: str) -> Iterator[None]:
    """Report a domain record's own invariant failure as an invalid ``path``."""
    try:
        yield
    except ConfigError:
        raise
    except ValueError as exc:
        _invalid(path, str(exc))


def _require_unique_id(value: str, path: str, *, kind: str, seen: set[str]) -> None:
    """Reject an id that is already in ``seen``, then add it."""
    if value in seen:
        raise ConfigError(
            ErrorCode.DUPLICATE_ID, path, f"duplicate {kind} id {value!r}"
        )
    seen.add(value)


def _object(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        _invalid(path, "expected a JSON object")
    return value


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str):
        _invalid(path, "expected a string")
    if not value.strip():
        _invalid(path, "must not be empty")
    if _LONE_SURROGATE_RE.search(value):
        _invalid(path, "contains an incomplete character, such as half an emoji")
    return value


def _display_name(value: Any, path: str) -> str:
    """Return text that is only shown; earlier versions saved half an emoji in it."""
    if isinstance(value, str):
        value = _LONE_SURROGATE_RE.sub("?", value)
    return _string(value, path)


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _invalid(path, "expected a boolean")
    return value


def _integer(
    value: Any, path: str, *, minimum: int | None = None, maximum: int | None = None
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _invalid(path, "expected an integer")
    if minimum is not None and value < minimum:
        _invalid(path, f"must be at least {minimum}")
    if maximum is not None and value > maximum:
        _invalid(path, f"must be at most {maximum}")
    return value


def _items[T](value: Any, path: str, parse: Callable[[Any, str], T]) -> tuple[T, ...]:
    """Parse every element of a JSON array, reporting ``path[index]``."""
    if not isinstance(value, list):
        _invalid(path, "expected a JSON array")
    return tuple(parse(item, f"{path}[{index}]") for index, item in enumerate(value))


def _string_mapping(value: Any, path: str) -> Mapping[str, str]:
    return {
        _string(key, f"{path}.<key>"): _string(item, f"{path}.{key}")
        for key, item in _object(value, path).items()
    }


def _node_environment(value: Any, path: str) -> Mapping[str, Mapping[str, str]]:
    return {
        _id(node_id, f"{path}.<key>"): _string_mapping(overlay, f"{path}.{node_id}")
        for node_id, overlay in _object(value, path).items()
    }


def _matching_string(
    value: Any, path: str, pattern: re.Pattern[str], message: str
) -> str:
    result = _string(value, path)
    if not pattern.fullmatch(result):
        _invalid(path, message)
    return result


def _id(value: Any, path: str) -> str:
    message = "must match lowercase id syntax [a-z0-9][a-z0-9._-]{0,127}"
    return _matching_string(value, path, ID_RE, message)


def _local_image_id(value: Any, path: str) -> str:
    message = "must match [a-z0-9][a-z0-9._-]{0,63}"
    return _matching_string(value, path, LOCAL_IMAGE_ID_RE, message)


def _sha256(value: Any, path: str) -> str:
    """Return the digest in lower case, as ``sha256sum`` prints it on the nodes."""
    message = "must be a 64-character SHA-256 hex digest"
    return _matching_string(value, path, _SHA256_RE, message).lower()


def _recipe_commit(value: Any, path: str) -> str:
    """Return a git commit in lower case, as ``git rev-parse`` prints it.

    Any other text can only match a recipe commit marker and stays as it is.
    """
    text = _string(value, path)
    return text.lower() if _GIT_COMMIT_RE.fullmatch(text) else text


def _relative_path(value: Any, path: str) -> str:
    message = "must be a relative path of plain names, none starting with '.'"
    return _matching_string(value, path, _RELATIVE_PATH_RE, message)


def _absolute_path(value: Any, path: str) -> str:
    result = _string(value, path)
    if not result.startswith("/"):
        _invalid(path, "remote paths must be absolute")
    return result


def _enum[E: Enum](value: Any, path: str, enum_type: type[E]) -> E:
    raw = _string(value, path)
    try:
        return enum_type(raw)
    except ValueError:
        choices = ", ".join(repr(item.value) for item in enum_type)
        _invalid(path, f"must be one of {choices}")


class _Fields:
    """Typed reads from one JSON object whose keys were already checked.

    A read without a default needs a key that was declared required. A default
    applies only when the key is absent: an explicit ``null`` is still validated
    and rejected, except by :meth:`nullable`, which maps it to ``None``.
    """

    def __init__(self, data: Mapping[str, Any], path: str) -> None:
        self._data = data
        self._path = path

    def path(self, key: str) -> str:
        return f"{self._path}.{key}"

    def parse[T](
        self,
        key: str,
        parser: Callable[..., T],
        default: Any = _REQUIRED,
        **options: Any,
    ) -> T:
        value = (
            self._data[key] if default is _REQUIRED else self._data.get(key, default)
        )
        return parser(value, self.path(key), **options)

    def nullable[T](
        self, key: str, parser: Callable[..., T], **options: Any
    ) -> T | None:
        value = self._data.get(key)
        return None if value is None else parser(value, self.path(key), **options)

    def string(self, key: str, default: Any = _REQUIRED) -> str:
        return self.parse(key, _string, default)

    def boolean(self, key: str, default: Any = _REQUIRED) -> bool:
        return self.parse(key, _boolean, default)

    def integer(
        self,
        key: str,
        default: Any = _REQUIRED,
        *,
        minimum: int | None = None,
        maximum: int | None = None,
    ) -> int:
        return self.parse(key, _integer, default, minimum=minimum, maximum=maximum)

    def array[T](
        self, key: str, parse: Callable[[Any, str], T], default: Any = _REQUIRED
    ) -> tuple[T, ...]:
        return self.parse(key, _items, default, parse=parse)

    def strings(self, key: str, default: Any = _REQUIRED) -> tuple[str, ...]:
        return self.array(key, _string, default)

    def enum[E: Enum](
        self, key: str, enum_type: type[E], default: Any = _REQUIRED
    ) -> E:
        return self.parse(key, _enum, default, enum_type=enum_type)


def _missing_key(path: str) -> ConfigError:
    return ConfigError(ErrorCode.CONFIG_MISSING_KEY, path, "required key is missing")


def _strict_object(
    value: Any,
    path: str,
    *,
    required: tuple[str, ...] = (),
    optional: tuple[str, ...] = (),
) -> _Fields:
    """Check a JSON object's keys (fail closed) and return typed reads of it."""
    data = _object(value, path)
    unknown = sorted(set(data).difference(required, optional))
    if unknown:
        raise ConfigError(
            ErrorCode.CONFIG_UNKNOWN_KEY,
            f"{path}.{unknown[0]}",
            "unknown key, configuration is fail-closed",
        )
    missing = sorted(set(required).difference(data))
    if missing:
        raise _missing_key(f"{path}.{missing[0]}")
    return _Fields(data, path)


def _versioned_document(
    value: Any,
    path: str,
    version: int,
    *,
    required: tuple[str, ...],
    optional: tuple[str, ...] = (),
) -> _Fields:
    """Like :func:`_strict_object`, but check ``schema_version`` before all other keys.

    A document of another version is then reported as such, not as unknown keys.
    """
    data = _object(value, path)
    version_path = f"{path}.schema_version"
    if "schema_version" not in data:
        raise _missing_key(version_path)
    if _integer(data["schema_version"], version_path, minimum=1) != version:
        raise ConfigError(
            ErrorCode.CONFIG_SCHEMA_UNSUPPORTED,
            version_path,
            f"only schema version {version} is supported",
        )
    return _strict_object(
        data, path, required=("schema_version", *required), optional=optional
    )


def _parse_port_range(value: Any, path: str) -> PortRange:
    ports = _strict_object(value, path, required=("start", "end"))
    return PortRange(
        ports.integer("start", minimum=1, maximum=65535),
        ports.integer("end", minimum=1, maximum=65535),
    )


def _parse_ssh(value: Any, path: str) -> SSHConfig:
    ssh = _strict_object(
        value,
        path,
        required=("address", "user", "key_path"),
        optional=("connect_timeout_s", "port"),
    )
    return SSHConfig(
        address=ssh.string("address"),
        user=ssh.string("user"),
        key_path=ssh.string("key_path"),
        connect_timeout_s=ssh.integer("connect_timeout_s", 10, minimum=1),
        port=ssh.integer("port", DEFAULT_SSH_PORT, minimum=1, maximum=65535),
    )


def _parse_node(value: Any, path: str, *, seen: set[str]) -> NodeConfig:
    node = _strict_object(
        value,
        path,
        required=("id", "display_name", "ssh", "management_address", "model_roots"),
        optional=("cluster_addresses", "labels", "capabilities", "endpoint_ports"),
    )
    node_id = node.parse("id", _id)
    _require_unique_id(node_id, node.path("id"), kind="node", seen=seen)
    model_roots = node.array("model_roots", _absolute_path)
    if not model_roots:
        _invalid(node.path("model_roots"), "at least one model root is required")
    with _domain_errors(path):
        return NodeConfig(
            schema_version=NODE_SCHEMA_VERSION,
            node_id=node_id,
            display_name=node.parse("display_name", _display_name),
            ssh=node.parse("ssh", _parse_ssh),
            management_address=node.string("management_address"),
            cluster_addresses=node.strings("cluster_addresses", []),
            labels=frozenset(node.strings("labels", [])),
            capabilities=frozenset(node.strings("capabilities", [])),
            model_roots=model_roots,
            endpoint_ports=node.parse(
                "endpoint_ports", _parse_port_range, {"start": 11434, "end": 11434}
            ),
        )


def parse_nodes_document(value: Any) -> tuple[NodeConfig, ...]:
    """Parse a versioned ``nodes`` document into immutable node records."""
    document = _versioned_document(
        value, "nodes", NODE_SCHEMA_VERSION, required=("nodes",)
    )
    nodes = document.array("nodes", partial(_parse_node, seen=set()))
    if not nodes:
        _invalid(document.path("nodes"), "at least one node is required")
    return nodes


def _pinned_files(value: Any, path: str) -> Mapping[str, str]:
    data = _object(value, path)
    if not data:
        _invalid(path, "at least one file is required")
    return {
        _relative_path(name, f"{path}.<key>"): _sha256(digest, f"{path}.{name}")
        for name, digest in data.items()
    }


def _local_image_feature(value: Any, path: str) -> str:
    result = _string(value, path)
    if result not in LOCAL_IMAGE_FEATURES:
        choices = ", ".join(repr(item) for item in sorted(LOCAL_IMAGE_FEATURES))
        _invalid(path, f"must be one of {choices}")
    return result


def _parse_local_image(value: Any, path: str, *, seen: set[str]) -> LocalImage:
    image = _strict_object(
        value,
        path,
        required=(
            "id",
            "display_name",
            "release_tag",
            "base_image",
            "context",
            "dockerfile",
            "files",
        ),
        optional=("features",),
    )
    image_id = image.parse("id", _local_image_id)
    _require_unique_id(image_id, image.path("id"), kind="local image", seen=seen)
    files = image.parse("files", _pinned_files)
    dockerfile = image.parse("dockerfile", _relative_path)
    if dockerfile not in files:
        _invalid(image.path("dockerfile"), "must be one of the pinned files")
    features = image.array("features", _local_image_feature, [])
    return LocalImage(
        image_id=image_id,
        display_name=image.parse("display_name", _display_name),
        release_tag=image.string("release_tag"),
        base_image=image.string("base_image"),
        context=image.parse("context", _relative_path),
        dockerfile=dockerfile,
        files=files,
        features=frozenset(features),
    )


def parse_local_images_document(value: Any) -> tuple[LocalImage, ...]:
    """Parse the operator's versioned ``local_images`` document.

    Only the document's shape is checked here. The recipe builder checks the
    release tag and base image when it pins a runtime, and the files against
    their hashes whenever it reads them.
    """
    document = _versioned_document(
        value, "local_images", LOCAL_IMAGES_SCHEMA_VERSION, required=("images",)
    )
    return document.array("images", partial(_parse_local_image, seen=set()))


def _parse_artifact(value: Any, path: str) -> ModelArtifact:
    artifact = _strict_object(
        value,
        path,
        required=(
            "artifact_id",
            "display_name",
            "format",
            "primary_path",
            "required_files",
        ),
        optional=(
            "quantization",
            "architecture",
            "size_bytes",
            "primary_size_bytes",
            "manifest_sha256",
        ),
    )
    required_files = artifact.array("required_files", _absolute_path)
    with _domain_errors(path):
        return ModelArtifact(
            artifact_id=artifact.parse("artifact_id", _id),
            display_name=artifact.parse("display_name", _display_name),
            format=artifact.enum("format", ArtifactFormat),
            primary_path=artifact.parse("primary_path", _absolute_path),
            required_files=required_files,
            quantization=artifact.nullable("quantization", _string),
            architecture=artifact.nullable("architecture", _string),
            size_bytes=artifact.nullable("size_bytes", _integer, minimum=1),
            primary_size_bytes=artifact.nullable(
                "primary_size_bytes", _integer, minimum=1
            ),
            manifest_sha256=artifact.nullable("manifest_sha256", _sha256),
        )


def _parse_selector(value: Any, path: str) -> NodeSelector:
    selector = _strict_object(
        value,
        path,
        optional=("required_labels", "required_capabilities", "allowed_node_ids"),
    )
    return NodeSelector(
        required_labels=frozenset(selector.strings("required_labels", [])),
        required_capabilities=frozenset(selector.strings("required_capabilities", [])),
        allowed_node_ids=frozenset(selector.array("allowed_node_ids", _id, [])),
    )


def _parse_runner(value: Any, path: str) -> ScriptRunner:
    runner = _strict_object(
        value,
        path,
        required=("kind", "script_id", "script_path"),
        optional=(
            "interpreter",
            "syntax_check",
            "expected_sha256",
            "require_sha256",
            "expected_mode",
            "expected_size_bytes",
            "log_path",
            "stop_script_path",
            "expected_stop_sha256",
            "working_directory",
            "environment_path",
            "required_environment",
            "control_node_id",
            "project_name",
            "container_name",
            "expected_recipe_commit",
            "image_digest",
            "launch_mode",
            "node_environment",
        ),
    )
    expected_sha256 = runner.nullable("expected_sha256", _sha256)
    with _domain_errors(path):
        return ScriptRunner(
            kind=runner.enum("kind", RunnerKind),
            script_id=runner.parse("script_id", _id),
            script_path=runner.parse("script_path", _absolute_path),
            interpreter=runner.string("interpreter", "bash"),
            syntax_check=runner.boolean("syntax_check", True),
            expected_sha256=expected_sha256,
            require_sha256=runner.boolean("require_sha256", False),
            expected_mode=runner.nullable("expected_mode", _string),
            expected_size_bytes=runner.nullable(
                "expected_size_bytes", _integer, minimum=1
            ),
            log_path=runner.nullable("log_path", _absolute_path),
            stop_script_path=runner.nullable("stop_script_path", _absolute_path),
            expected_stop_sha256=runner.nullable("expected_stop_sha256", _sha256),
            working_directory=runner.nullable("working_directory", _absolute_path),
            environment_path=runner.nullable("environment_path", _absolute_path),
            required_environment=runner.parse(
                "required_environment", _string_mapping, {}
            ),
            control_node_id=runner.nullable("control_node_id", _id),
            project_name=runner.nullable("project_name", _string),
            container_name=runner.nullable("container_name", _string),
            expected_recipe_commit=runner.nullable(
                "expected_recipe_commit", _recipe_commit
            ),
            image_digest=runner.nullable("image_digest", _string),
            launch_mode=runner.enum(
                "launch_mode", LaunchMode, LaunchMode.HEAD_SCRIPT.value
            ),
            node_environment=runner.parse("node_environment", _node_environment, {}),
        )


def _parse_endpoint(value: Any, path: str) -> EndpointContract:
    endpoint = _strict_object(
        value,
        path,
        required=("port",),
        optional=(
            "health_path",
            "models_path",
            "completion_path",
            "host_source",
            "scheme",
        ),
    )
    with _domain_errors(path):
        return EndpointContract(
            port=endpoint.integer("port", minimum=1, maximum=65535),
            health_path=endpoint.string("health_path", "/health"),
            models_path=endpoint.string("models_path", "/v1/models"),
            completion_path=endpoint.string("completion_path", "/v1/chat/completions"),
            host_source=endpoint.string("host_source", "management-address"),
            scheme=endpoint.string("scheme", "http"),
        )


def _parse_readiness(
    value: Any, path: str, endpoint: EndpointContract, expected_alias: str
) -> ReadinessContract:
    readiness = _strict_object(
        value,
        path,
        required=("process_identity",),
        optional=(
            "expected_alias",
            "expected_health_status",
            "exact_alias_set",
            "startup_timeout_s",
            "poll_interval_s",
            "completion_canary",
        ),
    )
    process = readiness.parse(
        "process_identity",
        _strict_object,
        required=("executable_path", "required_command_fragments"),
    )
    canary = readiness.parse(
        "completion_canary",
        _strict_object,
        {},
        optional=("enabled", "timeout_s", "max_tokens", "prompt"),
    )
    with _domain_errors(path):
        return ReadinessContract(
            process=ProcessIdentity(
                executable_path=process.parse("executable_path", _absolute_path),
                required_command_fragments=process.strings(
                    "required_command_fragments"
                ),
            ),
            endpoint=endpoint,
            expected_alias=readiness.string("expected_alias", expected_alias),
            expected_health_status=readiness.integer("expected_health_status", 200),
            exact_alias_set=readiness.boolean("exact_alias_set", True),
            startup_timeout_s=readiness.integer("startup_timeout_s", 420, minimum=1),
            poll_interval_s=readiness.integer("poll_interval_s", 2, minimum=1),
            completion_canary=CompletionCanary(
                enabled=canary.boolean("enabled", False),
                timeout_s=canary.integer("timeout_s", 30, minimum=1),
                max_tokens=canary.integer("max_tokens", 32, minimum=1),
                prompt=canary.string("prompt", "Say OK."),
            ),
        )


def _parse_runtime(value: Any, path: str) -> RuntimeRequirements:
    runtime = _strict_object(
        value,
        path,
        required=("name", "executable_path"),
        optional=(
            "build_revision",
            "build_commit",
            "compiler",
            "architecture",
            "required_features",
            "required_command_fragments",
            "source_of_truth",
        ),
    )
    with _domain_errors(path):
        return RuntimeRequirements(
            name=runtime.string("name"),
            executable_path=runtime.parse("executable_path", _absolute_path),
            build_revision=runtime.nullable("build_revision", _string),
            build_commit=runtime.nullable("build_commit", _string),
            compiler=runtime.nullable("compiler", _string),
            architecture=runtime.nullable("architecture", _string),
            required_features=runtime.strings("required_features", []),
            required_command_fragments=runtime.strings(
                "required_command_fragments", []
            ),
            source_of_truth=runtime.string("source_of_truth", "allowlisted-script"),
        )


def _parse_safety(value: Any, path: str) -> SafetyContract:
    safety = _strict_object(
        value,
        path,
        optional=(
            "require_allowlisted_script",
            "require_script_readable",
            "require_script_syntax_check",
            "require_script_hash",
            "stop_conflicts_before_start",
            "verify_process_exit_after_stop",
            "verify_endpoint_closed_after_stop",
            "verify_alias_absent_after_stop",
            "verify_memory_recovery_after_stop",
            "minimum_free_memory_mib_before_start",
            "minimum_free_memory_mib_after_stop",
            "maximum_swap_used_mib",
            "recovery_timeout_s",
            "required_invariant_ids",
        ),
    )
    with _domain_errors(path):
        return SafetyContract(
            require_allowlisted_script=safety.boolean(
                "require_allowlisted_script", True
            ),
            require_script_readable=safety.boolean("require_script_readable", True),
            require_script_syntax_check=safety.boolean(
                "require_script_syntax_check", True
            ),
            require_script_hash=safety.boolean("require_script_hash", False),
            stop_conflicts_before_start=safety.boolean(
                "stop_conflicts_before_start", True
            ),
            verify_process_exit_after_stop=safety.boolean(
                "verify_process_exit_after_stop", True
            ),
            verify_endpoint_closed_after_stop=safety.boolean(
                "verify_endpoint_closed_after_stop", True
            ),
            verify_alias_absent_after_stop=safety.boolean(
                "verify_alias_absent_after_stop", True
            ),
            verify_memory_recovery_after_stop=safety.boolean(
                "verify_memory_recovery_after_stop", True
            ),
            minimum_free_memory_mib_before_start=safety.integer(
                "minimum_free_memory_mib_before_start", 16_384, minimum=0
            ),
            minimum_free_memory_mib_after_stop=safety.integer(
                "minimum_free_memory_mib_after_stop", 16_384, minimum=0
            ),
            maximum_swap_used_mib=safety.integer(
                "maximum_swap_used_mib", 1_024, minimum=0
            ),
            recovery_timeout_s=safety.integer("recovery_timeout_s", 120, minimum=1),
            required_invariant_ids=frozenset(
                safety.strings("required_invariant_ids", [])
            ),
        )


def _parse_auto_recover(value: Any, path: str) -> AutoRecovery:
    policy = _strict_object(
        value, path, optional=("enabled", "max_attempts", "window_s", "backoff_s")
    )
    with _domain_errors(path):
        return AutoRecovery(
            enabled=policy.boolean("enabled", False),
            max_attempts=policy.integer("max_attempts", 3, minimum=1),
            window_s=policy.integer("window_s", 21_600, minimum=1),
            backoff_s=policy.integer("backoff_s", 300, minimum=0),
        )


def _parse_copy_probe(value: Any, path: str) -> CopyProbe:
    probe = _strict_object(
        value,
        path,
        optional=(
            "enabled",
            "lines",
            "interval_s",
            "consecutive_failures",
            "timeout_s",
            "max_tokens",
        ),
    )
    with _domain_errors(path):
        return CopyProbe(
            enabled=probe.boolean("enabled", False),
            lines=probe.strings("lines", []),
            interval_s=probe.integer("interval_s", 600, minimum=60),
            consecutive_failures=probe.integer("consecutive_failures", 2, minimum=1),
            timeout_s=probe.integer("timeout_s", 300, minimum=1),
            max_tokens=probe.integer("max_tokens", 3_000, minimum=1, maximum=8_192),
        )


def _parse_quality_watch(value: Any, path: str) -> QualityWatch:
    watch = _strict_object(
        value,
        path,
        optional=(
            "enabled",
            "min_acceptance_percent",
            "window_s",
            "consecutive_windows",
            "min_draft_tokens",
            "recover",
            "hold_s",
            "copy_probe",
        ),
    )
    with _domain_errors(path):
        return QualityWatch(
            enabled=watch.boolean("enabled", False),
            min_acceptance_percent=watch.integer(
                "min_acceptance_percent", 0, minimum=0, maximum=99
            ),
            window_s=watch.integer("window_s", 300, minimum=60),
            consecutive_windows=watch.integer("consecutive_windows", 2, minimum=1),
            min_draft_tokens=watch.integer("min_draft_tokens", 2_000, minimum=1),
            recover=watch.boolean("recover", False),
            hold_s=watch.integer("hold_s", 600, minimum=0),
            copy_probe=watch.parse("copy_probe", _parse_copy_probe, {}),
        )


def parse_profile_document(value: Any) -> ModelProfile:
    """Parse one complete versioned model profile."""
    profile = _versioned_document(
        value,
        "profile",
        PROFILE_SCHEMA_VERSION,
        required=(
            "profile_id",
            "display_name",
            "artifact",
            "api_alias",
            "backend",
            "deployment_mode",
            "node_count",
            "runner",
            "endpoint",
            "readiness",
            "runtime",
            "safety",
        ),
        optional=(
            "revision",
            "node_selector",
            "origin",
            "provenance",
            "auto_recover",
            "quality_watch",
        ),
    )
    profile_id = profile.parse("profile_id", _id)
    api_alias = profile.string("api_alias")
    endpoint = profile.parse("endpoint", _parse_endpoint)
    readiness = profile.parse(
        "readiness", _parse_readiness, endpoint=endpoint, expected_alias=api_alias
    )
    with _domain_errors("profile"):
        return ModelProfile(
            schema_version=PROFILE_SCHEMA_VERSION,
            profile_id=profile_id,
            revision=profile.integer("revision", 1, minimum=1),
            display_name=profile.parse("display_name", _display_name),
            artifact=profile.parse("artifact", _parse_artifact),
            api_alias=api_alias,
            backend=profile.enum("backend", Backend),
            deployment_mode=profile.enum("deployment_mode", DeploymentMode),
            node_count=profile.integer("node_count", minimum=1),
            node_selector=profile.parse("node_selector", _parse_selector, {}),
            runner=profile.parse("runner", _parse_runner),
            endpoint=endpoint,
            readiness=readiness,
            runtime=profile.parse("runtime", _parse_runtime),
            safety=profile.parse("safety", _parse_safety),
            origin=profile.enum("origin", ProfileOrigin, ProfileOrigin.REVIEWED.value),
            provenance=profile.parse("provenance", _string_mapping, {}),
            auto_recover=profile.parse("auto_recover", _parse_auto_recover, {}),
            quality_watch=profile.parse("quality_watch", _parse_quality_watch, {}),
        )


def _file_error(path: str | Path, message: str) -> ConfigError:
    return ConfigError(ErrorCode.CONFIG_FILE_NOT_FOUND, str(path), message)


def _load_json(path: Path) -> Any:
    try:
        # Windows editors may start the file with a byte order mark.
        raw = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise _file_error(path, "configuration file does not exist") from None
    except OSError as exc:
        raise _file_error(path, f"configuration file cannot be read: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ConfigError(
            ErrorCode.CONFIG_INVALID_JSON, str(path), "must be saved as UTF-8 text"
        ) from exc
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigError(
            ErrorCode.CONFIG_INVALID_JSON,
            str(path),
            f"invalid JSON at line {exc.lineno}, column {exc.colno}",
        ) from exc
    except ValueError as exc:
        raise ConfigError(
            ErrorCode.CONFIG_INVALID_JSON, str(path), "a number has too many digits"
        ) from exc
    except RecursionError:
        raise ConfigError(
            ErrorCode.CONFIG_INVALID_JSON, str(path), "the JSON is nested too deeply"
        ) from None


def nodes_file_exists(path: Path) -> bool:
    """Whether the nodes document exists; fail if its folder cannot be read.

    ``Path.exists`` calls such a file missing on Python 3.14, and always one whose
    link leads nowhere, for example to a volume that is not mounted.
    """
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise _file_error(
            path.parent, f"configuration folder cannot be read: {exc.strerror}"
        ) from exc
    return True


def load_nodes(path: str | Path) -> tuple[NodeConfig, ...]:
    """Read and validate one nodes document."""
    return parse_nodes_document(_load_json(Path(path)))


def load_local_images(path: str | Path) -> tuple[LocalImage, ...]:
    """Read the operator's local images; a missing file lists none."""
    path = Path(path)
    if not path.exists():
        return ()
    return parse_local_images_document(_load_json(path))


def load_profile(path: str | Path) -> ModelProfile:
    """Read and validate one profile JSON file."""
    return parse_profile_document(_load_json(Path(path)))


def load_profiles(
    directory: str | Path, *more: str | Path, allow_empty: bool = False
) -> tuple[ModelProfile, ...]:
    """Load the JSON profiles of all directories and reject duplicate ids.

    Directories are read in the given order, each in lexical order. With
    ``allow_empty`` a missing directory counts as empty: a freshly onboarded
    cluster has no profile yet.
    """
    paths: list[Path] = []
    for root in map(Path, (directory, *more)):
        try:
            paths.extend(list_json_files(root))
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise _file_error(root, f"profile directory cannot be read: {exc}") from exc
    if not paths and not allow_empty:
        raise _file_error(directory, "profile directory contains no JSON profiles")
    profiles: list[ModelProfile] = []
    seen: set[str] = set()
    for path in paths:
        try:
            profile = load_profile(path)
        except ConfigError:
            if is_listed(path):
                raise
            # Deleted since the listing, for example together with its recipe.
            continue
        _require_unique_id(profile.profile_id, str(path), kind="profile", seen=seen)
        profiles.append(profile)
    return tuple(profiles)
