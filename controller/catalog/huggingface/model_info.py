# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Model metadata from the Hugging Face Hub, pinned to one commit.

Reads two untrusted documents from ``huggingface.co``: the model API and, at the
40-hex commit it resolved, ``config.json``. A token is sent only as an
``Authorization`` header and never appears in a result, warning or error.
"""

from __future__ import annotations

import re
import urllib.parse
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any, TypeGuard

from controller.catalog import http
from controller.catalog.http import CatalogError
from controller.catalog.huggingface.links import HFReference, check_repo_part
from controller.domain import COMMIT_RE

HF_API_ROOT = "https://huggingface.co"
GIB = 1024**3
LARGE_DOWNLOAD_BYTES = 100 * GIB
MODEL_API_MAX_BYTES = 8 * 1024 * 1024
CONFIG_MAX_BYTES = 1024 * 1024
MAX_FILE_BYTES = 2**50
MAX_PARAMETER_COUNT = 10**15
MAX_CONTEXT_LENGTH = 2**30
MAX_CONFIG_COUNT = 2**16

_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_ARCHITECTURE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_DTYPE_RE = re.compile(r"^[A-Za-z0-9_]{1,32}$")
_LICENSE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,63}$")
_PYTORCH_BIN_RE = re.compile(r"^pytorch_model(?:-\d{1,5}-of-\d{1,5})?\.bin$")
_WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".bin", ".pth", ".pt")
# The config keys vLLM reads for these counts, in its order.
_ROUTED_EXPERT_KEYS = (
    "num_experts",
    "moe_num_experts",
    "n_routed_experts",
    "num_local_experts",
)
_KV_HEAD_KEYS = (
    "n_head_kv",
    "num_kv_heads",
    "num_key_value_heads",
    "multi_query_group_num",
    "num_attention_groups",
)
_ACCESS_REMEDIATION = (
    "Accept the model's terms on huggingface.co with the account that owns "
    "the token, set HF_TOKEN for the controller so it can read config.json, "
    "and run `hf auth login` on every Spark node so the weights can be "
    "downloaded there."
)


@dataclass(frozen=True)
class WeightFile:
    """One weight file chosen for download and size estimates."""

    name: str
    size_bytes: int


@dataclass(frozen=True)
class HFModelInfo:
    """Hub metadata pinned to ``revision``, the commit the Hub resolved.

    ``requires_remote_code`` means a config declares ``auto_map``: the repository
    ships modelling code that vLLM would need ``--trust-remote-code`` for. The
    expert, head and Engram layer counts come from the text model's config; the
    expert and head counts bound how many ranks can share the model.
    ``routed_expert_bytes`` and ``engram_table_bytes`` are ``None`` until
    ``fetch_tensor_split`` reads them.
    """

    repo_id: str
    revision: str
    requested_revision: str
    gated: bool
    private: bool
    license: str | None
    pipeline_tag: str | None
    library_name: str | None
    architectures: tuple[str, ...]
    model_type: str | None
    max_position_embeddings: int | None
    torch_dtype: str | None
    quantization: str | None
    parameter_count: int | None
    weight_format: str
    weight_files: tuple[WeightFile, ...]
    weight_bytes: int
    total_bytes: int
    file_count: int
    warnings: tuple[str, ...]
    requires_remote_code: bool = False
    routed_experts: int | None = None
    attention_heads: int | None = None
    kv_heads: int | None = None
    engram_layers: int | None = None
    routed_expert_bytes: int | None = None
    engram_table_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Every field as the API returns it, with lists for the tuples."""
        fields = asdict(self)
        for name in ("architectures", "weight_files", "warnings"):
            fields[name] = list(fields[name])
        return fields


def shape_error(detail: str) -> CatalogError:
    """The error for a Hub document that fails validation."""
    return CatalogError(
        "upstream_unavailable",
        f"Hugging Face returned unusable model metadata: {detail}.",
        "Retry later. If this persists, inspect the repository on huggingface.co.",
    )


def _model_api_error(
    exc: CatalogError, ref: HFReference, has_token: bool
) -> CatalogError:
    """``exc`` as a missing or gated model if that is what the Hub reported."""
    repo = ref.repo_id
    if exc.code == "not_found":
        if exc.upstream_code == "RevisionNotFound" and ref.revision is not None:
            message = f"Revision {ref.revision!r} does not exist in {repo}."
            remediation = "Check the branch, tag or commit in the link."
        else:
            message = f"Hugging Face has no model named {repo}."
            remediation = "Check the organization and model name in the link."
        code = "model_not_found"
    elif exc.code == "upstream_unauthorized":
        if exc.upstream_code == "GatedRepo" or exc.status == 403 or has_token:
            code = "model_gated"
            message = f"Hugging Face denied access to {repo}."
            remediation = _ACCESS_REMEDIATION
        else:
            # Without a token the Hub answers 401 for a missing repository, too.
            code = "model_not_found"
            message = f"{repo} does not exist or is private."
            remediation = (
                "Check the link. For a private repository, set HF_TOKEN for the "
                "controller and run `hf auth login` on every Spark node."
            )
    else:
        return exc
    return CatalogError(
        code, message, remediation, status=exc.status, upstream_code=exc.upstream_code
    )


def _bool_field(data: Mapping[str, Any], key: str) -> bool:
    value = data.get(key)
    if value is None or value is False:
        return False
    if value is True:
        return True
    if key == "gated" and isinstance(value, str) and value.strip():
        return True  # The Hub reports gated repositories as "auto" or "manual".
    raise shape_error(f"{key!r} has an unexpected type")


def _is_safe_file_name(name: Any) -> TypeGuard[str]:
    if not isinstance(name, str) or not 1 <= len(name) <= 1024:
        return False
    if name.startswith("/") or "\\" in name:
        return False
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in name):
        return False
    return all(segment not in ("", ".", "..") for segment in name.split("/"))


def _listed_files(data: Mapping[str, Any]) -> list[WeightFile]:
    raw = data.get("siblings")
    if not isinstance(raw, list):
        raise shape_error("the file listing is missing")
    files: list[WeightFile] = []
    for item in raw:
        if not isinstance(item, dict):
            raise shape_error("a file entry is not an object")
        name = item.get("rfilename")
        size = item.get("size")
        if not _is_safe_file_name(name):
            raise shape_error("a file entry has an unsafe or missing name")
        if not http.is_int(size) or not 0 <= size <= MAX_FILE_BYTES:
            raise shape_error("a file entry has a missing or implausible size")
        files.append(WeightFile(name=name, size_bytes=size))
    return files


def format_gib(value: int) -> str:
    return f"{value / GIB:.1f} GiB"


def _display_folder(name: str) -> str:
    folder = re.sub(r"[^A-Za-z0-9._-]", "_", name.split("/", 1)[0])[:32]
    return f"{folder}/"


def _select_safetensors(
    files: list[WeightFile], safetensors: list[WeightFile], warnings: list[str]
) -> list[WeightFile]:
    """The top-level ``safetensors`` files that vLLM loads."""
    sharded = [item for item in safetensors if not item.name.startswith("consolidated")]
    chosen = safetensors
    if sharded and len(sharded) < len(safetensors):
        chosen = sharded
        warnings.append(
            "Ignored duplicate Mistral-format consolidated*.safetensors; sizes "
            "count only the Hugging Face-format shards that vLLM loads."
        )
    elif not sharded:
        warnings.append(
            "Only Mistral-native consolidated*.safetensors weights are present; "
            "the recipe must use vLLM's Mistral config and load formats."
        )
    nested = [
        item
        for item in files
        if "/" in item.name and item.name.endswith(_WEIGHT_SUFFIXES)
    ]
    if nested:
        folders = ", ".join(sorted({_display_folder(item.name) for item in nested})[:4])
        warnings.append(
            f"Ignored {len(nested)} weight-like file(s) in subdirectories "
            f"({folders}); vLLM loads only the top-level safetensors."
        )
    has_index = any(
        "/" not in item.name and item.name.endswith(".safetensors.index.json")
        for item in files
    )
    if len(chosen) > 1 and not has_index:
        warnings.append(
            "Sharded safetensors weights have no *.safetensors.index.json; "
            "vLLM may not load them."
        )
    return chosen


def _select_weights(
    files: list[WeightFile], warnings: list[str]
) -> tuple[str, list[WeightFile]]:
    """The weight format of a repository and the files that hold the weights."""
    top_level = [item for item in files if "/" not in item.name]
    safetensors = [item for item in top_level if item.name.endswith(".safetensors")]
    if safetensors:
        return "safetensors", _select_safetensors(files, safetensors, warnings)
    gguf = [item for item in files if item.name.endswith(".gguf")]
    if gguf:
        warnings.append(
            "GGUF-only repository: the vLLM recipe does not support GGUF; "
            "choose a safetensors repository."
        )
        if len(gguf) > 1:
            warnings.append(
                f"Weight size sums all {len(gguf)} GGUF files, which usually "
                "hold several alternative quantizations."
            )
        return "gguf", gguf
    pytorch_bin = [item for item in top_level if _PYTORCH_BIN_RE.fullmatch(item.name)]
    if pytorch_bin:
        warnings.append(
            "Only legacy pytorch_model*.bin (pickle) weights are present; "
            "prefer a safetensors repository."
        )
        return "pytorch-bin", pytorch_bin
    warnings.append(
        "No loadable top-level weights (safetensors, GGUF or "
        "pytorch_model*.bin) were found."
    )
    return "unknown", []


def _token_field(
    value: Any, pattern: re.Pattern[str], malformed: list[str], label: str
) -> str | None:
    """``value`` if it matches ``pattern``; else ``None``, noted in ``malformed``."""
    if value is None:
        return None
    if isinstance(value, str) and pattern.fullmatch(value.strip()):
        return value.strip()
    malformed.append(label)
    return None


def _license(card: Any, malformed: list[str]) -> str | None:
    if card is None:
        return None
    if not isinstance(card, dict):
        malformed.append("cardData")
        return None
    value = card.get("license")
    if isinstance(value, list):
        names = [
            item.strip()
            for item in value
            if isinstance(item, str) and _LICENSE_RE.fullmatch(item.strip())
        ]
        if len(names) != len(value):
            malformed.append("license")
        return ", ".join(names[:4]) or None
    result = _token_field(value, _LICENSE_RE, malformed, "license")
    if result == "other":
        name = card.get("license_name")
        if isinstance(name, str) and _LICENSE_RE.fullmatch(name.strip()):
            return name.strip()
    return result


def _bounded_int(value: Any, maximum: int) -> int | None:
    return value if http.is_int(value) and 0 < value <= maximum else None


def _first_count(
    candidates: Iterable[tuple[str, Any]], maximum: int, malformed: list[str]
) -> int | None:
    """The first valid count; labels of unusable values go to ``malformed``."""
    for label, value in candidates:
        if value is None:
            continue
        count = _bounded_int(value, maximum)
        if count is not None:
            return count
        malformed.append(label)
    return None


def _section(data: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """The object at ``key``, or an empty one if there is none."""
    value = data.get(key)
    return value if isinstance(value, dict) else {}


def _parameter_count(data: Mapping[str, Any], malformed: list[str]) -> int | None:
    for key in ("safetensors", "gguf"):
        if data.get(key) is None:
            continue
        count = _bounded_int(_section(data, key).get("total"), MAX_PARAMETER_COUNT)
        if count is not None:
            return count
        malformed.append(f"{key}.total")
    return None


def _context_length(
    config: Mapping[str, Any], data: Mapping[str, Any], malformed: list[str]
) -> int | None:
    text_config = _section(config, "text_config")
    candidates = [
        ("max_position_embeddings", config.get("max_position_embeddings")),
        (
            "text_config.max_position_embeddings",
            text_config.get("max_position_embeddings"),
        ),
        ("max_seq_len", config.get("max_seq_len")),
        ("seq_length", config.get("seq_length")),
        ("n_positions", config.get("n_positions")),
        ("gguf.context_length", _section(data, "gguf").get("context_length")),
    ]
    return _first_count(candidates, MAX_CONTEXT_LENGTH, malformed)


def _text_config(config: Mapping[str, Any]) -> tuple[Mapping[str, Any], str]:
    """The text model's config, as vLLM reads it, and its key prefix."""
    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        return text_config, "text_config."
    return config, ""


def _text_count(
    config: Mapping[str, Any], keys: tuple[str, ...], malformed: list[str]
) -> int | None:
    """The first of ``keys`` set in the text model's config; 0 means unset."""
    source, prefix = _text_config(config)
    candidates = [
        (prefix + key, source.get(key)) for key in keys if source.get(key) != 0
    ]
    return _first_count(candidates, MAX_CONFIG_COUNT, malformed)


def _engram_layers(config: Mapping[str, Any], malformed: list[str]) -> int | None:
    """How many layers the text model's ``engram_layer_ids`` lists."""
    source, prefix = _text_config(config)
    layers = source.get("engram_layer_ids")
    if layers is None or layers == []:
        return None
    if (
        isinstance(layers, list)
        and len(layers) <= MAX_CONFIG_COUNT
        and all(
            http.is_int(layer) and 0 <= layer < MAX_CONFIG_COUNT for layer in layers
        )
    ):
        return len(layers)
    malformed.append(prefix + "engram_layer_ids")
    return None


def _dtype(config: Mapping[str, Any], malformed: list[str]) -> str | None:
    for source in (config, _section(config, "text_config")):
        for key in ("torch_dtype", "dtype"):
            value = _token_field(source.get(key), _DTYPE_RE, malformed, key)
            if value is not None:
                return value
    return None


def _quantization(
    configs: tuple[Mapping[str, Any], ...], malformed: list[str]
) -> str | None:
    for config in configs:
        for key in ("quantization_config", "compression_config"):
            section = config.get(key)
            if section is None:
                continue
            if not isinstance(section, dict):
                malformed.append(key)
                continue
            method = _token_field(
                section.get("quant_method"), _TOKEN_RE, malformed, f"{key}.quant_method"
            )
            if method is not None:
                return method.lower()
    return None


def _architectures(
    configs: tuple[Mapping[str, Any], ...], malformed: list[str]
) -> tuple[str, ...]:
    for config in configs:
        value = config.get("architectures")
        if value is None:
            continue
        if not isinstance(value, list):
            malformed.append("architectures")
            continue
        names = tuple(
            item
            for item in value[:16]
            if isinstance(item, str) and _ARCHITECTURE_RE.fullmatch(item)
        )
        if len(names) != len(value):
            malformed.append("architectures")
        if names:
            return names
    return ()


def _model_type(
    configs: tuple[Mapping[str, Any], ...], malformed: list[str]
) -> str | None:
    for config in configs:
        value = _token_field(
            config.get("model_type"), _TOKEN_RE, malformed, "model_type"
        )
        if value is not None:
            return value
    return None


def auth_headers(token: str | None) -> dict[str, str] | None:
    """The request headers for an optional Hugging Face token."""
    if token is None:
        return None
    return http.bearer_header(token, service="Hugging Face", env_name="HF_TOKEN")


def file_url(repo_id: str, sha: str, name: str) -> str:
    """Where the Hub serves the repository file ``name`` at commit ``sha``."""
    repo = urllib.parse.quote(repo_id, safe="/")
    return f"{HF_API_ROOT}/{repo}/resolve/{sha}/{urllib.parse.quote(name)}"


def _model_api_url(ref: HFReference) -> str:
    url = f"{HF_API_ROOT}/api/models/{urllib.parse.quote(ref.repo_id)}"
    if ref.revision is not None:
        url += f"/revision/{urllib.parse.quote(ref.revision, safe='')}"
    return f"{url}?blobs=true"


def _canonical_repo_id(
    data: Mapping[str, Any], ref: HFReference, warnings: list[str]
) -> str:
    raw = data.get("id", data.get("modelId"))
    if not isinstance(raw, str) or raw.count("/") != 1:
        raise shape_error("the repository id is missing")
    org, name = raw.split("/")
    try:
        check_repo_part(org, "organization")
        check_repo_part(name, "model name")
    except CatalogError:
        raise shape_error("the repository id is not a valid model id") from None
    if raw.lower() != ref.repo_id.lower():
        warnings.append(
            f"Hugging Face redirected {ref.repo_id} to {raw}; the canonical id is used."
        )
    return raw


def _resolved_commit(data: Mapping[str, Any], ref: HFReference) -> str:
    """The commit the Hub resolved, which must equal a requested full commit."""
    sha = data.get("sha")
    if not isinstance(sha, str) or not COMMIT_RE.fullmatch(sha):
        raise shape_error("the resolved commit is not a 40-hex lowercase sha")
    requested = (ref.revision or "").lower()
    if COMMIT_RE.fullmatch(requested) and sha != requested:
        raise shape_error("the resolved commit does not match the requested one")
    return sha


def _embedded_config(data: Mapping[str, Any]) -> dict[str, Any]:
    """The excerpt of ``config.json`` that the model API repeats."""
    config = data.get("config")
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise shape_error("the embedded config is not an object")
    return config


def _fetch_config(
    get_json: Callable[..., Any],
    url: str,
    headers: dict[str, str] | None,
    gated: bool,
    warnings: list[str],
) -> dict[str, Any]:
    """Fetch ``config.json``; empty, with a warning, if the gate or a CDN hides it."""
    try:
        config = get_json(url, headers=headers, max_bytes=CONFIG_MAX_BYTES)
    except CatalogError as exc:
        if exc.code == "upstream_unauthorized" and gated:
            warnings.append(
                "config.json is behind the model gate; context length is "
                "unknown until HF_TOKEN for an account with accepted access is "
                "configured."
            )
            return {}
        if exc.code == "upstream_unauthorized":
            raise CatalogError(
                "model_gated",
                "Hugging Face denied access to the model's config.json.",
                _ACCESS_REMEDIATION,
                status=exc.status,
                upstream_code=exc.upstream_code,
            ) from None
        if exc.code == "host_not_allowed":
            warnings.append(
                "config.json is served from a CDN host outside the catalog "
                "allowlist; context length is unknown."
            )
            return {}
        if exc.code == "not_found":
            raise shape_error(
                "config.json is listed but missing at the resolved commit"
            ) from None
        raise
    if not isinstance(config, dict):
        raise shape_error("config.json is not an object")
    return config


def _operator_warnings(
    *, requires_remote_code: bool, gated: bool, private: bool, total_bytes: int
) -> list[str]:
    """What the operator must review or prepare before the nodes can use the model."""
    warnings: list[str] = []
    if requires_remote_code:
        warnings.append(
            "config.json declares auto_map custom code; vLLM may need "
            "--trust-remote-code. Review the repository's Python files before "
            "enabling it."
        )
    if gated:
        warnings.append(
            "Gated model: accept its terms on huggingface.co and run "
            "`hf auth login` on every Spark node before downloading."
        )
    if private:
        warnings.append(
            "Private repository: every Spark node needs a Hugging Face token "
            "with read access."
        )
    if total_bytes >= LARGE_DOWNLOAD_BYTES:
        warnings.append(
            f"Large download: {format_gib(total_bytes)} in total; every node that "
            "serves the model needs a local copy."
        )
    return warnings


def fetch_model_info(
    ref: HFReference,
    *,
    token: str | None = None,
    get_json: Callable[..., Any] = http.get_json,
) -> HFModelInfo:
    """Fetch Hub metadata for ``ref`` pinned to the commit the Hub resolved.

    A malformed optional field becomes ``None`` and is named in a warning. A gated
    model whose ``config.json`` is refused is still returned, with a warning.

    Raises:
        CatalogError: ``invalid_token``, ``model_not_found`` (also for a disabled
            repository), ``model_gated``, ``upstream_unavailable`` for unusable
            required fields, or a transport error from ``get_json``.

    """
    headers = auth_headers(token)
    try:
        data = get_json(
            _model_api_url(ref), headers=headers, max_bytes=MODEL_API_MAX_BYTES
        )
    except CatalogError as exc:
        raise _model_api_error(exc, ref, token is not None) from None
    if not isinstance(data, dict):
        raise shape_error("the response is not an object")

    warnings: list[str] = []
    malformed: list[str] = []
    repo_id = _canonical_repo_id(data, ref, warnings)
    sha = _resolved_commit(data, ref)
    gated = _bool_field(data, "gated")
    private = _bool_field(data, "private")
    if data.get("disabled") is True:
        raise CatalogError(
            "model_not_found",
            f"{repo_id} has been disabled on Hugging Face.",
            "Choose another repository.",
        )
    files = _listed_files(data)
    weight_format, weights = _select_weights(files, warnings)
    embedded_config = _embedded_config(data)
    config: dict[str, Any] = {}
    if any(item.name == "config.json" for item in files):
        config_url = file_url(repo_id, sha, "config.json")
        config = _fetch_config(get_json, config_url, headers, gated, warnings)
    elif weight_format != "gguf":
        warnings.append(
            "No config.json at the repository root; architecture details come "
            "from Hub metadata only."
        )
    configs = (config, embedded_config)
    requires_remote_code = any("auto_map" in item for item in configs)
    total_bytes = sum(item.size_bytes for item in files)
    warnings += _operator_warnings(
        requires_remote_code=requires_remote_code,
        gated=gated,
        private=private,
        total_bytes=total_bytes,
    )
    license_name = _license(data.get("cardData"), malformed)
    pipeline_tag = _token_field(
        data.get("pipeline_tag"), _TOKEN_RE, malformed, "pipeline_tag"
    )
    library_name = _token_field(
        data.get("library_name"), _TOKEN_RE, malformed, "library_name"
    )
    architectures = _architectures(configs, malformed)
    model_type = _model_type(configs, malformed)
    context_length = _context_length(config, data, malformed)
    torch_dtype = _dtype(config, malformed)
    quantization = _quantization(configs, malformed)
    parameter_count = _parameter_count(data, malformed)
    routed_experts = _text_count(config, _ROUTED_EXPERT_KEYS, malformed)
    attention_heads = _text_count(config, ("num_attention_heads",), malformed)
    kv_heads = _text_count(config, _KV_HEAD_KEYS, malformed)
    engram_layers = _engram_layers(config, malformed)
    if malformed:
        fields = ", ".join(sorted(set(malformed))[:8])
        warnings.append(f"Ignored malformed metadata field(s): {fields}.")
    return HFModelInfo(
        repo_id=repo_id,
        revision=sha,
        requested_revision=ref.revision if ref.revision is not None else "main",
        gated=gated,
        private=private,
        license=license_name,
        pipeline_tag=pipeline_tag,
        library_name=library_name,
        architectures=architectures,
        model_type=model_type,
        max_position_embeddings=context_length,
        torch_dtype=torch_dtype,
        quantization=quantization,
        parameter_count=parameter_count,
        weight_format=weight_format,
        weight_files=tuple(weights),
        weight_bytes=sum(item.size_bytes for item in weights),
        total_bytes=total_bytes,
        file_count=len(files),
        warnings=tuple(warnings),
        requires_remote_code=requires_remote_code,
        routed_experts=routed_experts,
        attention_heads=attention_heads,
        kv_heads=kv_heads,
        engram_layers=engram_layers,
    )


def default_served_alias(info: HFModelInfo) -> str:
    """A ``--served-model-name`` that matches ``^[a-z0-9][a-z0-9._-]{0,63}$``."""
    name = info.repo_id.rsplit("/", 1)[-1].lower()
    alias = re.sub(r"[^a-z0-9._-]+", "-", name)
    alias = re.sub(r"-{2,}", "-", alias)
    alias = re.sub(r"^[^a-z0-9]+", "", alias)[:64].rstrip("-._")
    return alias or "model"
