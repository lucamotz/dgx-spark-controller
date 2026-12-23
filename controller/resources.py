# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Browser-safe JSON resources of the API, shaped by pure functions.

Free text reaches the browser only through ``safe_text`` and operation results
only through the allowlist in ``safe_result``. Remote paths and executable
recipe details never appear.
"""

from __future__ import annotations

import re
import traceback
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from controller.domain import ID_RE, ModelProfile, NodeConfig
from controller.operations import (
    DeploymentRecord,
    OperationAction,
    OperationEvent,
    OperationPhase,
    OperationRecord,
)
from controller.transport.base import NodeObservation, UnitState

PROGRESS_STATES = frozenset({"running", "succeeded", "failed", "absent", "unknown"})
ARTIFACT_KINDS = frozenset({"weights", "image", "cache-volume"})
ARTIFACT_STATES = frozenset({"removed", "absent", "in-use", "refused", "failed"})
_PROGRESS_STEP_RE = re.compile(r"[a-z][a-z-]{0,23}\Z")
_VERSION_RE = re.compile(r"[A-Za-z0-9 ._:()+~-]{0,80}\Z")
_MAX_PROGRESS_BYTES = 2**53
PUBLIC_ID_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}\Z")
_ABSOLUTE_PATH_RE = re.compile(r"(?<!\w)/[^\s'\"`]+")
# Also ``HF_TOKEN=...``, ``SECRET_ACCESS_KEY=...``, a quoted
# ``'api_key': '...'`` and ``Bearer`` or ``Basic`` credentials. The atomic group
# ``(?>...)`` keeps a long word such as ``secretsecret...`` in linear time.
_SENSITIVE_VALUE_RE = re.compile(
    r"(?i)\b(?>(\w*(?:token|secret\w*|password\w*|authorization|private[_ -]?key"
    r"|api[_ -]?key))\b)['\"]?\s*[=:]\s*(?:(?:bearer|basic)\s+)?\S+"
)
_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")
_COMMAND_LINE_RE = re.compile(
    r"(?i)^\s*(?:ssh|bash|sh|systemctl|systemd-run|journalctl|curl)\b"
)
_REDACTED_COMMAND = "Remote command detail redacted."
# What the packaged stop.sh prints for a container of another deployment. Its hash
# is pinned in profiles, so the semicolon cannot change there.
_STOP_REFUSAL_RE = re.compile(
    r"(container dgxc-g-[a-z0-9-]{1,40}-[0-9a-f]{6} is not owned by this recipe);"
    r"(?= leaving it untouched)"
)
_MAX_EVENTS = 100
_PROFILE_PROVENANCE_KEYS = (
    "hf_repo",
    "hf_revision",
    "vllm_release",
    "vllm_version",
    "draft_id",
)
_CANARY_EVIDENCE_KEYS = (
    "node_id",
    "passed",
    "http_status",
    "latency_ms",
    "completion_tokens",
    "finish_reason",
)
_SCALAR_RESULT_KEYS = frozenset(
    {
        "deployment_id",
        "expected_alias",
        "already_ready",
        "already_stopped",
        "rollback",
        "cancelled",
        "recovered",
        "profile_id",
        "draft_id",
        "up_to_date",
        "crashed",
        "support_bundle",
    }
)
_LIST_RESULT_KEYS = frozenset(
    {
        "ready_deployments",
        "stopped_deployments",
        "uncertain_deployments",
        "unmanaged_nodes",
        "restored_deployments",
    }
)
_AUTO_RECOVERY_FIELDS = {"attempt": int, "max_attempts": int, "not_before": str}
_RELAY_FIELDS = {
    "files": int,
    "bytes": int,
    "cache_hits": int,
    "upstream_bytes": int,
    "tunnels": int,
    "missing": int,
    "errors": int,
}
_PHASE_PROGRESS = {
    OperationPhase.QUEUED: 0,
    OperationPhase.VALIDATING: 5,
    OperationPhase.LOCKING: 10,
    OperationPhase.REFRESHING: 18,
    OperationPhase.PREFLIGHTING: 28,
    OperationPhase.SNAPSHOTTING: 35,
    OperationPhase.DRAINING: 45,
    OperationPhase.STOPPING_CONFLICTS: 55,
    OperationPhase.VERIFYING_STOPPED: 65,
    OperationPhase.UPDATING: 68,
    OperationPhase.REBOOTING: 70,
    OperationPhase.STARTING_WORKERS: 72,
    OperationPhase.STARTING_HEAD: 78,
    OperationPhase.LOADING: 84,
    OperationPhase.VERIFYING_READY: 92,
    OperationPhase.RECONCILING: 80,
    OperationPhase.PREPARING: 50,
    OperationPhase.DELETING: 60,
    OperationPhase.COMMITTING: 98,
    OperationPhase.ROLLING_BACK: 90,
    OperationPhase.COMPLETE: 100,
}


def safe_text(
    value: object, *, fallback: str = "No additional safe detail is available."
) -> str:
    """Redact and bound text before the browser sees it."""
    text = str(value or "").strip()
    if not text:
        return fallback
    if _COMMAND_LINE_RE.search(text):
        return _REDACTED_COMMAND
    text = _STOP_REFUSAL_RE.sub(r"\1,", text)
    text = redact_secrets(text)
    text = _ABSOLUTE_PATH_RE.sub(_redacted_path, text)
    # Remote output can contain shell fragments without starting with a command.
    if " --" in text or ";" in text or "$(" in text:
        return _REDACTED_COMMAND
    return text[:1_000]


def unread_node_message(node_id: str, reason: str) -> str:
    """Say why a node could not be read; redaction never hides the node's name."""
    return f"The state of {node_id} could not be read: {safe_text(reason).rstrip('.')}."


def _redacted_path(match: re.Match[str]) -> str:
    """Hide a path; text such as ``/ 2`` or ``//`` has no letter and stays.

    A lookahead for the letter in the pattern would take quadratic time.
    """
    return "[redacted path]" if re.search("[A-Za-z]", match[0]) else match[0]


def redact_secrets(text: str) -> str:
    """Replace Hugging Face tokens and the values of secret-looking keys."""
    return _HF_TOKEN_RE.sub(
        "[redacted]", _SENSITIVE_VALUE_RE.sub(r"\1=[redacted]", text)
    )


def redacted_traceback(error: BaseException) -> str:
    """The traceback of ``error`` for the log, without secrets in its messages."""
    return redact_secrets("".join(traceback.format_exception(error)))


def readable_lines(lines: Sequence[str], limit: int = 5) -> list[str]:
    """The last ``limit`` log lines, without those ``safe_text`` would hide."""
    return [
        cleaned[:160]
        for line in lines[-limit:]
        if (cleaned := safe_text(line, fallback=""))
        and cleaned != _REDACTED_COMMAND
        and not cleaned.startswith("--")
    ]


def model_resource(
    profile: ModelProfile, compatible_node_ids: Sequence[str]
) -> dict[str, Any]:
    artifact = profile.artifact
    return {
        "id": artifact.artifact_id,
        "profile_id": profile.profile_id,
        "display_name": artifact.display_name,
        "alias": profile.api_alias,
        "format": artifact.format.value,
        "quantization": artifact.quantization,
        "context_length": _context_length(profile),
        "size_bytes": _artifact_bytes(profile),
        "expected_memory_bytes": _artifact_bytes(profile),
        "validation_state": profile.origin.value,
        "origin": profile.origin.value,
        "presence": {
            node_id: {"state": "unverified"} for node_id in compatible_node_ids
        },
        "nodes": [
            {"id": node_id, "state": "unverified"} for node_id in compatible_node_ids
        ],
    }


def profile_resource(profile: ModelProfile) -> dict[str, Any]:
    return {
        "id": profile.profile_id,
        "display_name": profile.display_name,
        "model_id": profile.artifact.artifact_id,
        "api_alias": profile.api_alias,
        "backend": profile.backend.value,
        "deployment_mode": profile.deployment_mode.value,
        "node_count": profile.node_count,
        "startup_timeout_seconds": profile.readiness.startup_timeout_s,
        "expected_memory_bytes": _artifact_bytes(profile),
        "weights_bytes": _artifact_bytes(profile),
        "gpu_memory_utilization": _gpu_memory_utilization(profile),
        "reserved_memory_bytes": _reserved_memory_bytes(profile),
        "validation_state": profile.origin.value,
        "origin": profile.origin.value,
        "qualified": profile.origin.value == "reviewed",
        "provenance": {
            key: profile.provenance[key]
            for key in _PROFILE_PROVENANCE_KEYS
            if key in profile.provenance
        },
        "node_ids": sorted(profile.node_selector.allowed_node_ids),
        "context_length": _context_length(profile),
        "endpoint_port": profile.endpoint.port,
        "invariants": sorted(profile.safety.required_invariant_ids),
    }


def _artifact_bytes(profile: ModelProfile) -> int | None:
    return profile.artifact.size_bytes or profile.artifact.primary_size_bytes


def _flag_value(profile: ModelProfile, flags: Collection[str]) -> str | None:
    """The value after the first of ``flags`` in the process identity argv."""
    fragments = profile.readiness.process.required_command_fragments
    for index, fragment in enumerate(fragments[:-1]):
        if fragment in flags:
            return fragments[index + 1]
    return None


def _context_length(profile: ModelProfile) -> int | None:
    value = _flag_value(profile, {"-c", "--ctx-size", "--max-model-len"})
    try:
        return None if value is None else int(value)
    except ValueError:
        return None


def _gpu_memory_utilization(profile: ModelProfile) -> float | None:
    # Only a generated profile's identity fragments are the exact launched argv.
    if profile.origin.value != "generated":
        return None
    value = _flag_value(profile, {"--gpu-memory-utilization"})
    try:
        utilization = None if value is None else float(value)
    except ValueError:
        return None
    return utilization if utilization is not None and 0 < utilization <= 1 else None


def _reserved_memory_bytes(profile: ModelProfile) -> int | None:
    """Unified memory a generated recipe reserves on each node.

    The renderer sets the start gate to exactly this reservation; for reviewed
    profiles the gate is only a safety margin.
    """
    if _gpu_memory_utilization(profile) is None:
        return None
    return profile.safety.minimum_free_memory_mib_before_start * 1024 * 1024


def node_resource(
    node: NodeConfig,
    observation: NodeObservation,
    *,
    observed_at: str | None,
    deployment: DeploymentRecord | None,
    endpoint: str | None,
    active_profile: ModelProfile | None,
) -> dict[str, Any]:
    """One node's observed state; ``observed_at`` is None before any refresh."""
    facts = observation.facts
    total = _integer_fact(facts, "memory_total_bytes")
    free = max(0, observation.free_memory_bytes)
    used = max(0, total - free) if total else None
    state = (
        _node_state(observation, deployment is not None)
        if observed_at is not None
        else "unknown"
    )
    runtime_version = (
        active_profile.runtime.name
        if active_profile is not None
        else "llama.cpp"
        if "llama.cpp" in node.capabilities
        else None
    )
    return {
        "id": node.node_id,
        "display_name": node.display_name,
        "management_address": node.management_address,
        "state": state,
        "last_refresh_at": observed_at,
        "endpoint": endpoint,
        "active_model_alias": observation.active_alias or _foreign_alias(facts),
        "runtime_version": runtime_version,
        "memory": {
            "total_bytes": total or None,
            "used_bytes": used,
            "used_percent": round((used / total) * 100, 1)
            if total and used is not None
            else None,
            "free_bytes": free if observation.reachable else None,
            "swap_used_bytes": _integer_fact(facts, "swap_used_bytes") or None,
        },
        "gpu": {
            "name": "GB10" if "gb10" in node.labels else None,
            "utilization_percent": None,
        },
        "warnings": [safe_text(observation.message)] if observation.message else [],
        "deployment": deployment_resource(deployment) if deployment else None,
    }


def _node_state(observation: NodeObservation, has_known_deployment: bool) -> str:
    if not observation.reachable:
        return "offline"
    if not observation.managed and observation.shows_workload:
        return "unmanaged"
    if (
        observation.endpoint_healthy
        and observation.active_alias
        and has_known_deployment
    ):
        return "ready"
    if observation.unit_state is UnitState.FAILED:
        return "degraded"
    return "busy" if observation.is_process_running else "idle"


def _foreign_alias(facts: Mapping[str, Any]) -> str | None:
    """The alias an unmanaged endpoint serves, for display only."""
    endpoints = facts.get("foreign_endpoints")
    if not isinstance(endpoints, Mapping):
        return None
    for aliases in endpoints.values():
        if isinstance(aliases, list) and aliases and isinstance(aliases[0], str):
            return aliases[0]
    return None


def _integer_fact(facts: Mapping[str, Any], name: str) -> int:
    value = facts.get(name, 0)
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def deployment_resource(record: DeploymentRecord) -> dict[str, Any]:
    return {
        "id": record.id,
        "profile_id": record.profile_id,
        "desired_state": record.desired_state,
        "state": record.observed_state,
        "node_ids": list(record.node_ids),
        "endpoint": record.endpoint,
        "alias": record.expected_alias,
        "owning_operation_id": record.owning_operation_id,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
    }


def operation_resource(
    record: OperationRecord, events: Sequence[OperationEvent]
) -> dict[str, Any]:
    """One operation with its newest events; ``events`` is the full trail."""
    # Only the claim event tells when execution started; ``updated_at`` moves on.
    started_at = next(
        (event.created_at for event in events if event.code == "operation_started"),
        None,
    )
    recent = events[-_MAX_EVENTS:]
    latest = recent[-1].message if recent else "Operation accepted and queued."
    item: dict[str, Any] = {
        "id": record.id,
        "action": record.action.value,
        "state": record.state.value,
        "phase": record.phase.value,
        "progress_percent": 100
        if record.state.terminal
        else _PHASE_PROGRESS.get(record.phase, 0),
        "message": safe_text(record.error_message or latest),
        "profile_id": _operation_profile_id(record),
        "deployment_id": operation_deployment_id(record),
        "node_ids": list(record.node_ids),
        "requester": record.requester,
        "requested_at": record.created_at,
        "started_at": started_at,
        "updated_at": record.updated_at,
        "events": [
            {
                "sequence": event.sequence,
                "timestamp": event.created_at,
                "phase": event.phase.value,
                "code": event.code,
                "message": safe_text(event.message),
            }
            for event in recent
        ],
    }
    if record.error_code:
        item["error"] = {
            "code": record.error_code,
            "message": safe_text(record.error_message),
            "remediation": safe_text(record.remediation),
        }
    if record.action in {OperationAction.PREPARE, OperationAction.UPDATE}:
        progress = latest_node_progress(events, record.node_ids)
        if progress:
            item["progress_by_node"] = progress
    if record.result:
        item["result"] = safe_result(record.result)
    return item


def operation_deployment_id(record: OperationRecord) -> str | None:
    """The deployment an operation targets, read from its durable request."""
    if record.action in {
        OperationAction.UNLOAD,
        OperationAction.CRASH_REPORT,
        OperationAction.QUALITY_REPORT,
    }:
        return _text_field(record.request, "deployment_id")
    return _text_field(record.request.get("deployment"), "deployment_id")


def _operation_profile_id(record: OperationRecord) -> str | None:
    if record.action is OperationAction.PREPARE and record.result:
        return _text_field(record.result, "profile_id")
    return _text_field(record.request.get("deployment"), "profile_id")


def _text_field(value: object, name: str) -> str | None:
    """``value[name]`` if ``value`` is an object and the field is text."""
    field = value.get(name) if isinstance(value, Mapping) else None
    return field if isinstance(field, str) else None


def safe_result(result: Mapping[str, Any]) -> dict[str, Any]:
    """The allowlisted fields of an operation result; anything else is dropped."""
    safe: dict[str, Any] = {}
    for key, value in result.items():
        if key in _SCALAR_RESULT_KEYS:
            safe[key] = value
        elif key in _LIST_RESULT_KEYS:
            safe[key] = list(value) if isinstance(value, (tuple, list)) else []
        elif key == "deleted_profiles":
            safe[key] = [
                item
                for item in (value if isinstance(value, (tuple, list)) else [])
                if isinstance(item, str) and PUBLIC_ID_RE.fullmatch(item)
            ]
        elif key == "artifacts":
            safe[key] = bounded_artifact_report(value)
        elif key == "nodes":
            safe[key] = bounded_update_report(value)
        elif key == "ranks":
            safe[key] = _bounded_ranks(value)
        elif key == "completion_canary" and isinstance(value, Mapping):
            # Never the prompt or the response text.
            safe[key] = {
                field: value[field] for field in _CANARY_EVIDENCE_KEYS if field in value
            }
        elif key == "auto_recovery" and isinstance(value, Mapping):
            safe[key] = _fields_of_type(value, _AUTO_RECOVERY_FIELDS)
        elif key == "relay" and isinstance(value, Mapping):
            safe[key] = _fields_of_type(value, _RELAY_FIELDS)
    return safe


def _fields_of_type(
    value: Mapping[str, Any], fields: Mapping[str, type]
) -> dict[str, Any]:
    return {
        name: value[name]
        for name, kind in fields.items()
        if isinstance(value.get(name), kind)
    }


def _bounded_ranks(value: object) -> list[dict[str, object]]:
    """A crash report's per-rank summary, with known fields and types only."""
    ranks: list[dict[str, object]] = []
    for item in value[:64] if isinstance(value, (list, tuple)) else ():
        if not isinstance(item, Mapping):
            continue
        node_id, exit_code = item.get("node_id"), item.get("exit_code")
        if isinstance(node_id, str) and ID_RE.fullmatch(node_id):
            ranks.append(
                {
                    "node_id": node_id,
                    "role": safe_text(item.get("role"), fallback="unknown")[:32],
                    "problem": safe_text(item.get("problem"), fallback=""),
                    "exit_code": exit_code
                    if isinstance(exit_code, int) and not isinstance(exit_code, bool)
                    else None,
                }
            )
    return ranks


def bounded_node_progress(
    value: object, node_ids: Sequence[str]
) -> dict[str, dict[str, object]]:
    """Restrict journaled ``progress_by_node`` to known nodes and fields.

    The browser shows the result, so it can never carry a path or free-form
    remote text.
    """
    if not isinstance(value, Mapping):
        return {}
    progress: dict[str, dict[str, object]] = {}
    for node_id in node_ids:
        item = value.get(node_id)
        if not isinstance(item, Mapping):
            continue
        state = item.get("state")
        step = item.get("step")
        progress[node_id] = {
            "state": state
            if isinstance(state, str) and state in PROGRESS_STATES
            else "unknown",
            "step": step
            if isinstance(step, str) and _PROGRESS_STEP_RE.fullmatch(step)
            else "unknown",
            "downloaded_bytes": _progress_bytes(item.get("downloaded_bytes")),
            "total_bytes": _progress_bytes(item.get("total_bytes")),
        }
    return progress


def bounded_artifact_report(value: object) -> list[dict[str, str]]:
    """A recipe deletion's artifact report with known values only."""
    if not isinstance(value, (list, tuple)):
        return []
    report: list[dict[str, str]] = []
    for item in value[:64]:
        if not isinstance(item, Mapping):
            continue
        node_id, kind, state = item.get("node_id"), item.get("kind"), item.get("state")
        if (
            isinstance(node_id, str)
            and ID_RE.fullmatch(node_id)
            and isinstance(kind, str)
            and kind in ARTIFACT_KINDS
            and isinstance(state, str)
            and state in ARTIFACT_STATES
        ):
            report.append({"node_id": node_id, "kind": kind, "state": state})
    return report


def bounded_update_report(value: object) -> list[dict[str, object]]:
    """A cluster update's per-node report with known fields and types only."""
    if not isinstance(value, (list, tuple)):
        return []
    report: list[dict[str, object]] = []
    for item in value[:64]:
        if not isinstance(item, Mapping):
            continue
        node_id = item.get("node_id")
        if not isinstance(node_id, str) or not ID_RE.fullmatch(node_id):
            continue
        entry: dict[str, object] = {"node_id": node_id}
        for name in ("packages", "firmware"):
            count = item.get(name)
            entry[name] = count if isinstance(count, int) else None
        entry["rebooted"] = item.get("rebooted") is True
        for name in ("kernel_before", "kernel_after", "driver_before", "driver_after"):
            text = item.get(name)
            if isinstance(text, str) and _VERSION_RE.fullmatch(text):
                entry[name] = text
        report.append(entry)
    return report


def latest_node_progress(
    events: Sequence[OperationEvent], node_ids: Sequence[str]
) -> dict[str, dict[str, object]]:
    """The newest ``progress_by_node`` in ``events``, bounded for the browser."""
    for event in reversed(events):
        if "progress_by_node" in event.details:
            return bounded_node_progress(event.details["progress_by_node"], node_ids)
    return {}


def _progress_bytes(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 0 <= value < _MAX_PROGRESS_BYTES else None
