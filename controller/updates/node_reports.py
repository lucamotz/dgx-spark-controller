# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""What a node reports about itself and its updates, read as untrusted text.

A check and the probe's boot id and link counts must be readable. Any other field
that does not match its expected form is empty or ``None``, which no decision reads
as up to date, booted or installed. Log lines are only cut short, so whoever shows
them cleans them first.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from controller.errors import ControllerError
from controller.transport.script_output import (
    UnreadableOutput,
    decode_b64,
    parse_fields,
    required_flag,
)
from controller.updates.relay import HOST_RE

RUN_MODES = frozenset({"download", "apply"})
RUN_STATES = frozenset({"idle", "running", "succeeded", "failed", "interrupted"})
_WORD_RE = re.compile(r"[a-z][a-z-]{0,23}\Z")
_BOOT_ID_RE = re.compile(r"[0-9a-f-]{36}\Z")
_ERROR_RE = re.compile(r"[a-z][a-z-]{0,39}\Z")
_VERSION_TEXT_RE = re.compile(r"[^A-Za-z0-9 ._:()+~-]")


class UpdateNodeError(ControllerError, RuntimeError):
    """A node-side update step failed."""


@dataclass(frozen=True)
class RunStatus:
    """State of a node's latest helper ``download`` or ``apply`` run.

    A state the node did not report readably is ``unknown``, which is not finished.
    """

    state: str = "idle"
    mode: str = ""
    step: str = ""
    packages: int | None = None
    firmware: int | None = None
    reboot_required: bool | None = None
    failed_step: str = ""
    # The boot that the node was on when it reported this.
    boot_id: str = ""
    log_tail: tuple[str, ...] = ()

    @property
    def finished(self) -> bool:
        return self.state in {"succeeded", "failed", "interrupted"}

    @property
    def installed(self) -> bool | None:
        """Whether an install needs a reboot; None if the report does not say."""
        changes = (self.packages, self.firmware, self.reboot_required)
        if any(changes):
            return True
        return None if None in changes else False


@dataclass(frozen=True)
class UpdateCheck:
    """Pending updates a node reported after refreshing through the relay."""

    packages: int
    firmware: int
    reboot_required: bool

    @property
    def pending(self) -> int:
        return self.packages + self.firmware


@dataclass(frozen=True)
class NodeFacts:
    """Facts read from a node without root."""

    node_id: str
    reachable: bool
    helper: str = "unreachable"
    message: str = ""
    boot_id: str = ""
    system_state: str = ""
    # Boot jobs still running, apart from the splash wait of a headless node;
    # None when the node could not list them.
    boot_jobs: int | None = None
    user_manager: str = ""
    docker_ready: bool = False
    gpu_ready: bool = False
    links_expected: int = 0
    links_present: int = 0
    kernel: str = ""
    driver: str = ""
    os_version: str = ""
    dgx_version: str = ""
    # Repository host -> upstream scheme, from the node's apt sources.
    source_hosts: Mapping[str, str] = field(default_factory=dict)
    run: RunStatus | None = None

    @property
    def booted(self) -> bool:
        """The node finished booting and can host a model again.

        A headless node waits for its boot splash forever and stays ``starting``,
        so it counts as booted once no other boot job runs.
        """
        finished = self.system_state in {"running", "degraded"} or (
            self.system_state == "starting" and self.boot_jobs == 0
        )
        return (
            self.reachable
            and finished
            and self.user_manager in {"running", "degraded"}
            and self.docker_ready
            and self.gpu_ready
            and self.links_present >= self.links_expected
        )


def parse_run_status(text: str) -> RunStatus:
    """Read the helper's ``status``, ``download`` or ``apply`` output."""
    fields = parse_fields(text)
    state = fields.get("STATE", "")
    tail = decode_b64(fields.get("LOG_TAIL", ""))
    return RunStatus(
        state=state if state in RUN_STATES else "unknown",
        mode=fields.get("MODE", "") if fields.get("MODE") in RUN_MODES else "",
        step=_word(fields.get("STEP", "")),
        packages=_optional_int(fields.get("PACKAGES")),
        firmware=_optional_int(fields.get("FIRMWARE")),
        # A download leaves it empty.
        reboot_required={"1": True, "0": False}.get(fields.get("REBOOT_REQUIRED", "")),
        failed_step=_word(fields.get("FAILED_STEP", "")),
        boot_id=_boot_id(fields.get("CURRENT_BOOT_ID", "")),
        log_tail=tuple(line[:300] for line in tail.splitlines()[-30:]),
    )


def parse_check(text: str) -> UpdateCheck:
    fields = parse_fields(text)
    if "ERROR" in fields:
        code = reported_error_code(fields, "update_check_failed")
        raise UpdateNodeError(
            code,
            {
                "update_running": "The update helper on the node is still busy with "
                "an earlier run.",
                "systemd_unavailable": "systemd on the node does not answer the "
                "update helper.",
            }.get(
                code,
                "The node could not check for updates through the controller relay.",
            ),
        )
    try:
        return UpdateCheck(
            packages=_required_int(fields, "PACKAGES"),
            firmware=_required_int(fields, "FIRMWARE"),
            reboot_required=required_flag(fields, "REBOOT_REQUIRED"),
        )
    except UnreadableOutput as error:
        raise UpdateNodeError(
            "update_check_failed", f"The update check did not finish: {error}."
        ) from None


def parse_facts(node_id: str, text: str, expected_sha256: str) -> NodeFacts:
    """Read the non-root probe.

    Raises ``UnreadableOutput`` without the boot id and the links.
    """
    fields = parse_fields(text)
    boot_id = _boot_id(fields.get("BOOT_ID", ""))
    if not boot_id:
        raise UnreadableOutput("BOOT_ID")
    helper = _helper_state(fields, expected_sha256)
    run = None
    if helper == "ready":
        run = parse_run_status(
            "\n".join(
                f"{key[4:]}={value}"
                for key, value in fields.items()
                if key.startswith("RUN_")
            )
        )
    return NodeFacts(
        node_id=node_id,
        reachable=True,
        helper=helper,
        boot_id=boot_id,
        system_state=_word(fields.get("SYSTEM_STATE", "")),
        boot_jobs=_optional_int(fields.get("BOOT_JOBS")),
        user_manager=_word(fields.get("USER_MANAGER", "")),
        docker_ready=fields.get("DOCKER_READY") == "1",
        gpu_ready=fields.get("GPU_READY") == "1",
        links_expected=_required_int(fields, "LINKS_EXPECTED"),
        links_present=_required_int(fields, "LINKS_PRESENT"),
        kernel=_version_text(fields.get("KERNEL", "")),
        driver=_version_text(fields.get("DRIVER", "")),
        os_version=_version_text(fields.get("OS_VERSION", "")),
        dgx_version=_version_text(fields.get("DGX_VERSION", "")),
        source_hosts=_source_hosts(fields.get("SOURCES", "")),
        run=run,
    )


def _boot_id(value: str) -> str:
    value = value.strip()
    return value if _BOOT_ID_RE.fullmatch(value) else ""


def reported_error_code(fields: Mapping[str, str], fallback: str) -> str:
    """The helper's ``ERROR`` as a stable code, or ``fallback``."""
    error = fields.get("ERROR", "").strip()
    return error.replace("-", "_") if _ERROR_RE.fullmatch(error) else fallback


def _helper_state(fields: Mapping[str, str], expected_sha256: str) -> str:
    """Judge the installed helper here; the node only reports hash and owner."""
    sha256 = fields.get("HELPER_SHA256", "")
    if not sha256:
        return "missing"
    if sha256 != expected_sha256 or not _root_owned(fields.get("HELPER_OWNER", "")):
        return "outdated"
    return "ready" if fields.get("SUDO_OK") == "1" else "no-sudo"


def _root_owned(owner: str) -> bool:
    """``root:root:<mode>`` with no group or other write permission."""
    user, _, rest = owner.partition(":")
    group, _, mode = rest.partition(":")
    return (
        user == group == "root"
        and re.fullmatch(r"[0-7]{3,4}", mode) is not None
        and not int(mode, 8) & 0o022
    )


def _source_hosts(sources: str) -> dict[str, str]:
    """Upstream scheme by host; one https source is enough to use https."""
    hosts: dict[str, str] = {}
    for item in sources.split():
        scheme, _, host = item.partition("://")
        host = host.lower()
        if (
            scheme in {"http", "https"}
            and HOST_RE.fullmatch(host)
            and hosts.get(host) != "https"
        ):
            hosts[host] = scheme
    return dict(sorted(hosts.items()))


def _optional_int(value: str | None) -> int | None:
    """Read plain digits, the only form the helper and the probe print."""
    value = (value or "").strip()
    return int(value) if value.isdecimal() and len(value) <= 18 else None


def _required_int(fields: Mapping[str, str], key: str) -> int:
    value = _optional_int(fields.get(key))
    if value is None:
        raise UnreadableOutput(key)
    return value


def _word(value: str) -> str:
    """A helper step or systemd state."""
    value = value.strip()
    return value if _WORD_RE.fullmatch(value) else ""


def _version_text(value: str) -> str:
    return _VERSION_TEXT_RE.sub("", value.strip())[:80]
