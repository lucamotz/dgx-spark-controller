# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Evidence that a serving deployment's output degrades silently.

A profile opts in with ``quality_watch``. :class:`QualityMonitor` then collects
two kinds of evidence while readiness passes: windows of low draft acceptance,
read from the serving rank's counters, and copy probes whose reply missed a
line. The watchdog (:mod:`controller.watchdog`) queues a ``quality-report``
with it, and :mod:`controller.crash_report` judges and describes it again.
"""

from __future__ import annotations

import math
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor, Future
from dataclasses import dataclass, field
from typing import Any

from controller.domain import ModelProfile, QualityWatch
from controller.operations import DeploymentSpec, utc_now
from controller.transport.base import (
    CanaryRequest,
    CopyResult,
    NodeTransport,
    copy_prompt,
)

_ACCEPTED = "vllm:spec_decode_num_accepted_tokens_total"
_DRAFTED = "vllm:spec_decode_num_draft_tokens_total"
_STARTED = "process_start_time_seconds"
# A Prometheus sample: name, optional labels, value and optional timestamp.
_SAMPLE_RE = re.compile(
    r"([A-Za-z_:][A-Za-z0-9_:]*)(?:\{.*\})?[ \t]+(\S+)(?:[ \t]+\S+)?"
)


@dataclass(frozen=True)
class _Counters:
    """Speculative decoding totals of one serving process."""

    started: float | None
    accepted: float
    drafted: float

    def restarted_since(self, earlier: _Counters) -> bool:
        return (
            self.started != earlier.started
            or self.accepted < earlier.accepted
            or self.drafted < earlier.drafted
        )


@dataclass
class _AcceptanceWindows:
    """Draft acceptance of one deployment since its owner last changed."""

    owner_id: str
    since: float
    counters: _Counters
    low: list[dict[str, Any]] = field(default_factory=list)
    acceptance_percent: float | None = None


@dataclass
class _CopyProbes:
    """Copy probes of one deployment since its owner last changed."""

    owner_id: str
    sent_at: float | None = None
    pending: Future[CopyResult] | None = None
    failures: list[dict[str, Any]] = field(default_factory=list)
    last: str | None = None


class _DaemonThreads(Executor):
    """Run each copy probe on a daemon thread, so quitting never waits for one."""

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future:
        future: Future = Future()

        def run() -> None:
            try:
                future.set_result(fn(*args, **kwargs))
            except BaseException as error:  # handed to whoever reads the result
                future.set_exception(error)

        threading.Thread(target=run, name="dgx-watchdog-probe", daemon=True).start()
        return future


class QualityMonitor:
    """Collect evidence of degraded output; the caller decides what to do with it.

    Evidence belongs to the operation that owns the deployment: another owner
    starts it over.
    """

    def __init__(
        self, monotonic: Callable[[], float], probes: Executor | None = None
    ) -> None:
        self._monotonic = monotonic
        # A copy probe can wait minutes behind other requests, so it runs here
        # and never holds up the readiness probes.
        self._probes = probes or _DaemonThreads()
        # The one probe on its way, even after a pause or a new owner dropped
        # it, so probes never pile up on the endpoint.
        self._probing: Future[CopyResult] | None = None
        self._mutex = threading.Lock()
        self._windows: dict[str, _AcceptanceWindows] = {}
        self._copies: dict[str, _CopyProbes] = {}

    def clear(self) -> None:
        with self._mutex:
            self._windows.clear()
            self._copies.clear()

    def forget(self, deployment_id: str) -> None:
        with self._mutex:
            self._windows.pop(deployment_id, None)
            self._copies.pop(deployment_id, None)

    def resource(self, deployment_id: str, watch: QualityWatch) -> dict[str, Any]:
        """The API's view of one watched deployment."""
        with self._mutex:
            windows = self._windows.get(deployment_id)
            copies = self._copies.get(deployment_id)
        return {
            "min_acceptance_percent": watch.min_acceptance_percent,
            "consecutive_windows": watch.consecutive_windows,
            "recover": watch.recover,
            "acceptance_percent": windows.acceptance_percent if windows else None,
            "low_windows": len(windows.low) if windows else 0,
            "copy_probe": {
                "consecutive_failures": watch.copy_probe.consecutive_failures,
                "failures": len(copies.failures) if copies else 0,
                "last": copies.last if copies else None,
            }
            if watch.copy_probe.enabled
            else None,
        }

    def low_acceptance(
        self,
        transport: NodeTransport,
        profile: ModelProfile,
        spec: DeploymentSpec,
        owner_id: str,
    ) -> dict[str, Any] | None:
        """Close a due window; return the evidence once enough in a row were low."""
        watch = profile.quality_watch
        if not watch.enabled:
            return None
        now = self._monotonic()
        with self._mutex:
            windows = self._windows.get(spec.deployment_id)
        if (
            windows is not None
            and windows.owner_id == owner_id
            and now - windows.since < watch.window_s
        ):
            return None
        lines = transport.metrics(_serving_node_id(spec), spec)
        counters = None if lines is None else _parse_counters(lines)
        if counters is None:
            # The window stays open until the counters can be read again.
            return None
        with self._mutex:
            # A pause may have cleared the window while the counters were read.
            windows = self._windows.get(spec.deployment_id)
            if (
                windows is None
                or windows.owner_id != owner_id
                or counters.restarted_since(windows.counters)
            ):
                self._windows[spec.deployment_id] = _AcceptanceWindows(
                    owner_id, now, counters
                )
                return None
            if (
                not _close_window(windows, watch, now, counters)
                or len(windows.low) < watch.consecutive_windows
            ):
                return None
            del self._windows[spec.deployment_id]
        return {
            "min_acceptance_percent": watch.min_acceptance_percent,
            "windows": windows.low,
        }

    def failed_copies(
        self,
        transport: NodeTransport,
        profile: ModelProfile,
        spec: DeploymentSpec,
        owner_id: str,
    ) -> dict[str, Any] | None:
        """Judge a finished copy probe and send the next one when it is due.

        Returns the evidence once enough probes in a row failed.
        """
        probe = profile.quality_watch.copy_probe
        if not probe.enabled:
            with self._mutex:
                self._copies.pop(spec.deployment_id, None)
            return None
        now = self._monotonic()
        with self._mutex:
            copies = self._copies.get(spec.deployment_id)
            if copies is None or copies.owner_id != owner_id:
                copies = self._copies[spec.deployment_id] = _CopyProbes(owner_id)
            if copies.pending is not None and copies.pending.done():
                done, copies.pending = copies.pending, None
                result = done.result()
                copies.last = result.verdict
                if result.verdict == "pass":
                    copies.failures.clear()
                elif result.verdict == "fail":
                    copies.failures.append({"at": utc_now(), **result.evidence()})
                    if len(copies.failures) >= probe.consecutive_failures:
                        del self._copies[spec.deployment_id]
                        return {"copy_failures": copies.failures}
            if (self._probing is None or self._probing.done()) and (
                copies.sent_at is None or now - copies.sent_at >= probe.interval_s
            ):
                copies.sent_at = now
                copies.pending = self._probing = self._probes.submit(
                    transport.copy_probe,
                    _serving_node_id(spec),
                    spec,
                    CanaryRequest(
                        probe.timeout_s,
                        probe.max_tokens,
                        copy_prompt(probe.lines),
                        profile.endpoint.completion_path,
                    ),
                    probe.lines,
                )
        return None


def describe_degradation(evidence: Mapping[str, Any]) -> str:
    """What tripped a quality report: low windows or failed copy probes."""
    if "copy_failures" in evidence:
        failures = evidence["copy_failures"]
        copied = ", ".join(
            f"{failure['matched_lines']} of {failure['lines']}" for failure in failures
        )
        return (
            f"failed {len(failures)} copy probes in a row (lines copied exactly: "
            f"{copied})"
        )
    windows = evidence["windows"]
    rates = ", ".join(f"{window['acceptance_percent']:g} %" for window in windows)
    count = "1 window" if len(windows) == 1 else f"{len(windows)} windows in a row"
    return (
        f"had a draft acceptance below {evidence['min_acceptance_percent']} % "
        f"for {count} ({rates})"
    )


def evidence_to_judge_again(
    watch: QualityWatch, evidence: Mapping[str, Any]
) -> dict[str, Any]:
    """A quality report's evidence for a new report under the current ``watch``."""
    if "copy_failures" in evidence:
        return {"copy_failures": evidence["copy_failures"]}
    return {
        "min_acceptance_percent": watch.min_acceptance_percent,
        "windows": evidence["windows"],
    }


def still_degraded(watch: QualityWatch, evidence: Mapping[str, Any]) -> bool:
    """Whether ``watch``, which may have changed since, trips on the evidence."""
    if "copy_failures" in evidence:
        probe = watch.copy_probe
        return (
            probe.enabled
            and len(evidence["copy_failures"]) >= probe.consecutive_failures
        )
    counted = [
        window
        for window in evidence["windows"]
        if window["drafted_tokens"] >= watch.min_draft_tokens
    ]
    return (
        watch.enabled
        and len(counted) >= watch.consecutive_windows
        and all(
            100 * window["accepted_tokens"]
            < watch.min_acceptance_percent * window["drafted_tokens"]
            for window in counted[-watch.consecutive_windows :]
        )
    )


def _close_window(
    windows: _AcceptanceWindows, watch: QualityWatch, now: float, counters: _Counters
) -> bool:
    """End a window ``now``; return whether it counted as low.

    One at or above the floor clears the low ones. One with too few drafted
    tokens is not counted: it neither trips the watch nor clears it.
    """
    accepted = counters.accepted - windows.counters.accepted
    drafted = counters.drafted - windows.counters.drafted
    seconds = round(now - windows.since)
    windows.since, windows.counters = now, counters
    if drafted < watch.min_draft_tokens:
        return False
    # Rounded down, so a window shown at the floor is never below it.
    windows.acceptance_percent = math.floor(1000 * accepted / drafted) / 10
    if 100 * accepted >= watch.min_acceptance_percent * drafted:
        windows.low.clear()
        return False
    windows.low.append(
        {
            "ended_at": utc_now(),
            "seconds": seconds,
            "accepted_tokens": int(accepted),
            "drafted_tokens": int(drafted),
            "acceptance_percent": windows.acceptance_percent,
        }
    )
    return True


def _serving_node_id(spec: DeploymentSpec) -> str:
    return next(item.node_id for item in spec.assignments if not item.is_worker)


def _parse_counters(lines: Sequence[str]) -> _Counters | None:
    """The acceptance counters summed over their label sets, if both exist."""
    totals: dict[str, float] = {}
    for line in lines:
        match = _SAMPLE_RE.fullmatch(line.strip())
        if match is None or match[1] not in (_ACCEPTED, _DRAFTED, _STARTED):
            continue
        try:
            value = float(match[2])
        except ValueError:
            continue
        if math.isfinite(value):
            totals[match[1]] = totals.get(match[1], 0.0) + value
    if _ACCEPTED not in totals or _DRAFTED not in totals:
        return None
    return _Counters(totals.get(_STARTED), totals[_ACCEPTED], totals[_DRAFTED])
