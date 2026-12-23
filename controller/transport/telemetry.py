# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""The capacity probe of a node; it starts no model, container or CUDA work."""

from __future__ import annotations

from controller.operations import utc_now
from controller.telemetry import MemorySample, NodeTelemetry
from controller.transport.ssh import SSHExecutor

TELEMETRY_SCRIPT = """set -eu
export LC_ALL=C
available_kib=0
while read -r key value unit; do
  case "$key" in
    MemTotal:|MemAvailable:|SwapTotal:|SwapFree:) printf '%s %s\\n' "$key" "$value" ;;
  esac
  if [ "$key" = MemAvailable: ]; then available_kib=$value; fi
done < /proc/meminfo
printf 'GPU\\n'
if [ "$available_kib" -ge 1048576 ]; then
  timeout --signal=KILL 3s nvidia-smi --id=0 --query-gpu=utilization.gpu \\
    --format=csv,noheader,nounits 2>/dev/null || true
else
  printf 'deferred\\n'
fi
"""


def sample_ssh_telemetry(executor: SSHExecutor, node_id: str) -> NodeTelemetry:
    result = executor.run_script(
        node_id, TELEMETRY_SCRIPT, timeout_seconds=8, check=False
    )
    if not result.ok:
        return NodeTelemetry(node_id)
    return parse_telemetry(node_id, result.stdout)


def parse_telemetry(node_id: str, output: str) -> NodeTelemetry:
    memory_text, _, gpu_text = output.partition("GPU\n")
    memory = _parse_memory(memory_text)
    utilization = _parse_utilization(gpu_text)
    if memory is None and utilization is None:
        return NodeTelemetry(node_id)
    if memory is not None and gpu_text.strip() == "deferred":
        message = "GPU query paused while available memory is below 1 GiB."
    elif utilization is None:
        message = "GPU utilization is unavailable on this node."
    elif memory is None:
        message = "System memory metrics are unavailable on this node."
    else:
        message = ""
    return NodeTelemetry(
        node_id,
        utc_now(),
        "partial" if message else "ok",
        memory,
        utilization,
        message,
    )


def _parse_memory(text: str) -> MemorySample | None:
    """Read the ``/proc/meminfo`` lines; implausible totals are unknown, not zero."""
    fields = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdecimal() and len(parts[1]) <= 18:
            fields[parts[0].rstrip(":")] = int(parts[1]) * 1024
    total = fields.get("MemTotal", 0)
    available = fields.get("MemAvailable")
    if available is None or total <= 0 or available > total:
        return None
    swap_total, swap_free = fields.get("SwapTotal"), fields.get("SwapFree")
    if swap_total is None or swap_free is None or swap_free > swap_total:
        return MemorySample(total, available, None)
    return MemorySample(total, available, swap_total - swap_free)


def _parse_utilization(text: str) -> float | None:
    try:
        value = float(text.strip())
    except ValueError:
        return None
    # NaN fails the comparison, too.
    return value if 0 <= value <= 100 else None
