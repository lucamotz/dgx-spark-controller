# ADR-0010: the watchdog trips on GPU faults in the kernel log

- Status: accepted
- Date: 2026-12-08

## Context

The GPU of the worker rank of a two-node vLLM deployment stopped answering
register reads while the deployment was idle. Within two and a half minutes
the driver logged GSP timeouts (Xid 119) and then marked the GPU
`GPU Reset Required` (Xid 154). The watchdog of
[ADR-0008](0008-watchdog-crash-recovery.md) kept reporting the deployment
`ready` for three hours: a worker rank is ready when its container runs, the
serving rank's `/health` only proves that the engine process lives, and an
idle engine never touched the dead GPU. While the GPU hung, the observation
probe's `nvidia-smi` blocked in the driver until the probe timed out, which
the watchdog counts as no evidence. The kernel log had the answer the whole
time, and the node user can read it without root.

## Decision

1. On every probe of a watched deployment, before readiness, the watchdog
   reads each rank's kernel log of the current boot (`journalctl -k -b`)
   from the time the operation that the deployment's state follows was
   created. It is a separate SSH call that does not touch the GPU, so a
   hung `nvidia-smi` in the observation probe cannot hide it.
2. A fault counts when it means that the GPU needs a reset before it can
   serve again: Xid 79 (fallen off the bus), 119 and 120 (GSP firmware), 154
   (the driver's recovery action changed to anything but None), or a bad
   register read. Application Xids such as 13, 31 or 43 do not count: they
   come from one process, the GPU works again once that process exits, and
   automatic recovery exists for exactly those crashes. One line is enough:
   in months of kernel logs of two nodes, none of these appeared outside
   that fault.
3. A fault is announced at once and queues a `crash-report` without
   waiting for failed probes. Every crash or quality report reads the same
   window from the start of the operation it follows, so a rank with a
   fault is never found ready again. Such a rank's observation may time out
   without failing the report. The report ends `needs-attention` with
   `gpu_fault`: it stops nothing and schedules no recovery, because no
   reload can succeed until the GPU is reset. A recovery attempt that meets
   a fault therefore ends the retries too.
4. The window has no cursor of its own. Its start is in the operation
   journal, so a fault stays visible until a report records it, also when a
   report fails or the controller restarts. Each report is created before it
   reads, so the next window starts before the last one ended. Recording a
   fault makes the report the deployment's owner, which ends the watch until
   an operator loads the profile again, as after any report that needs
   attention. A reboot starts a new boot, whose log no longer holds the
   fault, and a fault from before an operator's load does not count.
5. A kernel log that cannot be read, because SSH fails or the node user is
   in neither `adm` nor `systemd-journal`, is no evidence, like an
   unreachable node or a timed-out observation.

## Alternatives

- **Count every Xid.** Rejected: an application fault would block the
  automatic recovery that it needs, and leave the deployment to the
  operator.
- **Keep a per-probe cursor in memory or in `watchdog.json`.** Rejected: in
  memory it forgets an unrecorded fault on restart, on disk it writes every
  30 seconds, and the journal already records where the window starts.
  Reading from there costs one `journalctl` pass over a few hundred kernel
  lines per day since then.
- **Read the whole boot in the report.** Rejected: a fault that an operator
  handled before loading again would block every later automatic recovery
  on that node until it reboots.
- **Ask the GPU with `nvidia-smi`.** Rejected: on a GPU whose firmware hangs
  it blocks in the driver for minutes and survives `SIGKILL`.
- **Read the log in the observation probe.** Rejected: that probe times out
  as a whole while `nvidia-smi` hangs, and observation serves every
  lifecycle check, not only the watchdog.

## Consequences

- Each probe opens one more SSH session per rank, and each report one more.
- A bad register read on a GPU that keeps working would leave the deployment
  recorded `failed` and unwatched, but still serving, until an operator
  loads it again.
- On a node whose user cannot read the kernel log, the tripwire never fires;
  the support bundle says that the log was not readable.
- The window of a recovery attempt starts with that attempt, so a fault
  logged once, while the attempt waited for its backoff, counts only if the
  attempt's own load logs one again. Otherwise the attempt budget still
  bounds the retries.
- The notification is not repeated for the same deployment state while the
  controller runs; after a restart, an unrecorded fault is announced again.
- The window starts on the controller host's clock and the lines carry the
  node's, so it is off by their clock skew.
