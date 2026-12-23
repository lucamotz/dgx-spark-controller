/* Shared, dependency-free UI helpers. The normalizers read exactly the fields
 * controller/resources.py emits; the UI and the API ship together. */

const API_ROOT = "/api/v1";

class ApiError extends Error {
  constructor(message, details = {}) {
    super(message);
    this.name = "ApiError";
    this.code = details.code || "request_failed";
    this.remediation = details.remediation || "Try again or open Diagnostics for more context.";
  }
}

export function escapeHTML(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

export function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "—";
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let amount = bytes;
  let unit = -1;
  while (amount >= 1024 && unit < units.length - 1) {
    amount /= 1024;
    unit += 1;
  }
  return `${amount >= 10 || unit === 0 ? amount.toFixed(0) : amount.toFixed(1)} ${units[unit]}`;
}

export function formatPercent(percent) {
  if (!Number.isFinite(percent)) return "—";
  return `${Math.round(Math.max(0, Math.min(100, percent)))}%`;
}

export function formatDate(value, fallback = "Not recorded") {
  if (!value) return fallback;
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(date);
}

export function formatRelativeTime(value) {
  if (!value) return "not recorded";
  const seconds = Math.round((Date.now() - Date.parse(value)) / 1000);
  if (seconds < 10) return "just now";
  if (seconds < 60) return `${seconds}s ago`;
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  return formatDate(value);
}

export function formatDuration(start, end) {
  const elapsed = (end ? Date.parse(end) : Date.now()) - Date.parse(start);
  const seconds = Math.max(0, Math.round(elapsed / 1000));
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  if (hours) return `${hours}h ${minutes}m`;
  if (minutes) return `${minutes}m ${seconds % 60}s`;
  return `${seconds}s`;
}

function createIdempotencyKey(prefix) {
  if (globalThis.crypto?.randomUUID) return `${prefix}-${globalThis.crypto.randomUUID()}`;
  return `${prefix}-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export async function apiFetch(path, { method = "GET", body, signal } = {}) {
  const headers = new Headers({ Accept: "application/json" });
  if (body) headers.set("Content-Type", "application/json");
  if (method !== "GET") headers.set("Idempotency-Key", createIdempotencyKey(method.toLowerCase()));
  let response;
  try {
    response = await fetch(path === "/api/health" ? path : `${API_ROOT}${path}`, {
      method,
      headers,
      body: body && JSON.stringify(body),
      signal,
    });
  } catch {
    throw new ApiError("The local controller could not be reached.", {
      code: "controller_unreachable",
      remediation: "Make sure the controller is running, then refresh this view.",
    });
  }

  const text = await response.text();
  let payload = {};
  try { payload = JSON.parse(text); } catch { /* An empty or non-JSON body has no error envelope. */ }
  if (!response.ok) {
    const error = payload.error || {};
    throw new ApiError(error.message || `The controller returned HTTP ${response.status}.`, error);
  }
  return payload;
}

export function apiPost(path, body = {}) {
  return apiFetch(path, { method: "POST", body });
}

// Node actions act on the observed deployment unless it is stopped or failed.
export function normalizeNode(raw) {
  const deployment = raw.deployment && !["stopped", "failed"].includes(raw.deployment.state) ? normalizeDeployment(raw.deployment) : null;
  return {
    ...raw,
    name: raw.display_name,
    address: raw.management_address,
    lastRefresh: raw.last_refresh_at,
    modelAlias: raw.active_model_alias,
    runtime: raw.runtime_version || "Runtime not recorded",
    deployment,
  };
}

export function normalizeProfile(raw) {
  return {
    ...raw,
    name: raw.display_name,
    alias: raw.api_alias,
    mode: raw.deployment_mode,
    nodeCount: raw.node_count,
    weightsBytes: raw.weights_bytes,
    reservedMemoryBytes: raw.reserved_memory_bytes,
    gpuMemoryUtilization: raw.gpu_memory_utilization,
  };
}

export function normalizeDeployment(raw) {
  return { ...raw, profileId: raw.profile_id, nodeIds: raw.node_ids };
}

export function normalizeOperation(raw) {
  return {
    ...raw,
    profileId: raw.profile_id,
    deploymentId: raw.deployment_id,
    nodeIds: raw.node_ids,
    requestedAt: raw.requested_at,
    startedAt: raw.started_at,
  };
}

// 202 responses wrap the operation they queued. A recipe cancel answers
// {id, cancel_requested} instead, which is not an operation to merge.
export function operationFromPayload(payload) {
  return payload.operation?.action ? normalizeOperation(payload.operation) : null;
}

function copyProbeText(probe) {
  if (!probe) return "";
  if (probe.failures) return ` Copy probe failed ${probe.failures} of ${probe.consecutive_failures} times in a row.`;
  return probe.last === "pass" ? " Copy probe passed." : "";
}

// The quality watch's last counted window and copy probe, if the profile enables them.
function draftAcceptance(watch) {
  if (!watch) return "";
  const copies = copyProbeText(watch.copy_probe);
  if (watch.acceptance_percent === null) return ` Draft acceptance not measured yet.${copies}`;
  const low = watch.low_windows
    ? `, below the ${watch.min_acceptance_percent} % floor in ${watch.low_windows} of ${watch.consecutive_windows} windows`
    : "";
  return ` Draft acceptance ${watch.acceptance_percent} %${low}.${copies}`;
}

function watchdogLine(item) {
  const name = item.deployment_id;
  const cause = item.degraded ? "output degraded" : "crashed";
  const attempt = item.attempt ? `attempt ${item.attempt} of ${item.max_attempts}` : "a recovery";
  switch (item.state) {
    case "watching":
      return `${name}: serving. Automatic recovery is ${item.auto_recover ? "on" : "off for this profile"}.${draftAcceptance(item.quality_watch)}`;
    case "failing":
      return `${name}: ${countLabel(item.failed_probes, "failed probe")}, confirming a crash.`;
    case "busy":
      return `${name}: an operation for it is queued or running.`;
    case "recovery-scheduled":
      return `${name}: ${cause}, ${attempt} starts ${formatDate(item.next_attempt_at)}.`;
    case "report-due":
      return item.degraded
        ? `${name}: output degraded, a new quality report decides again.`
        : `${name}: the last recovery did not serve, a crash report follows.`;
    case "superseded":
      return `${name}: ${cause}, left to the operator after a later operation.`;
    default:
      return `${name}: needs attention. ${item.message || "Read its latest crash report."}`;
  }
}

// One sentence per deployment the watchdog watches or is recovering.
export function watchdogLines(watchdog) {
  return watchdog.deployments.map(watchdogLine);
}

export function isTerminalOperation(operation) {
  return ["succeeded", "failed", "cancelled", "needs-attention"].includes(operation.state);
}

/* Whether the nodes show a finished operation's outcome. The controller observes
 * its nodes again only after recording the terminal state, and the recipe worker
 * never does. Both timestamps are the controller's UTC ISO strings. */
export function nodesObservedAfter(operation, nodes) {
  if (["prepare", "delete-recipe"].includes(operation.action)) return true;
  return operation.nodeIds.every((id) => nodes.find((node) => node.id === id)?.lastRefresh >= operation.updated_at);
}

export function statusTone(value) {
  const state = String(value || "unknown").toLowerCase().replaceAll("_", "-");
  if (["ready", "idle", "online", "present", "succeeded", "success", "completed", "stopped"].includes(state)) return "success";
  if (["loading", "running", "queued", "busy", "preflighting", "starting", "stopping", "draining", "partial"].some((item) => state.includes(item))) return "working";
  if (["unmanaged", "warning", "setup-required"].includes(state)) return "warning";
  if (["failed", "offline", "degraded", "unknown", "needs-attention", "missing", "unreadable", "error"].some((item) => state.includes(item))) return "danger";
  return "neutral";
}

// The header pill: a controller without configured nodes is reachable but not
// ready to manage anything yet.
export function controllerStatus(setup) {
  if (setup.loading) return { state: "loading", label: "Contacting nodes" };
  if (setup.setup_required) return { state: "warning", label: "Setup required" };
  return { state: "ready", label: "Controller ready" };
}

export function statusLabel(value) {
  const text = String(value || "unknown").replaceAll("_", "-");
  return text.replace(/(^|-)([a-z])/g, (_, prefix, letter) => `${prefix ? " " : ""}${letter.toUpperCase()}`);
}

// Each OperationAction with the OperationPhase values it passes through, in
// order. Claiming (validating), rolling back and finishing (complete) are not
// steps of their own.
export const ACTIONS = {
  load: {
    label: "Load model",
    glyph: "↑",
    phases: ["locking", "refreshing", "preflighting", "snapshotting", "draining", "stopping-conflicts", "verifying-stopped", "starting-workers", "starting-head", "loading", "verifying-ready", "committing"],
  },
  unload: {
    label: "Unload model",
    glyph: "↓",
    phases: ["locking", "refreshing", "draining", "stopping-conflicts", "verifying-stopped", "committing"],
  },
  recover: {
    label: "Recover baseline",
    glyph: "↺",
    phases: ["locking", "refreshing", "preflighting", "snapshotting", "stopping-conflicts", "verifying-stopped"],
  },
  reconcile: { label: "Refresh observations", glyph: "↻", phases: ["locking", "refreshing", "reconciling"] },
  "crash-report": { label: "Crash report", glyph: "!", phases: ["locking", "refreshing", "reconciling", "committing"] },
  "quality-report": { label: "Quality report", glyph: "!", phases: ["locking", "refreshing", "reconciling", "committing"] },
  prepare: { label: "Prepare recipe", glyph: "⇩", phases: ["preparing", "committing"] },
  "delete-recipe": { label: "Delete recipe", glyph: "✕", phases: ["deleting"] },
  update: {
    label: "Cluster update",
    glyph: "⇪",
    phases: ["locking", "refreshing", "preflighting", "snapshotting", "draining", "stopping-conflicts", "verifying-stopped", "updating", "rebooting", "starting-workers", "starting-head", "loading", "verifying-ready", "committing"],
  },
};

export function countLabel(count, singular, plural = `${singular}s`) {
  return `${count} ${count === 1 ? singular : plural}`;
}

export function newestFirst(operations) {
  return [...operations].sort((a, b) => new Date(b.requestedAt) - new Date(a.requestedAt));
}

export function isNodeOnline(node) {
  return !["offline", "unknown"].includes(node.state);
}

/* Markup builders. Each escapes the text it inserts, so callers can pass remote
 * text straight through. A comment names the one argument that is markup. */

export function statusBadge(label, tone) {
  return `<span class="status-badge" data-tone="${escapeHTML(tone)}">${escapeHTML(label)}</span>`;
}

export function stateBadge(state) {
  return statusBadge(statusLabel(state), statusTone(state));
}

export function factPairs(facts) {
  return facts.map(([label, value]) => `<div class="fact-pair"><dt>${escapeHTML(label)}</dt><dd>${escapeHTML(value)}</dd></div>`).join("");
}

export function emptyState(title, copy) {
  return `<div class="empty-state">${title ? `<h2>${escapeHTML(title)}</h2>` : ""}<p>${escapeHTML(copy)}</p></div>`;
}

export function warningNotes(warnings) {
  return warnings.map((warning) => `<p class="setup-warning">${escapeHTML(warning)}</p>`).join("");
}

export function errorNote(message) {
  return message ? `<p class="setup-error">${escapeHTML(message)}</p>` : "";
}

export function actionMark(action) {
  return `<span class="operation-action-mark" data-action="${escapeHTML(action)}" aria-hidden="true">${escapeHTML(ACTIONS[action].glyph)}</span>`;
}

export function operationProgress(operation, name, tone) {
  const percent = `${escapeHTML(operation.progress_percent)}%`;
  return `
    <div class="progress-summary"><p class="progress-label">${escapeHTML(operation.message)}</p><strong class="progress-percent">${percent}</strong></div>
    <progress class="progress-track" data-tone="${escapeHTML(tone)}" max="100" value="${escapeHTML(operation.progress_percent)}" aria-label="${escapeHTML(name)} ${percent} complete">${percent}</progress>`;
}

// `aside` is markup: the caller escapes it.
export function cardHeading(eyebrow, title, aside = "") {
  return `<div class="card-heading-row"><div><p class="eyebrow">${escapeHTML(eyebrow)}</p><h2>${escapeHTML(title)}</h2></div>${aside}</div>`;
}

// `control` is markup: the caller escapes it.
export function labelledField(label, control, help = "") {
  return `<label class="field-group"><span class="field-label">${escapeHTML(label)}</span>
    ${control}${help && `<span class="field-help">${escapeHTML(help)}</span>`}</label>`;
}

// `input` is markup: the caller escapes it.
export function targetOption(input, name, detail = "") {
  return `<label class="target-option">${input}
    <span class="target-copy"><span class="target-name">${escapeHTML(name)}</span>${detail && `<span class="target-detail">${escapeHTML(detail)}</span>`}</span></label>`;
}

export function selectOption(value, label, selected) {
  return `<option value="${escapeHTML(value)}" ${selected ? "selected" : ""}>${escapeHTML(label)}</option>`;
}

// What names a control across redraws: its id or data attributes, and the value of a radio button.
function controlKey({ tagName, id, dataset, type, value }) {
  return JSON.stringify([tagName, id, dataset, type === "radio" && value]);
}

// Whether two fields hold the same value; a half-typed "0." is the number 0.
function sameValue(field, other) {
  return field.type === "number" ? Number(field.value) === Number(other.value) : field.value.trim() === other.value.trim();
}

// Replaces everything in `root` around `field` by what the new markup has around `control`.
// Both must be at the same depth, so a page must not nest a text field differently from draw to draw.
function replaceAround(root, field, control) {
  let [kept, drawn] = [field, control];
  while (kept !== root) {
    const siblings = [...drawn.parentElement.childNodes];
    const place = siblings.indexOf(drawn);
    [...kept.parentElement.childNodes].filter((node) => node !== kept).forEach((node) => node.remove());
    kept.before(...siblings.slice(0, place));
    kept.after(...siblings.slice(place + 1));
    [kept, drawn] = [kept.parentElement, drawn.parentElement];
    for (const name of drawn.getAttributeNames()) kept.setAttribute(name, drawn.getAttribute(name));
  }
}

/* Replaces a page's markup without interrupting its user. The control in use
 * keeps the focus. A text field also stays in the page, because a field that
 * leaves it forgets a half-typed number and which part of a time is being typed.
 * The exception is a field that the page's state now has another value for or
 * locks: the page always shows what it will send. The state therefore has to
 * follow every input event, but not the change event of a text field: a browser
 * can send that one while the field is removed, after the state has changed. */
export function redraw(root, markup) {
  const used = root.contains(document.activeElement) ? document.activeElement : null;
  const next = document.createElement("div");
  next.innerHTML = markup;
  const control = used && [...next.querySelectorAll("button, input, select")].find((item) => controlKey(item) === controlKey(used));
  const isText = used?.tagName === "INPUT" && !["checkbox", "radio"].includes(used.type);
  if (control && isText && !control.disabled && sameValue(control, used)) {
    replaceAround(root, used, control);
  } else {
    root.replaceChildren(...next.childNodes);
    control?.focus({ preventScroll: true });
  }
}

// Calls onClick(element) for a click on any element that matches selector.
export function bindClicks(container, selector, onClick) {
  container.querySelectorAll(selector).forEach((element) => element.addEventListener("click", () => onClick(element)));
}

/* Nodes a load on targetIds will stop. A deployment observed on a selected node
 * is replaced on every node it uses, because it cannot keep running on part of
 * its placement, so nodes outside the selection are named too. */
export function switchStopEntries(targetIds, nodes) {
  const selected = new Set(targetIds);
  const nodesById = new Map(nodes.map((node) => [node.id, node]));
  const entries = new Map();
  for (const { id, deployment } of nodes) {
    if (!deployment || !selected.has(id)) continue;
    for (const nodeId of [id, ...deployment.nodeIds]) {
      if (entries.has(nodeId)) continue;
      entries.set(nodeId, {
        node: nodesById.get(nodeId) || { id: nodeId, name: nodeId },
        deployment,
        outsideSelection: !selected.has(nodeId),
      });
    }
  }
  return [...entries.values()];
}

export async function copyText(text) {
  if (navigator.clipboard?.writeText) return navigator.clipboard.writeText(text);
  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.setAttribute("readonly", "");
  textarea.style.position = "fixed";
  textarea.style.opacity = "0";
  document.body.append(textarea);
  textarea.select();
  const copied = document.execCommand("copy");
  textarea.remove();
  if (!copied) throw new Error("The browser refused the copy command.");
}

export function trapModalFocus(modal, event) {
  if (event.key !== "Tab") return;
  const focusable = [...modal.querySelectorAll("button, input, select, textarea, [href], [tabindex]:not([tabindex='-1'])")]
    .filter((element) => !element.disabled && element.offsetParent !== null);
  if (!focusable.length) return;
  const first = focusable[0];
  const last = focusable.at(-1);
  if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
  else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
}

export function errorText(error) {
  return error.remediation ? `${error.message} ${error.remediation}` : error.message;
}

/* Returns `run(key, action)`: at most one action per key at a time, with a
 * render before and after so busy buttons disable, and failures reported. */
export function busyRunner(busy, render, onError) {
  return async (key, action) => {
    if (busy.has(key)) return;
    busy.add(key);
    render();
    try {
      await action();
    } catch (error) {
      onError(error);
    } finally {
      busy.delete(key);
      render();
    }
  };
}

export function startPoller(callback, interval) {
  let timer = null;
  let stopped = false;
  const run = async () => {
    if (stopped) return;
    try { await callback(); } finally { if (!stopped) timer = setTimeout(run, interval); }
  };
  run();
  return () => { stopped = true; if (timer) clearTimeout(timer); };
}
