// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

// Cluster updates: helper state and versions per node, the update check and
// run, the one-time helper install, the schedule and the download source.

import {
  apiFetch,
  apiPost,
  busyRunner,
  cardHeading,
  countLabel,
  emptyState,
  errorNote,
  errorText,
  escapeHTML,
  factPairs,
  formatDate,
  formatRelativeTime,
  labelledField,
  operationProgress,
  redraw,
  stateBadge,
  statusBadge,
  statusLabel,
  targetOption,
} from "./ui-core.js";

const WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"];
const HELPER_BADGES = {
  ready: ["helper ready", "success"],
  missing: ["helper missing", "warning"],
  outdated: ["helper outdated", "warning"],
  "no-sudo": ["sudo rule missing", "warning"],
  unreachable: ["unreachable", "danger"],
};

// `form` holds the edited settings; `dirty` keeps a poll from overwriting them.
const page = { data: null, form: null, dirty: false, busy: new Set() };

let ctx = null;
let root = null;
let pollTimer = null;

const withBusy = busyRunner(page.busy, render, (error) => ctx.toast(errorText(error), "danger"));

export function mountUpdates(element, context) {
  root = element;
  ctx = context;
  root.addEventListener("click", onClick);
  root.addEventListener("change", (event) => { if (event.target.type === "radio") render(); });
  root.addEventListener("input", (event) => updateField(event.target));
}

export async function refreshUpdates() {
  try {
    applyOverview(await apiFetch("/updates"));
  } catch (error) {
    if (error.code !== "setup_required") ctx.toast(error.message, "danger");
  }
  render();
  schedulePoll();
}

function applyOverview(overview) {
  page.data = overview;
  if (!page.dirty) page.form = { ...overview.settings, directory: overview.settings.directory || "" };
}

function schedulePoll() {
  window.clearTimeout(pollTimer);
  const running = page.data?.checking || page.data?.active_operation_id;
  if (!running || ctx.state.page !== "updates") return;
  pollTimer = window.setTimeout(async () => {
    if (document.hidden) schedulePoll();
    else await refreshUpdates();
  }, 3000);
}

export function helperTone(state) {
  return HELPER_BADGES[state]?.[1] || "neutral";
}

export function scheduleSummary(settings, nextRunAt, timezone) {
  if (!settings.enabled) return "Scheduled updates are off.";
  const days = WEEKDAYS.filter((day) => settings.weekdays.includes(day)).map(statusLabel).join(", ");
  return `${days} at ${settings.time}. Next run: ${formatDate(nextRunAt, "none")} (${timezone}).`;
}

export function updateConfirmation(updates, appState) {
  const serving = appState.deployments
    .filter((deployment) => deployment.state === "ready")
    .map((deployment) => appState.profiles.find((profile) => profile.id === deployment.profileId)?.name || deployment.profileId)
    .join(" and ");
  const nodes = countLabel(updates.nodes.length, "node");
  return {
    title: "Update the cluster now?",
    message: serving
      ? `Serving continues while updates download. Then the controller stops ${serving}, installs the updates on all ${nodes}, reboots each node that installed something, and loads ${serving} again, verified by its readiness checks and completion canary. Inference is unavailable from the stop until the reload passes; reloading a large model can take 15 minutes or more.`
      : `No model is serving. The controller downloads and installs the updates on all ${nodes} and reboots each node that installed something.`,
    confirmLabel: serving ? "Stop model and update" : "Update now",
  };
}

function lastRunText(run) {
  if (!run || run.state === "idle") return "none";
  const text = `${run.mode || "update"} ${run.state}`;
  if (run.state === "running") return `${text} · ${run.step}`;
  return run.failed_step ? `${text} at ${run.failed_step}` : text;
}

export function nodeRowMarkup(node) {
  const count = (value) => (node.checked && value !== null ? String(value) : "not checked");
  const reboot = node.reboot_required ? "yes" : "no";
  return `
    <article class="setup-node">
      <div class="card-heading-row">
        <div><p class="eyebrow">${escapeHTML(node.node_id)}</p><h3>${escapeHTML(node.display_name)}</h3></div>
        ${statusBadge(HELPER_BADGES[node.helper]?.[0] || node.helper, helperTone(node.helper))}
      </div>
      <dl class="facts-list">${factPairs([
        ["OS", node.os_version || "unknown"],
        ["DGX OS", node.dgx_version || "unknown"],
        ["Kernel", node.kernel || "unknown"],
        ["Driver", node.driver || "unknown"],
        ["Packages", count(node.packages)],
        ["Firmware", count(node.firmware)],
        ["Reboot required", node.reboot_required === null ? "not checked" : reboot],
        ["Last run", lastRunText(node.run)],
      ])}</dl>
      ${node.message ? `<p class="field-help">${escapeHTML(node.message)}</p>` : ""}
    </article>`;
}

async function checkForUpdates() {
  await withBusy("check", async () => {
    applyOverview(await apiPost("/updates/check"));
    schedulePoll();
  });
}

async function runUpdate() {
  if (!await ctx.requestConfirmation(updateConfirmation(page.data, ctx.state))) return;
  await withBusy("run", async () => {
    await ctx.runMutation("Cluster update", () => apiPost("/updates/run", { confirmation: true }));
    await refreshUpdates();
  });
}

async function installHelper() {
  const field = root.querySelector("#update-sudo-password");
  await withBusy("helper", async () => {
    let payload;
    try {
      payload = await apiPost("/updates/helper", { password: field.value });
    } finally {
      field.value = "";
    }
    applyOverview(payload.updates);
    const failed = payload.results.filter((result) => result.state !== "installed");
    if (failed.length) {
      const reasons = failed.map((result) => `${result.node_id}: ${result.message || result.code}`).join("; ");
      ctx.toast(`Helper not installed on ${reasons}`, "danger");
    } else {
      ctx.toast("Update helper installed.", "success");
    }
  });
}

async function saveSettings() {
  const { enabled, weekdays, time, source, directory } = page.form;
  await withBusy("save", async () => {
    const overview = await apiPost("/updates/settings", {
      enabled,
      weekdays,
      time,
      source,
      directory: source === "directory" ? directory.trim() : null,
    });
    page.dirty = false;
    applyOverview(overview);
    ctx.toast("Update settings saved.", "success");
  });
}

function onClick(event) {
  const button = event.target.closest("[data-updates-action]");
  if (!button) return;
  const action = button.dataset.updatesAction;
  if (action === "check") checkForUpdates();
  else if (action === "run") runUpdate();
  else if (action === "install-helper") installHelper();
  else if (action === "save") saveSettings();
  else if (action === "open-operation") ctx.selectOperation(button.dataset.operation);
}

function updateField(field) {
  const { updatesDay: day, updatesField: key } = field.dataset;
  const { form } = page;
  if (day) form.weekdays = field.checked ? [...new Set([...form.weekdays, day])] : form.weekdays.filter((item) => item !== day);
  else if (key) form[key] = field.type === "checkbox" ? field.checked : field.value;
  else return;
  page.dirty = true;
}

/* The active update, else the last one. The overview may not carry an active
 * update yet; then the snapshot's copy or a placeholder stands in. */
function shownOperation({ active_operation_id: activeId, last_operation: last }) {
  if (!activeId || last?.id === activeId) return last;
  return ctx.state.operations.find((operation) => operation.id === activeId)
    || { id: activeId, state: "queued", phase: "queued", progress_percent: 0 };
}

// A count the node never reported is shown as unknown, not as zero.
function resultCount(value, noun) {
  return value === null ? `? ${noun}s` : countLabel(value, noun);
}

// The driver version is empty when nvidia-smi gave no answer.
function versionChange(before, after) {
  return `${before || "unknown"} → ${after || "unknown"}`;
}

function nodeResultText(result) {
  return [
    resultCount(result.packages, "package"),
    resultCount(result.firmware, "firmware update"),
    ...(result.rebooted ? ["rebooted"] : []),
    `kernel ${versionChange(result.kernel_before, result.kernel_after)}`,
    `driver ${versionChange(result.driver_before, result.driver_after)}`,
  ].join(" · ");
}

function operationMarkup(data) {
  const operation = shownOperation(data);
  if (!operation) return "";
  const active = Boolean(data.active_operation_id);
  const { error, result = {} } = operation;
  const finishedTitle = result.up_to_date ? "Cluster was already up to date" : `Update ${statusLabel(operation.state).toLowerCase()}`;
  const names = new Map(data.nodes.map((node) => [node.node_id, node.display_name]));
  const rows = active
    ? Object.entries(operation.progress_by_node || {}).map(([nodeId, item]) => [nodeId, item.step])
    : (result.nodes || []).map((item) => [item.node_id, nodeResultText(item)]);
  return `
    <section class="diagnostics-card setup-section">
      ${cardHeading(
        active ? "Update running" : `Last update · ${formatRelativeTime(operation.updated_at)}`,
        active ? statusLabel(operation.phase) : finishedTitle,
        active ? stateBadge(operation.state) : "",
      )}
      ${active ? operationProgress(operation, "Update", "working") : ""}
      ${error ? `<div class="detail-error"><strong>${escapeHTML(error.message)}</strong>${escapeHTML(error.remediation)}</div>` : ""}
      ${rows.length ? `<div class="recipe-fit">${rows.map(([nodeId, text]) => `<div class="recipe-fit-row"><strong>${escapeHTML(names.get(nodeId) || nodeId)}</strong><span>${escapeHTML(text)}</span></div>`).join("")}</div>` : ""}
      ${result.restored_deployments?.length ? `<p class="field-help">Restored ${escapeHTML(result.restored_deployments.join(", "))}.</p>` : ""}
      <button class="button button-secondary" type="button" data-updates-action="open-operation" data-operation="${escapeHTML(operation.id)}">Open in Operations</button>
    </section>`;
}

function helperInstallMarkup(data) {
  const nodes = data.nodes.filter((node) => ["missing", "outdated", "no-sudo"].includes(node.helper));
  if (!nodes.length) return "";
  return `
    <div class="setup-node">
      <h3>Install the update helper on ${escapeHTML(nodes.map((node) => node.display_name).join(", "))}</h3>
      <p class="card-copy">Needed once per node. The controller sends the node user's sudo password to sudo on each node over SSH and never stores it; afterwards it can run only the helper's fixed commands without a password.</p>
      <div class="setup-grid setup-grid-wide">
        ${labelledField("Sudo password", `<input class="select-input" id="update-sudo-password" type="password" autocomplete="off" />`)}
        <div class="field-group setup-actions"><button class="button button-primary" type="button" data-updates-action="install-helper" ${page.busy.has("helper") || data.active_operation_id ? "disabled" : ""}>Install helper</button></div>
      </div>
    </div>`;
}

function nodesMarkup(data) {
  const checkedAt = data.checked_at ? `Checked ${formatRelativeTime(data.checked_at)}` : "Not checked yet";
  return `
    <section class="diagnostics-card setup-section">
      ${cardHeading("Nodes", "Versions and pending updates", `<span class="section-meta">${escapeHTML(data.checking ? "Checking…" : checkedAt)}</span>`)}
      ${errorNote(data.check_error)}
      ${data.nodes.map(nodeRowMarkup).join("")}
      ${helperInstallMarkup(data)}
    </section>`;
}

function scheduleMarkup(data, form) {
  return `
    <section class="diagnostics-card">
      <p class="eyebrow">Schedule</p>
      <h2>Automatic updates</h2>
      ${errorNote(data.settings_error?.message)}
      ${errorNote(data.schedule_error)}
      <div class="recipe-toggles"><label><input type="checkbox" data-updates-field="enabled" ${form.enabled ? "checked" : ""} /> Update on a schedule</label></div>
      <div class="setup-grid">
        <div class="field-group"><span class="field-label">Days</span>
          <div class="recipe-toggles">${WEEKDAYS.map((day) => `<label><input type="checkbox" data-updates-day="${day}" ${form.weekdays.includes(day) ? "checked" : ""} /> ${statusLabel(day)}</label>`).join("")}</div></div>
        ${labelledField("Local time", `<input class="select-input" type="time" data-updates-field="time" value="${escapeHTML(form.time)}" />`)}
      </div>
      <p class="card-copy">${escapeHTML(scheduleSummary(data.settings, data.next_run_at, data.timezone))} The controller app must be running then; a run missed by more than an hour is skipped.</p>
    </section>`;
}

function sourceMarkup(form) {
  const radio = (source) => `<input type="radio" name="update-source" value="${source}" data-updates-field="source" ${form.source === source ? "checked" : ""} />`;
  return `
    <section class="diagnostics-card">
      <p class="eyebrow">Download source</p>
      <h2>Where updates come from</h2>
      <div class="target-list">
        ${targetOption(radio("online"), "Internet, through this controller")}
        ${targetOption(radio("directory"), "A directory on this computer")}
      </div>
      <div class="setup-grid">
        ${labelledField("Directory", `<input class="select-input" data-updates-field="directory" value="${escapeHTML(form.directory)}" placeholder="/Volumes/mirror/update-cache" autocomplete="off" ${form.source === "directory" ? "" : "disabled"} />`)}
      </div>
      <p class="card-copy">Nodes never need Internet access. In Internet mode the controller keeps every download in its data directory under <code>update-cache/&lt;host&gt;/&lt;path&gt;</code>, the layout a directory source needs, so the cache can be copied to an offline controller. Sources that need credentials, such as Ubuntu Pro, work only in Internet mode.</p>
    </section>`;
}

function overviewMarkup(data) {
  if (!data.nodes.length) return emptyState("No nodes yet", "Finish Setup before updating the cluster.");
  return `${operationMarkup(data)}${nodesMarkup(data)}
    <div class="diagnostics-grid">${scheduleMarkup(data, page.form)}${sourceMarkup(page.form)}</div>
    <div class="support-actions"><button class="button button-primary" type="button" data-updates-action="save" ${page.busy.has("save") ? "disabled" : ""}>Save settings</button></div>`;
}

function render() {
  const { data, busy } = page;
  const blocked = !data || data.checking || data.active_operation_id || busy.has("check") || busy.has("run")
    || data.nodes.some((node) => node.helper !== "ready");
  // The sudo password lives only in its input, so a poll re-render keeps that element.
  const password = root.querySelector("#update-sudo-password");
  const focused = password && document.activeElement === password;
  redraw(root, `
    <div class="page-intro split-intro">
      <div>
        <p class="eyebrow">Maintenance</p>
        <h1>Cluster updates</h1>
        <p class="lede">Check every DGX Spark for OS packages and firmware, download them while the model keeps serving, then install, reboot, and load that model again.</p>
      </div>
      <div class="intro-actions">
        <button class="button button-secondary" type="button" data-updates-action="check" ${blocked ? "disabled" : ""}>${data?.checking ? "Checking…" : "Check for updates"}</button>
        <button class="button button-danger" type="button" data-updates-action="run" ${blocked ? "disabled" : ""}>Update now</button>
      </div>
    </div>
    ${data ? overviewMarkup(data) : ""}`);
  const slot = root.querySelector("#update-sudo-password");
  if (password && slot) {
    slot.replaceWith(password);
    if (focused) password.focus();
  }
}
