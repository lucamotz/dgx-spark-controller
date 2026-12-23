// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

// Onboarding wizard: find Sparks on the LAN, confirm host keys, identify them
// with a read-only probe, check direct cluster links, and save nodes.json.
// Passwords never enter the controller: the operator authorises a key in their
// own terminal with the shown ssh-copy-id command.

import {
  apiFetch,
  apiPost,
  busyRunner,
  cardHeading,
  emptyState,
  errorNote,
  errorText,
  escapeHTML,
  factPairs,
  formatBytes,
  labelledField,
  redraw,
  selectOption,
  statusBadge,
  warningNotes,
} from "./ui-core.js";

const CONFIDENCE_TONES = { high: "success", medium: "working", low: "neutral" };
const KNOWN_HOSTS_NOTES = {
  match: { tone: "success", text: "matches your ~/.ssh/known_hosts" },
  mismatch: { tone: "danger", text: "differs from your ~/.ssh/known_hosts" },
  revoked: { tone: "danger", text: "revoked in your ~/.ssh/known_hosts" },
  absent: { tone: "neutral", text: "not in your known_hosts" },
};

const wizard = {
  overview: { default_targets: [], ssh_keys: [], default_ssh_user: "" },
  targets: null, // The typed subnets; null until the operator edits the default ones.
  manualHost: "",
  scan: null,
  selected: new Map(), // Node entries by host.
  busy: new Set(),
  generatedPublicKey: "",
  replace: false,
};

let ctx = null;
let root = null;
let scanTimer = null;

const withBusy = busyRunner(wizard.busy, render, (error) => ctx.toast(errorText(error), "danger"));

// How one presented host key compares with the operator's own known_hosts;
// null when the controller could not read it.
export function knownHostsNote(status) {
  return KNOWN_HOSTS_NOTES[status] || null;
}

export function hostKeyConflict(keys) {
  return keys.some((key) => ["mismatch", "revoked"].includes(key.user_known_hosts));
}

export function fingerprintListMarkup(keys) {
  const items = keys.map((key) => {
    const note = knownHostsNote(key.user_known_hosts);
    return `<li class="fingerprint-item"><span class="fingerprint-type">${escapeHTML(key.key_type)}</span><code class="fingerprint-value">${escapeHTML(key.fingerprint_sha256)}</code>${note ? `<span class="known-hosts-note" data-tone="${note.tone}">${escapeHTML(note.text)}</span>` : ""}</li>`;
  }).join("");
  return items ? `<ul class="fingerprint-list">${items}</ul>` : "";
}

export function hostKeyConflictMarkup(keys) {
  if (!hostKeyConflict(keys)) return "";
  return `<p class="setup-error" role="alert"><strong>This host key does not match your ~/.ssh/known_hosts.</strong> The node may have been reinstalled, or another machine may be answering at this address. Compare the fingerprint on the node's own console before trusting it.</p>`;
}

export function mountSetup(element, context) {
  root = element;
  ctx = context;
  root.addEventListener("click", onClick);
  root.addEventListener("change", onChange);
  root.addEventListener("input", (event) => updateField(event.target));
}

export async function refreshSetup() {
  try {
    wizard.overview = await apiFetch("/setup");
    for (const entry of wizard.selected.values()) {
      if (!entry.identity) entry.user ||= wizard.overview.default_ssh_user;
    }
  } catch (error) {
    ctx.toast(error.message, "danger");
  }
  render();
}

// What the wizard has learned from a node's SSH server: nothing yet.
function unknownServer() {
  return { hostKeys: [], identity: null, error: null, links: {}, nodeId: "", displayName: "", modelRoot: "" };
}

// The entry of a selected node; selects the host if it is not yet.
function nodeEntry(host) {
  if (!wizard.selected.has(host)) {
    wizard.selected.set(host, {
      host,
      port: "22", // As typed; empty means 22.
      user: wizard.overview.default_ssh_user,
      keyId: wizard.overview.ssh_keys[0]?.id || "",
      ...unknownServer(),
    });
  }
  return wizard.selected.get(host);
}

// The part of a request that names a node's SSH server.
function sshServer({ host, port }) {
  return { host, port: Number(port || 22) };
}

function identifiedNodes() {
  return [...wizard.selected.values()].filter((entry) => entry.identity);
}

function scanPath() {
  return `/setup/scans/${encodeURIComponent(wizard.scan.id)}`;
}

async function startScan() {
  const targets = root.querySelector("#setup-targets").value.split(/[\s,]+/).filter(Boolean);
  await withBusy("scan", async () => {
    applyScan((await apiPost("/setup/scans", targets.length ? { targets } : {})).scan);
    pollScan();
  });
}

function applyScan(scan) {
  wizard.scan = scan;
  if (scan.state === "running") return;
  for (const candidate of scan.candidates) {
    if (candidate.likely_spark) nodeEntry(candidate.address);
  }
}

function pollScan() {
  window.clearTimeout(scanTimer);
  if (wizard.scan.state !== "running") return;
  scanTimer = window.setTimeout(async () => {
    try {
      applyScan((await apiFetch(scanPath())).scan);
    } catch (error) {
      ctx.toast(error.message, "danger");
      wizard.scan = { ...wizard.scan, state: "failed" };
    }
    render();
    pollScan();
  }, 700);
}

async function loadHostKeys(entry) {
  entry.hostKeys = (await apiPost("/setup/host-keys", sshServer(entry))).keys;
}

async function trustHostKeys(entry) {
  const keys = entry.hostKeys;
  const confirmed = await ctx.requestConfirmation({
    title: `Trust ${entry.host}?`,
    message: "Only continue if these fingerprints match the node. Compare them on its console with: ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub",
    details: hostKeyConflictMarkup(keys) + fingerprintListMarkup(keys),
    confirmLabel: "Trust host key",
  });
  if (!confirmed) return;
  await withBusy(`hostkey:${entry.host}`, async () => {
    const fingerprints = keys.map((key) => key.fingerprint_sha256);
    await apiPost("/setup/host-keys/trust", { ...sshServer(entry), fingerprints });
    await loadHostKeys(entry);
  });
}

async function identify(entry) {
  if (!entry.user || !entry.keyId) {
    ctx.toast("Enter the SSH user and choose a key first.", "danger");
    return;
  }
  await withBusy(`identify:${entry.host}`, async () => {
    const { identity } = await apiPost("/setup/identify", {
      ...sshServer(entry),
      user: entry.user,
      key_id: entry.keyId,
    });
    if (identity.ok) {
      entry.identity = identity;
      entry.error = null;
      entry.nodeId ||= identity.suggested.id;
      entry.displayName ||= identity.suggested.display_name;
      entry.modelRoot ||= identity.suggested.model_roots[0];
    } else {
      entry.identity = null;
      entry.error = identity;
    }
  });
}

async function checkLinks(entry) {
  await withBusy(`links:${entry.host}`, async () => {
    entry.links = (await apiPost("/setup/links", sshServer(entry))).links;
  });
}

async function generateKey() {
  await withBusy("keygen", async () => {
    const { public_key: publicKey, key } = await apiPost("/setup/ssh-keys");
    wizard.generatedPublicKey = publicKey;
    wizard.overview.ssh_keys = (await apiFetch("/setup/ssh-keys")).items;
    for (const entry of wizard.selected.values()) entry.keyId ||= key.id;
  });
}

async function saveNodes() {
  const nodes = identifiedNodes();
  if (!nodes.length) {
    ctx.toast("Identify at least one node before saving.", "danger");
    return;
  }
  const confirmed = await ctx.requestConfirmation({
    title: "Save cluster configuration?",
    message: `Write ${nodes.length} node(s) to the local nodes.json${wizard.replace ? ", replacing the existing configuration" : ""}. Nothing changes on the nodes.`,
    confirmLabel: "Save configuration",
  });
  if (!confirmed) return;
  await withBusy("save", async () => {
    await apiPost("/setup/nodes", {
      replace: wizard.replace,
      nodes: nodes.map((entry) => ({
        ...sshServer(entry),
        key_id: entry.keyId,
        node_id: entry.nodeId,
        display_name: entry.displayName,
        model_root: entry.modelRoot,
      })),
    });
    ctx.toast("Cluster configuration saved.", "success");
    await ctx.refresh();
    ctx.showPage("dashboard");
  });
}

function onClick(event) {
  const button = event.target.closest("[data-setup-action]");
  if (!button) return;
  const { setupAction: action, host, copy } = button.dataset;
  if (action === "scan") startScan();
  else if (action === "cancel-scan") apiPost(`${scanPath()}/cancel`);
  else if (action === "add-manual") {
    const manualHost = wizard.manualHost.trim();
    if (manualHost) { nodeEntry(manualHost); wizard.manualHost = ""; render(); }
  } else if (action === "remove") { wizard.selected.delete(host); render(); }
  else if (action === "host-keys") withBusy(`hostkey:${host}`, () => loadHostKeys(nodeEntry(host)));
  else if (action === "trust") trustHostKeys(nodeEntry(host));
  else if (action === "identify") identify(nodeEntry(host));
  else if (action === "links") checkLinks(nodeEntry(host));
  else if (action === "keygen") generateKey();
  else if (action === "copy") ctx.copy(copy);
  else if (action === "save") saveNodes();
}

function onChange(event) {
  const field = event.target;
  if (field.matches("[data-candidate]")) {
    if (field.checked) nodeEntry(field.dataset.candidate);
    else wizard.selected.delete(field.dataset.candidate);
    render();
  } else if (field.id === "setup-replace") {
    wizard.replace = field.checked;
  } else {
    updateField(field);
  }
}

function updateField(field) {
  if (field.id === "setup-targets") wizard.targets = field.value;
  if (field.id === "setup-manual-host") wizard.manualHost = field.value;
  const { nodeField: name, host } = field.dataset;
  if (!name) return;
  const entry = nodeEntry(host);
  const value = field.value.trim();
  if (value === entry[name]) return;
  entry[name] = value;
  if (!["user", "keyId", "port"].includes(name)) return;
  const learned = entry.hostKeys.length || entry.identity || entry.error;
  if (name === "port") Object.assign(entry, unknownServer());
  else Object.assign(entry, { identity: null, error: null });
  if (name === "user") entry.modelRoot = ""; // Suggested from the home directory of the user.
  if (learned) redrawAround(field);
}

// The field being typed in keeps its element, so the redraw does not interrupt the operator.
function redrawAround(field) {
  const { nodeField, host } = field.dataset;
  render();
  root.querySelector(`[data-node-field="${nodeField}"][data-host="${CSS.escape(host)}"]`).replaceWith(field);
  field.focus();
}

// A command or public key with a button that copies it.
function copyableText(text, buttonLabel) {
  return `<div class="setup-command"><code>${escapeHTML(text)}</code><button class="text-button" type="button" data-setup-action="copy" data-copy="${escapeHTML(text)}">${escapeHTML(buttonLabel)}</button></div>`;
}

function renderCandidate(candidate) {
  const serving = candidate.served_models.length ? ` · serving ${candidate.served_models.join(", ")}` : "";
  return `
    <label class="target-option">
      <input type="checkbox" data-candidate="${escapeHTML(candidate.address)}" ${wizard.selected.has(candidate.address) ? "checked" : ""} />
      <span class="target-copy">
        <span class="target-name">${escapeHTML(candidate.hostname || candidate.address)} <span class="setup-muted">${escapeHTML(candidate.address)}</span></span>
        <span class="target-detail">${escapeHTML((candidate.reasons.join(" · ") || "SSH reachable") + serving)}</span>
      </span>
      ${statusBadge(candidate.likely_spark ? `likely Spark · ${candidate.confidence}` : "other host", CONFIDENCE_TONES[candidate.confidence])}
    </label>`;
}

function renderScan() {
  const { scan } = wizard;
  if (!scan) return `<p class="field-help">The scan covers private subnets only and reads SSH banners; it never logs in.</p>`;
  const progress = scan.progress.total ? Math.round((scan.progress.done / scan.progress.total) * 100) : 0;
  const header = scan.state === "running"
    ? `<progress class="setup-progress" max="100" value="${progress}"></progress><p class="field-help">Scanning ${escapeHTML(scan.targets.join(", "))} · ${progress}%</p>`
    : `<p class="field-help">Scan ${escapeHTML(scan.state)} · ${scan.candidates.length} host(s) with SSH found.</p>`;
  if (scan.error) return header + errorNote(scan.error.message);
  return `${header}<div class="target-list">${scan.candidates.map(renderCandidate).join("")}</div>`;
}

function keyOptions(selected) {
  return wizard.overview.ssh_keys.map((key) => selectOption(key.id, `${key.display_path} (${key.source})`, key.id === selected)).join("")
    || `<option value="">No SSH key found</option>`;
}

// A text input bound to one field of a node entry; `attributes` is fixed markup.
function nodeInput(entry, field, label, attributes = "") {
  return labelledField(label, `<input class="select-input" data-node-field="${field}" data-host="${escapeHTML(entry.host)}" value="${escapeHTML(entry[field])}" ${attributes} />`);
}

function renderIdentifyError({ message, copy_id_command: command }) {
  return `<div class="setup-error"><strong>${escapeHTML(message)}</strong>${command ? `
    <p>Authorise the key by running this in your own terminal (it asks for the node password there, never here):</p>
    ${copyableText(command, "Copy")}` : ""}</div>`;
}

function renderIdentity(entry) {
  if (entry.error) return renderIdentifyError(entry.error);
  const { identity } = entry;
  if (!identity) return "";
  const connectx = identity.interfaces.filter((item) => item.is_connectx && item.addresses.length);
  const facts = [
    ["Host name", identity.hostname],
    ["System", identity.product_name || identity.sys_vendor || "unknown"],
    ["GPU", identity.gpus.join(", ") || "none"],
    ["Memory", identity.memory_total_bytes ? formatBytes(identity.memory_total_bytes) : "unknown"],
    ["Docker", identity.docker_version || "not usable"],
    ["Free disk (home)", identity.disk_free_bytes ? formatBytes(identity.disk_free_bytes) : "unknown"],
    ["Cluster links", connectx.map((item) => `${item.name} ${item.addresses.join(" ")}`).join(", ") || "none detected"],
    ["HF token on node", identity.hf_token_present ? "present" : "not found"],
  ];
  const links = Object.entries(entry.links).map(([peer, ok]) => `${peer}: ${ok ? "reachable" : "unreachable"}`).join(" · ");
  return `
    <div class="setup-identity" data-spark="${identity.is_dgx_spark}">
      <p>${identity.is_dgx_spark ? statusBadge("DGX Spark identified", "success") : statusBadge("Not a DGX Spark", "working")} ${escapeHTML(identity.spark_evidence.join(" · "))}</p>
      <dl class="facts-list">${factPairs(facts)}</dl>
      ${warningNotes(identity.warnings)}
      ${links ? `<p class="field-help">Direct links from this node: ${escapeHTML(links)}</p>` : ""}
      <div class="setup-grid">
        ${nodeInput(entry, "nodeId", "Node id")}
        ${nodeInput(entry, "displayName", "Display name")}
        ${nodeInput(entry, "modelRoot", "Model root")}
      </div>
    </div>`;
}

function renderNode(entry) {
  const host = escapeHTML(entry.host);
  const busy = (task) => wizard.busy.has(`${task}:${entry.host}`);
  const button = (action, label, task, variant = "button-secondary") =>
    `<button class="button ${variant}" type="button" data-setup-action="${action}" data-host="${host}" ${busy(task) ? "disabled" : ""}>${label}</button>`;
  // An answer must not arrive for a connection that has changed meanwhile.
  const locked = ["hostkey", "identify", "links"].some(busy) ? "disabled" : "";
  const keys = entry.hostKeys;
  let hostKeyStep = button("host-keys", "Fetch host key", "hostkey");
  if (keys.length) {
    hostKeyStep = keys.every((key) => key.trusted)
      ? statusBadge("trusted", "success")
      : button("trust", "Trust fingerprint…", "hostkey");
  }
  const identifyLabel = entry.identity ? "Identify again" : "Identify";
  return `
    <article class="setup-node">
      <div class="card-heading-row">
        <div><p class="eyebrow">Node</p><h3>${host}</h3></div>
        <button class="text-button" type="button" data-setup-action="remove" data-host="${host}">Remove</button>
      </div>
      <div class="setup-grid">
        ${nodeInput(entry, "user", "SSH user", `placeholder="the Linux user on the Spark" autocomplete="off" ${locked}`)}
        ${nodeInput(entry, "port", "SSH port", `type="number" min="1" max="65535" placeholder="22" ${locked}`)}
        ${labelledField("SSH key", `<select class="select-input" data-node-field="keyId" data-host="${host}" ${locked}>${keyOptions(entry.keyId)}</select>`)}
      </div>
      <div class="setup-step">
        <span class="setup-step-label">1. Host key</span>
        ${hostKeyStep}
      </div>
      ${fingerprintListMarkup(keys)}
      ${hostKeyConflictMarkup(keys)}
      <div class="setup-step">
        <span class="setup-step-label">2. Identify (read-only)</span>
        ${button("identify", busy("identify") ? "Identifying…" : identifyLabel, "identify", "button-primary")}
        ${entry.identity && identifiedNodes().length > 1 ? button("links", "Check direct links", "links") : ""}
      </div>
      ${renderIdentity(entry)}
    </article>`;
}

function renderFindStep() {
  const scanning = wizard.scan?.state === "running";
  return `
    <section class="diagnostics-card setup-section">
      ${cardHeading("Step 1", "Find nodes", scanning ? `<button class="button button-secondary" type="button" data-setup-action="cancel-scan">Cancel scan</button>` : "")}
      <div class="setup-grid setup-grid-wide">
        ${labelledField("Private subnets to scan", `<input class="select-input" id="setup-targets" value="${escapeHTML(wizard.targets ?? wizard.overview.default_targets.join(", "))}" placeholder="192.168.1.0/24" autocomplete="off" />`)}
        <div class="field-group setup-actions"><button class="button button-primary" type="button" data-setup-action="scan" ${scanning || wizard.busy.has("scan") ? "disabled" : ""}>${scanning ? "Scanning…" : "Scan network"}</button></div>
      </div>
      ${renderScan()}
      <div class="setup-grid setup-grid-wide">
        ${labelledField("Or add a host by address or name", `<input class="select-input" id="setup-manual-host" value="${escapeHTML(wizard.manualHost)}" placeholder="spark-1a2b.local" autocomplete="off" />`)}
        <div class="field-group setup-actions"><button class="button button-secondary" type="button" data-setup-action="add-manual">Add host</button></div>
      </div>
    </section>`;
}

function renderConnectStep() {
  const nodes = [...wizard.selected.values()];
  return `
    <section class="diagnostics-card setup-section">
      ${cardHeading("Step 2", "Connect and identify", `<button class="button button-secondary" type="button" data-setup-action="keygen" ${wizard.busy.has("keygen") ? "disabled" : ""}>Create a controller SSH key</button>`)}
      <p class="card-copy">Use the key NVIDIA Sync created, your own SSH key, or a dedicated controller key. The controller authenticates with keys only.</p>
      ${wizard.generatedPublicKey ? copyableText(wizard.generatedPublicKey, "Copy public key") : ""}
      ${nodes.map(renderNode).join("") || emptyState("No nodes selected", "Select scan results or add a host above.")}
    </section>`;
}

function renderSaveStep() {
  const identified = identifiedNodes().length;
  return `
    <section class="diagnostics-card setup-section">
      ${cardHeading("Step 3", "Save the cluster")}
      <p class="card-copy">${identified} of ${wizard.selected.size} selected node(s) identified. Saving writes the local configuration and reloads the controller; remote models keep running.</p>
      ${wizard.overview.nodes_file_exists ? `<label class="confirm-row"><input type="checkbox" id="setup-replace" ${wizard.replace ? "checked" : ""} /> Replace the existing configuration instead of merging these nodes into it.</label>` : ""}
      <div class="intro-actions"><button class="button button-primary" type="button" data-setup-action="save" ${identified && !wizard.busy.has("save") ? "" : "disabled"}>Save configuration</button></div>
    </section>`;
}

function render() {
  redraw(root, `
    <div class="page-intro">
      <p class="eyebrow">${wizard.overview.setup_required ? "First run" : "Cluster membership"}</p>
      <h1>Connect your DGX Spark cluster</h1>
      <p class="lede">Find Sparks on your network, confirm each node's SSH host key, identify it with a read-only probe, and save the cluster. Nothing on a node changes during setup.</p>
    </div>
    ${renderFindStep()}${renderConnectStep()}${renderSaveStep()}`);
}
