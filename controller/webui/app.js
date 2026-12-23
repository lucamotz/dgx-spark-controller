import {
  apiFetch,
  apiPost,
  bindClicks,
  controllerStatus,
  copyText,
  countLabel,
  errorText,
  escapeHTML,
  factPairs,
  formatDate,
  formatRelativeTime,
  isTerminalOperation,
  labelledField,
  nodesObservedAfter,
  normalizeDeployment,
  normalizeNode,
  normalizeOperation,
  normalizeProfile,
  operationFromPayload,
  selectOption,
  startPoller,
  switchStopEntries,
  trapModalFocus,
  watchdogLines,
} from "./ui-core.js";
import { monitorStatus, renderDashboard, renderTelemetry } from "./ui-dashboard.js";
import { compatibleTargetNodes, deployFormMarkup, profileNodeCount, renderModelCatalog } from "./ui-models.js";
import { operationLogs, renderOperations } from "./ui-operations.js";
import { mountRecipes, refreshRecipes } from "./ui-recipes.js";
import { mountSetup, refreshSetup } from "./ui-setup.js";
import { mountUpdates, refreshUpdates } from "./ui-updates.js";

const PAGES = ["dashboard", "models", "recipes", "operations", "updates", "diagnostics", "setup"];

const state = {
  nodes: [],
  models: [],
  profiles: [],
  deployments: [],
  operations: [],
  warnings: [],
  watchdog: { paused: false, deployments: [] },
  health: {},
  setup: null, // Until the first snapshot sets it, the lists above are unknown, not empty.
  setupRedirected: false,
  selectedOperationId: null,
  modelFilter: "all",
  operationQuery: "",
  syncing: false,
  lastSync: null,
  page: "dashboard",
  telemetry: new Map(),
  monitoringPaused: false,
  telemetryFailed: false,
};

const elements = {
  apiStatus: document.querySelector("#api-status"),
  apiStatusLabel: document.querySelector("#api-status .connection-label"),
  syncTime: document.querySelector("#sync-time"),
  globalNotice: document.querySelector("#global-notice"),
  refreshButton: document.querySelector("#refresh-button"),
  reconcileButton: document.querySelector("#reconcile-button"),
  recoverButton: document.querySelector("#recover-button"),
  watchdogBadge: document.querySelector("#watchdog-badge"),
  watchdogList: document.querySelector("#watchdog-list"),
  watchdogToggle: document.querySelector("#watchdog-toggle"),
  dashboardLoadButton: document.querySelector("#dashboard-load-button"),
  monitorStatus: document.querySelector("#monitor-status"),
  monitorToggle: document.querySelector("#monitor-toggle"),
  summary: document.querySelector("#summary-grid"),
  nodes: document.querySelector("#node-grid"),
  recentOperations: document.querySelector("#recent-operation-list"),
  models: document.querySelector("#model-grid"),
  operations: document.querySelector("#operation-list"),
  operationDetail: document.querySelector("#operation-detail"),
  operationCount: document.querySelector("#operation-count"),
  operationSearch: document.querySelector("#operation-search"),
  healthBadge: document.querySelector("#health-badge"),
  healthFacts: document.querySelector("#health-facts"),
  healthRefresh: document.querySelector("#health-refresh-button"),
  warningCount: document.querySelector("#warning-count"),
  warningList: document.querySelector("#warning-list"),
  supportPreview: document.querySelector("#support-preview"),
  copySupport: document.querySelector("#copy-support-button"),
  openUIDocs: document.querySelector("#open-ui-docs-button"),
  toast: document.querySelector("#toast"),
  deployBackdrop: document.querySelector("#deploy-modal-backdrop"),
  deployModal: document.querySelector("#deploy-modal"),
  deployForm: document.querySelector("#deploy-form"),
  deployFormContent: document.querySelector("#deploy-form-content"),
  deploySubmit: document.querySelector("#deploy-submit-button"),
  deployClose: document.querySelector("#deploy-modal-close"),
  deployCancel: document.querySelector("#deploy-cancel-button"),
  logBackdrop: document.querySelector("#log-modal-backdrop"),
  logModal: document.querySelector("#log-modal"),
  logClose: document.querySelector("#log-modal-close"),
  logMeta: document.querySelector("#log-modal-meta"),
  logView: document.querySelector("#log-view"),
  logCopy: document.querySelector("#log-copy-button"),
  confirmBackdrop: document.querySelector("#confirm-modal-backdrop"),
  confirmModal: document.querySelector("#confirm-modal"),
  confirmTitle: document.querySelector("#confirm-modal-title"),
  confirmMessage: document.querySelector("#confirm-modal-message"),
  confirmDetails: document.querySelector("#confirm-modal-details"),
  confirmAccept: document.querySelector("#confirm-modal-accept"),
  confirmCancel: document.querySelector("#confirm-modal-cancel"),
  confirmClose: document.querySelector("#confirm-modal-close"),
};

// In Escape priority order: Escape closes only the first open dialog.
const MODALS = [
  {
    backdrop: elements.deployBackdrop,
    dialog: elements.deployModal,
    closeButtons: [elements.deployClose, elements.deployCancel],
    close: () => hideModal(elements.deployBackdrop),
  },
  {
    backdrop: elements.logBackdrop,
    dialog: elements.logModal,
    closeButtons: [elements.logClose],
    close: () => hideModal(elements.logBackdrop),
  },
  {
    backdrop: elements.confirmBackdrop,
    dialog: elements.confirmModal,
    closeButtons: [elements.confirmClose, elements.confirmCancel],
    close: () => closeConfirmation(false),
  },
];

const deployContext = { profileId: null, targetNodeIds: [], conflictConfirmed: false };
let followed = null; // The operation being polled, as { id, stop }.
let telemetryPending = false;
let modalReturnFocus = null;
let logOperationId = null; // The operation that the log window was opened for last.
let toastTimer = null;
let pendingConfirmation = null;

function setApiStatus(kind, label) {
  elements.apiStatus.dataset.state = kind;
  elements.apiStatusLabel.textContent = label;
}

function setNotice(message, tone = "danger") {
  if (!message) {
    elements.globalNotice.hidden = true;
    elements.globalNotice.textContent = "";
    return;
  }
  elements.globalNotice.hidden = false;
  elements.globalNotice.dataset.tone = tone;
  elements.globalNotice.innerHTML = `<span aria-hidden="true">!</span><span>${escapeHTML(message)}</span>`;
}

function toast(message, tone = "neutral") {
  window.clearTimeout(toastTimer);
  elements.toast.hidden = false;
  elements.toast.dataset.tone = tone;
  elements.toast.textContent = message;
  toastTimer = window.setTimeout(() => { elements.toast.hidden = true; }, 4200);
}

async function copyWithToast(text, message) {
  try {
    await copyText(text);
    toast(message, "success");
  } catch {
    toast("The browser did not allow copying. Select the text and copy it with the keyboard.", "danger");
  }
}

function showModal(backdrop, dialog) {
  modalReturnFocus = document.activeElement;
  backdrop.hidden = false;
  window.setTimeout(() => dialog.focus(), 0);
}

function hideModal(backdrop) {
  backdrop.hidden = true;
  modalReturnFocus?.focus();
}

// `details` is markup built by a module helper that escapes every value.
function requestConfirmation({ title, message, details = "", confirmLabel }) {
  if (pendingConfirmation) pendingConfirmation(false);
  elements.confirmTitle.textContent = title;
  elements.confirmMessage.textContent = message;
  elements.confirmDetails.innerHTML = details;
  elements.confirmDetails.hidden = !details;
  elements.confirmAccept.textContent = confirmLabel;
  showModal(elements.confirmBackdrop, elements.confirmModal);
  return new Promise((resolve) => { pendingConfirmation = resolve; });
}

function closeConfirmation(confirmed) {
  if (elements.confirmBackdrop.hidden) return;
  const resolve = pendingConfirmation;
  pendingConfirmation = null;
  hideModal(elements.confirmBackdrop);
  if (resolve) resolve(confirmed);
}

function applySnapshot(payload) {
  state.nodes = payload.nodes.map(normalizeNode);
  state.models = payload.models;
  state.profiles = payload.profiles.map(normalizeProfile);
  state.deployments = payload.deployments.map(normalizeDeployment);
  state.operations = payload.operations.map(normalizeOperation);
  state.warnings = payload.warnings;
  state.watchdog = payload.watchdog;
  state.health = payload.health;
  state.setup = payload.setup;
  state.lastSync = new Date().toISOString();
}

// Asks in short steps, because a browser gives up on an answer that takes too long.
async function controllerLoaded() {
  while ((await apiFetch("/api/health")).loading) {
    setNotice("The controller is contacting the nodes. This can take a minute or longer if a node is switched off or out of reach.", "neutral");
    await new Promise((resolve) => window.setTimeout(resolve, 1000));
  }
}

async function loadSnapshot({ quiet = false } = {}) {
  if (state.syncing) return;
  const first = !state.setup;
  state.syncing = true;
  if (!quiet) {
    setApiStatus("loading", "Syncing");
    elements.refreshButton.classList.add("is-spinning");
  }
  try {
    if (first) await controllerLoaded();
    applySnapshot(await apiFetch("/bootstrap"));
  } catch (error) {
    setApiStatus("error", "Controller offline");
    setNotice(errorText(error));
    renderAll();
    return;
  } finally {
    state.syncing = false;
    elements.refreshButton.classList.remove("is-spinning");
  }

  const status = controllerStatus(state.setup);
  setApiStatus(status.state, status.label);
  elements.syncTime.textContent = `last sync ${formatRelativeTime(state.lastSync)}`;
  setNotice("");
  if (state.setup.config_error) {
    setNotice(`The controller could not load its configuration: ${state.setup.config_error.message}`);
  } else if (state.setup.setup_required) {
    setNotice("No DGX Spark nodes are configured yet. Use Setup to find and connect them.", "neutral");
    if (!state.setupRedirected && state.page === "dashboard") {
      state.setupRedirected = true;
      showPage("setup");
    }
  }
  elements.dashboardLoadButton.disabled = false;
  elements.recoverButton.disabled = false;
  elements.copySupport.disabled = false;
  renderAll();
  if (first && state.page === "recipes") refreshRecipes(); // It was drawn without the nodes.
  watchActiveOperation();
}

function renderAll() {
  if (state.setup) renderDashboard(state, { summary: elements.summary, nodes: elements.nodes, recentOperations: elements.recentOperations }, {
    onNodeAction: handleNodeAction,
    onOperationSelect: selectOperation,
  });
  renderModelsPage();
  renderOperationsPage();
  renderDiagnostics();
  updateTelemetry();
}

function renderModelsPage() {
  if (state.setup) renderModelCatalog(elements.models, state, state.modelFilter, openDeployModal);
}

function renderOperationsPage() {
  if (state.setup) renderOperations({ list: elements.operations, detail: elements.operationDetail, count: elements.operationCount }, state, {
    query: state.operationQuery,
    onSelect: selectOperation,
    onLogs: openLogs,
    onCancel: cancelOperation,
  });
}

function showPage(page) {
  // A new page starts at its top instead of inheriting the old scroll offset.
  if (state.page && state.page !== page) window.scrollTo(0, 0);
  state.page = page;
  document.querySelectorAll("[data-page]").forEach((section) => {
    const active = section.dataset.page === page;
    section.classList.toggle("is-active", active);
    section.hidden = !active;
  });
  document.querySelectorAll("[data-page-link]").forEach((link) => {
    const active = link.dataset.pageLink === page;
    link.classList.toggle("is-active", active);
    if (link.tagName === "BUTTON") {
      if (active) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
  });
  if (window.location.hash !== `#${page}`) window.history.replaceState(null, "", `#${page}`);
  if (page === "setup") refreshSetup();
  if (page === "recipes") refreshRecipes();
  if (page === "updates") refreshUpdates();
  updateTelemetry();
  refreshTelemetry();
}

function monitoringActive() {
  return state.page === "dashboard" && !document.hidden && !state.monitoringPaused;
}

function updateTelemetry() {
  const options = { paused: !monitoringActive(), failed: state.telemetryFailed };
  renderTelemetry(elements.nodes, state.telemetry, options);
  const monitor = monitorStatus(state.nodes, state.telemetry, options);
  elements.monitorStatus.textContent = monitor.label;
  elements.monitorStatus.dataset.state = monitor.state;
  elements.monitorToggle.textContent = state.monitoringPaused ? "Resume monitoring" : "Pause monitoring";
  elements.monitorToggle.setAttribute("aria-pressed", String(state.monitoringPaused));
}

async function refreshTelemetry() {
  if (!monitoringActive() || telemetryPending) return;
  telemetryPending = true;
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 30000);
  try {
    const payload = await apiFetch("/telemetry", { signal: controller.signal });
    state.telemetry = new Map(payload.items.map((sample) => [sample.node_id, sample]));
    state.telemetryFailed = false;
  } catch {
    state.telemetryFailed = true;
  } finally {
    window.clearTimeout(timeout);
    telemetryPending = false;
    updateTelemetry();
  }
}

function setBadge(badge, label, tone) {
  badge.textContent = label;
  badge.dataset.tone = tone;
}

function warningItems(lines, emptyText) {
  return lines.map((line) => `<div class="warning-item">${escapeHTML(line)}</div>`).join("")
    || `<div class="warning-item" data-tone="success">${escapeHTML(emptyText)}</div>`;
}

function renderDiagnostics() {
  const { health } = state;
  if (health.status === "ok") setBadge(elements.healthBadge, "Available", "success");
  else setBadge(elements.healthBadge, "Unknown", "neutral");
  elements.healthFacts.innerHTML = factPairs([
    ["API status", health.status || "not checked"],
    ["Controller version", health.version || "not reported"],
    ["Schema", health.schema_version || "not reported"],
    ["Last sync", state.lastSync ? formatDate(state.lastSync) : "not recorded"],
  ]);
  if (!state.setup) return;
  const warnings = [...state.warnings, ...state.nodes.flatMap((node) => node.warnings.map((warning) => `${node.name}: ${warning}`))];
  elements.warningCount.textContent = countLabel(warnings.length, "item");
  elements.warningList.innerHTML = warningItems(warnings, "No warnings reported by the latest observation.");
  const { paused } = state.watchdog;
  if (paused) setBadge(elements.watchdogBadge, "Paused", "warning");
  else setBadge(elements.watchdogBadge, "On", "success");
  elements.watchdogToggle.textContent = paused ? "Resume automatic recovery" : "Pause automatic recovery";
  elements.watchdogList.innerHTML = warningItems(watchdogLines(state.watchdog), "No deployment is serving.");
  elements.supportPreview.textContent = JSON.stringify(buildSupportContext(), null, 2);
}

function buildSupportContext() {
  return {
    generated_at: new Date().toISOString(),
    controller: state.health,
    nodes: state.nodes.map((node) => ({
      id: node.id,
      name: node.name,
      address: node.address,
      state: node.state,
      endpoint: node.endpoint,
      model_alias: node.modelAlias,
      runtime: node.runtime,
      memory: node.memory,
      gpu: node.gpu,
      last_refresh: node.lastRefresh,
    })),
    operations: state.operations.slice(0, 20).map((operation) => ({
      id: operation.id,
      action: operation.action,
      state: operation.state,
      phase: operation.phase,
      progress: operation.progress_percent,
      requested_at: operation.requestedAt,
      profile_id: operation.profileId,
    })),
    warnings: state.warnings,
  };
}

async function runHealthCheck() {
  elements.healthRefresh.disabled = true;
  try {
    state.health = await apiFetch("/api/health");
    const status = controllerStatus(state.health);
    setApiStatus(status.state, status.label);
    renderDiagnostics();
    toast("Health check complete.", "success");
  } catch (error) {
    state.health = { status: "error", message: error.message };
    setApiStatus("error", "Controller offline");
    renderDiagnostics();
    toast(error.message, "danger");
  } finally {
    elements.healthRefresh.disabled = false;
  }
}

function selectOperation(operationId) {
  state.selectedOperationId = operationId;
  showPage("operations");
  renderAll();
  const selected = state.operations.find((operation) => operation.id === operationId);
  if (selected && !isTerminalOperation(selected)) startOperationPolling(selected.id);
}

function mergeOperation(operation) {
  const index = state.operations.findIndex((item) => item.id === operation.id);
  if (index < 0) state.operations.unshift(operation);
  else state.operations[index] = { ...state.operations[index], ...operation };
}

async function refreshOperation(operationId) {
  try {
    const operation = normalizeOperation(await apiFetch(`/operations/${encodeURIComponent(operationId)}`));
    mergeOperation(operation);
    renderAll();
    return operation;
  } catch (error) {
    toast(error.message, "danger");
    return null;
  }
}

// Bounded: the background snapshot poll still catches a node observed later.
async function loadSnapshotAfter(operation) {
  for (let attempt = 0; attempt < 5; attempt += 1) {
    if (attempt) await new Promise((resolve) => window.setTimeout(resolve, 1800));
    await loadSnapshot({ quiet: true });
    if (nodesObservedAfter(operation, state.nodes)) return;
  }
}

function startOperationPolling(operationId) {
  followed?.stop();
  const poll = { id: operationId };
  followed = poll;
  poll.stop = startPoller(async () => {
    const operation = await refreshOperation(operationId);
    if (!operation || !isTerminalOperation(operation)) return;
    poll.stop();
    if (followed === poll) followed = null; // A late answer leaves the poll that replaced this one alone.
    await loadSnapshotAfter(operation);
    if (operation.state === "succeeded") toast("Operation completed.", "success");
    else toast("Operation needs attention.", "danger");
  }, 1800);
}

// Follows the newest running operation, or on the Operations page the selected one while it runs.
function watchActiveOperation() {
  const running = state.operations.filter((operation) => !isTerminalOperation(operation));
  const reading = state.page === "operations";
  const active = (reading && running.find((operation) => operation.id === state.selectedOperationId)) || running[0];
  if (!active || active.id === followed?.id) return;
  if (!reading || !state.selectedOperationId) state.selectedOperationId = active.id;
  startOperationPolling(active.id);
}

// Sends a mutation, then follows the operation it queued or reloads the snapshot.
async function runMutation(label, request) {
  try {
    const operation = operationFromPayload(await request());
    if (operation) {
      mergeOperation(operation);
      state.selectedOperationId = operation.id;
      renderAll();
      startOperationPolling(operation.id);
      toast(`${label} started. Progress will remain visible if you reload.`, "success");
    } else {
      toast(`${label} accepted. Refreshing observations.`, "success");
      await loadSnapshot({ quiet: true });
    }
  } catch (error) {
    setNotice(errorText(error));
    toast(`${label} failed.`, "danger");
  }
}

function handleNodeAction(action, nodeId) {
  if (action === "load") openDeployModal(null, nodeId);
  else if (action === "unload") unloadNode(state.nodes.find((node) => node.id === nodeId));
  else if (action === "refresh") runMutation("Observation refresh", () => apiPost(`/nodes/${encodeURIComponent(nodeId)}/refresh`));
}

async function unloadNode({ deployment }) {
  if (!deployment) return toast("No managed deployment is attached to this node.");
  const affectedNodes = deployment.nodeIds.map((id) => state.nodes.find((node) => node.id === id)?.name || id);
  const confirmed = await requestConfirmation({
    title: "Unload active model?",
    message: `Unload the active model from ${affectedNodes.join(", ")}? This stops the remote deployment; closing the app does not.`,
    confirmLabel: "Unload model",
  });
  if (!confirmed) return;
  await runMutation("Unload", () => apiFetch(`/deployments/${encodeURIComponent(deployment.id)}`, { method: "DELETE" }));
}

// The one of `shared` that probably runs: of the active deployment, else of the observed alias, else the first.
function likelyProfile(shared) {
  const activeDeployment = state.deployments.find((deployment) =>
    !["stopped", "failed"].includes(deployment.state) && shared.some((profile) => profile.id === deployment.profileId));
  const activeAlias = state.nodes.find((node) => node.modelAlias)?.modelAlias;
  return shared.find((profile) => profile.id === activeDeployment?.profileId)
    || shared.find((profile) => profile.alias === activeAlias)
    || shared[0];
}

async function recoverBaseline() {
  const shared = state.profiles.filter((profile) => profile.mode === "shared-vllm");
  const likely = likelyProfile(shared);
  if (!likely) return toast("No reviewed recoverable cluster profile is registered.", "danger");
  const several = shared.length > 1;
  const options = shared.map((profile) => selectOption(profile.id, `${profile.id} · ${profile.name}`, profile === likely));
  const confirmed = await requestConfirmation({
    title: "Recover DGX Spark baseline?",
    message: `Stop only containers matching ${several ? "the chosen profile" : likely.name}, then verify processes, endpoints, aliases, memory, and swap are clear on every assigned node. Unknown processes will not be stopped.`,
    details: several ? labelledField("Profile to recover", `<select class="select-input">${options.join("")}</select>`) : "",
    confirmLabel: "Recover baseline",
  });
  if (!confirmed) return;
  const profileId = elements.confirmDetails.querySelector("select")?.value ?? likely.id;
  await runMutation("Baseline recovery", () => apiPost("/recover", { profile_id: profileId, confirmation: true }));
}

async function toggleWatchdog() {
  const paused = !state.watchdog.paused;
  if (!paused) {
    const confirmed = await requestConfirmation({
      title: "Resume automatic recovery?",
      message: "A deployment that crashed while the watchdog was paused, or whose recovery after degraded output came due, is recovered and loaded again if its profile enables automatic recovery.",
      confirmLabel: "Resume",
    });
    if (!confirmed) return;
  }
  try {
    state.watchdog = await apiPost("/watchdog", { paused });
    renderDiagnostics();
  } catch (error) {
    toast(errorText(error), "danger");
  }
}

async function cancelOperation(operation) {
  const confirmed = await requestConfirmation({
    title: "Cancel operation?",
    message: "Ask the controller to cancel this operation if the current phase is safe to stop?",
    confirmLabel: "Cancel operation",
  });
  if (!confirmed) return;
  await runMutation("Cancellation", () => apiPost(`/operations/${encodeURIComponent(operation.id)}/cancel`));
}

function requiredNodeCount(profileId) {
  return profileNodeCount(state.profiles.find((profile) => profile.id === profileId));
}

function defaultTargetIds(profileId, preferredNodeId = null) {
  const ids = compatibleTargetNodes(state, profileId).map((node) => node.id);
  const ordered = ids.includes(preferredNodeId) ? [preferredNodeId, ...ids.filter((id) => id !== preferredNodeId)] : ids;
  return ordered.slice(0, requiredNodeCount(profileId));
}

function openDeployModal(profileId = null, preferredNodeId = null) {
  deployContext.profileId = profileId || state.profiles[0]?.id || null;
  deployContext.targetNodeIds = defaultTargetIds(deployContext.profileId, preferredNodeId);
  deployContext.conflictConfirmed = false;
  renderDeployForm();
  showModal(elements.deployBackdrop, elements.deployModal);
}

function renderDeployForm() {
  const { profiles } = state;
  const { profileId } = deployContext;
  const profile = profiles.find((item) => item.id === profileId);
  const requiredCount = requiredNodeCount(profileId);
  const targets = compatibleTargetNodes(state, profileId);
  deployContext.targetNodeIds = deployContext.targetNodeIds.filter((id) => targets.some((node) => node.id === id));
  if (deployContext.targetNodeIds.length !== requiredCount && targets.length >= requiredCount) {
    deployContext.targetNodeIds = defaultTargetIds(profileId);
  }
  const conflicts = switchStopEntries(deployContext.targetNodeIds, state.nodes);
  elements.deployFormContent.innerHTML = deployFormMarkup({ ...deployContext, profiles, profile, requiredCount, targets, conflicts });
  elements.deploySubmit.disabled = !profile || deployContext.targetNodeIds.length !== requiredCount;
  elements.deploySubmit.textContent = conflicts.length ? "Confirm & load" : "Load profile";
  elements.deploySubmit.classList.toggle("button-danger", conflicts.length);
  elements.deploySubmit.classList.toggle("button-primary", !conflicts.length);
}

// Any change but the confirmation itself needs a new confirmation.
function onDeployFormChange({ target }) {
  if (target.id === "confirm-conflict") {
    deployContext.conflictConfirmed = target.checked;
    return;
  }
  deployContext.conflictConfirmed = false;
  if (target.id === "deploy-profile-select") {
    deployContext.profileId = target.value;
    deployContext.targetNodeIds = defaultTargetIds(target.value);
  } else {
    const checked = elements.deployFormContent.querySelectorAll("input[name=target-node]:checked");
    deployContext.targetNodeIds = [...checked].map((input) => input.value);
  }
  renderDeployForm();
}

async function submitDeployment(event) {
  event.preventDefault();
  const { profileId, targetNodeIds, conflictConfirmed } = deployContext;
  if (switchStopEntries(targetNodeIds, state.nodes).length && !conflictConfirmed) {
    setNotice("Review the active deployment warning and confirm the affected nodes before continuing.");
    elements.deployFormContent.querySelector("#confirm-conflict")?.focus();
    return;
  }
  hideModal(elements.deployBackdrop);
  await runMutation("Load", () => apiPost("/deployments", { profile_id: profileId, node_ids: targetNodeIds }));
}

async function openLogs(operation) {
  logOperationId = operation.id;
  elements.logMeta.textContent = `${operation.id} · loading redacted tail`;
  elements.logView.textContent = "Loading logs…";
  elements.logCopy.disabled = true;
  showModal(elements.logBackdrop, elements.logModal);
  let text = operationLogs(operation).join("\n");
  try {
    const { logs } = await apiFetch(`/operations/${encodeURIComponent(operation.id)}/logs`);
    if (logs.length) text = logs.map((line) => line.message).join("\n");
  } catch (error) {
    if (!text) text = `Unable to load the remote log tail. ${error.message}`;
  }
  if (logOperationId !== operation.id) return;
  text ||= "No redacted logs were recorded for this operation.";
  elements.logMeta.textContent = `${operation.id} · ${text.split("\n").filter(Boolean).length} lines`;
  elements.logView.textContent = text;
  elements.logCopy.disabled = false;
}

function bindEvents() {
  document.querySelectorAll("[data-page-link]").forEach((link) => link.addEventListener("click", (event) => {
    event.preventDefault();
    showPage(link.dataset.pageLink);
  }));
  bindClicks(document, "[data-model-filter]", (button) => {
    state.modelFilter = button.dataset.modelFilter;
    document.querySelectorAll("[data-model-filter]").forEach((item) => item.classList.toggle("is-selected", item === button));
    renderModelsPage();
  });
  elements.monitorToggle.addEventListener("click", () => {
    state.monitoringPaused = !state.monitoringPaused;
    updateTelemetry();
    refreshTelemetry();
  });
  document.addEventListener("visibilitychange", () => {
    updateTelemetry();
    refreshTelemetry();
  });
  elements.refreshButton.addEventListener("click", () => loadSnapshot());
  elements.reconcileButton.addEventListener("click", () => runMutation("Observation refresh", () => apiPost("/reconcile")));
  elements.recoverButton.addEventListener("click", recoverBaseline);
  elements.watchdogToggle.addEventListener("click", toggleWatchdog);
  elements.dashboardLoadButton.addEventListener("click", () => openDeployModal());
  elements.healthRefresh.addEventListener("click", runHealthCheck);
  elements.operationSearch.addEventListener("input", (event) => {
    state.operationQuery = event.target.value;
    renderOperationsPage();
  });
  elements.deployFormContent.addEventListener("change", onDeployFormChange);
  elements.deployForm.addEventListener("submit", submitDeployment);
  elements.confirmAccept.addEventListener("click", () => closeConfirmation(true));
  elements.logCopy.addEventListener("click", () => copyWithToast(elements.logView.textContent, "Logs copied."));
  elements.copySupport.addEventListener("click", () => copyWithToast(elements.supportPreview.textContent, "Redacted support context copied."));
  elements.openUIDocs.addEventListener("click", () => window.open("https://github.com/lucamotz/dgx-spark-controller/blob/main/docs/UI.md", "_blank", "noopener"));
  for (const { backdrop, closeButtons, close } of MODALS) {
    closeButtons.forEach((button) => button.addEventListener("click", close));
    backdrop.addEventListener("click", (event) => { if (event.target === backdrop) close(); });
  }
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") MODALS.find(({ backdrop }) => !backdrop.hidden)?.close();
    for (const { backdrop, dialog } of MODALS) if (!backdrop.hidden) trapModalFocus(dialog, event);
  });
}

function boot() {
  bindEvents();
  const services = {
    state,
    toast,
    requestConfirmation,
    copy: (text) => copyWithToast(text, "Copied."),
    refresh: () => loadSnapshot({ quiet: true }),
    showPage,
    selectOperation,
    runMutation,
    openDeployModal,
  };
  mountSetup(document.querySelector("#page-setup"), services);
  mountRecipes(document.querySelector("#page-recipes"), services);
  mountUpdates(document.querySelector("#page-updates"), services);
  const initialPage = window.location.hash.slice(1);
  showPage(PAGES.includes(initialPage) ? initialPage : "dashboard");
  loadSnapshot();
  startPoller(refreshTelemetry, 10000);
  window.setInterval(updateTelemetry, 5000);
  startPoller(async () => {
    if (!document.hidden) await loadSnapshot({ quiet: true });
  }, 15000);
}

boot();
