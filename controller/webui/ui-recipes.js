// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

// Recipe builder: inspect a Hugging Face link, choose a runtime and a bounded
// set of serving settings, prepare the image and weights on every node, then
// load the generated profile through the normal lifecycle.

import {
  apiFetch,
  apiPost,
  busyRunner,
  cardHeading,
  countLabel,
  emptyState,
  errorText,
  escapeHTML,
  factPairs,
  formatBytes,
  formatRelativeTime,
  labelledField,
  redraw,
  selectOption,
  statusBadge,
  targetOption,
  warningNotes,
} from "./ui-core.js";

const NUMBER_SETTINGS = [
  ["max_model_len", "Context length", "Tokens per request; capped by the model."],
  ["max_num_seqs", "Concurrent sequences", "Upper bound on simultaneously served requests."],
  ["max_num_batched_tokens", "Batched tokens", "Prefill chunk budget per step."],
  ["gpu_memory_utilization", "Memory fraction", "Share of unified memory vLLM may reserve (0.30–0.95)."],
  ["port", "Endpoint port", "Must be inside every node's configured port range."],
];
const TOGGLE_SETTINGS = [
  ["enable_prefix_caching", "Prefix caching"],
  ["enforce_eager", "Eager mode (no CUDA graphs)"],
  ["trust_remote_code", "Trust remote code (review the repository first)"],
  ["engram_disk_offload", "Engram tables from local NVMe (needs a local image that supports it)"],
];
const NAME_SETTINGS = [
  ["tool_call_parser", "Tool-call parser", "optional, e.g. hermes"],
  ["reasoning_parser", "Reasoning parser", "optional, e.g. qwen3"],
  ["tokenizer_mode", "Tokenizer mode", "optional, e.g. deepseek_v41"],
  ["moe_backend", "MoE backend", "optional, e.g. marlin"],
];
const SETTING_LABELS = new Map([...NUMBER_SETTINGS, ...NAME_SETTINGS]);
const KV_DTYPES = ["auto", "fp8", "fp8_e4m3", "fp8_e5m2"];
const PARALLELISM_MODES = ["tensor", "expert"];
const CUDA_VARIANTS = ["default", "cu129", "cu130"];

const STATUS_TONES = { prepared: "success", preparing: "working", deleting: "working", failed: "danger" };

// `link` is the text of the link field; the form keeps the link it was made for.
// `inspection` and `form` are set and cleared together; `purge` holds the drafts
// whose delete also removes weights and image.
const builder = {
  link: "",
  inspection: null,
  form: null,
  releases: [],
  releasesError: "",
  localImages: [],
  recipes: [],
  recipesError: "",
  busy: new Set(),
  purge: new Set(),
};

let ctx = null;
let root = null;
let pollTimer = null;

const withBusy = busyRunner(builder.busy, render, (error) => ctx.toast(refusalText(error), "danger"));

// The controller's message starts with the key of a refused setting; the form shows its label.
function refusalText(error) {
  return errorText(error).replace(/^\w+/, (word) => SETTING_LABELS.get(word) ?? word);
}

export function mountRecipes(element, context) {
  root = element;
  ctx = context;
  root.addEventListener("click", onClick);
  root.addEventListener("change", onChange);
  root.addEventListener("input", (event) => updateField(event.target));
}

export async function refreshRecipes() {
  try {
    builder.recipes = (await apiFetch("/recipes")).items;
    builder.recipesError = "";
  } catch (error) {
    builder.recipesError = errorText(error);
    ctx.toast(error.message, "danger");
  }
  if (!builder.releases.length && !builder.releasesError) loadReleases();
  render();
  schedulePoll();
}

async function loadReleases() {
  try {
    builder.releases = (await apiFetch("/catalog/vllm-releases")).items;
    builder.releasesError = "";
    if (builder.form) builder.form.release_tag ||= newestRelease();
  } catch (error) {
    builder.releasesError = error.message;
  }
  try {
    builder.localImages = (await apiFetch("/catalog/local-images")).items;
  } catch (error) {
    builder.localImages = [];
    ctx.toast(error.message, "danger");
  }
  render();
}

function newestRelease() {
  return builder.releases[0]?.tag || "";
}

// The runtime part of a draft body: a release tag or a local image id, never both.
export function runtimeBody(form) {
  return form.local_image
    ? { local_image: form.local_image }
    : { release_tag: form.release_tag, cuda_variant: form.cuda_variant };
}

function recipePath(recipe) {
  return `/recipes/${encodeURIComponent(recipe.draft_id)}`;
}

function isRunning(recipe) {
  return ["preparing", "deleting"].includes(recipe.status);
}

function runningIds() {
  return builder.recipes.filter(isRunning).map((recipe) => recipe.draft_id);
}

function schedulePoll() {
  window.clearTimeout(pollTimer);
  const before = runningIds();
  if (!before.length) return;
  pollTimer = window.setTimeout(async () => {
    await refreshRecipes();
    const after = runningIds();
    if (before.some((id) => !after.includes(id))) await ctx.refresh();
  }, 4000);
}

function defaultForm(link, { suggested }) {
  const { nodes } = ctx.state;
  return {
    model_link: link,
    release_tag: newestRelease(),
    cuda_variant: "default",
    local_image: "",
    node_ids: nodes.slice(0, 1).map((node) => node.id),
    head_node_id: nodes[0]?.id || "",
    served_alias: suggested.served_alias,
    display_name: suggested.display_name,
    settings: { ...suggested.settings },
  };
}

function closeForm() {
  builder.inspection = null;
  builder.form = null;
}

async function inspect() {
  const link = builder.link.trim();
  if (!link) return;
  await withBusy("inspect", async () => {
    builder.inspection = await apiPost("/catalog/models/inspect", { link });
    builder.form = defaultForm(link, builder.inspection);
  });
}

async function saveRecipe() {
  await withBusy("save", async () => {
    const { model_link, node_ids, head_node_id, served_alias, display_name, settings } = builder.form;
    await apiPost("/recipes", {
      model_link,
      ...runtimeBody(builder.form),
      node_ids,
      head_node_id,
      served_alias,
      display_name,
      settings,
    });
    ctx.toast("Recipe saved. Prepare it to download the runtime and weights.", "success");
    closeForm();
    await refreshRecipes();
  });
}

async function prepare(recipe) {
  const { local_image: localImage, release_tag: releaseTag } = recipe.runtime;
  const gib = (recipe.model.weight_bytes / 1024 ** 3).toFixed(1);
  const confirmed = await ctx.requestConfirmation({
    title: `Prepare ${recipe.display_name}?`,
    message: localImage
      ? `The head node builds local image ${localImage} and copies it to the other nodes; each of ${recipe.node_count} node(s) downloads ${gib} GiB of weights into its model root. The running model is not touched.`
      : `Each of ${recipe.node_count} node(s) pulls vLLM ${releaseTag} and downloads ${gib} GiB of weights into its model root. The running model is not touched.`,
    confirmLabel: "Start preparation",
  });
  if (!confirmed) return;
  await withBusy(`prepare:${recipe.draft_id}`, async () => {
    await apiPost(`${recipePath(recipe)}/prepare`);
    ctx.toast("Preparation started. Progress appears in Operations.", "success");
    await refreshRecipes();
    await ctx.refresh();
  });
}

export function hasNodeFiles(recipe) {
  return recipe.generated_profile_ids.length > 0 || recipe.node_files_left === true;
}

export function deleteConfirmation(recipe, removeArtifacts) {
  if (!hasNodeFiles(recipe) && !removeArtifacts) {
    return "This deletes the local draft only. Nothing on the nodes changes.";
  }
  const profiles = recipe.generated_profile_ids.length;
  const nodes = countLabel(recipe.placement.node_ids.length, "node");
  const parts = [];
  if (recipe.node_files_left) parts.push("Removes the recipe directory an earlier prepare left on the nodes.");
  if (profiles) parts.push(`Removes ${countLabel(profiles, "generated profile")} and ${profiles === 1 ? "its" : "their"} recipe directories on the nodes. A loaded profile must be unloaded first.`);
  parts.push(removeArtifacts
    ? `Also removes the downloaded weights and the vLLM image on ${nodes} where no other recipe or profile uses them, and the shared cache volume once a node has no generated profile left.`
    : "Downloaded weights and the vLLM image stay on the nodes for other recipes and later prepares.");
  return parts.join(" ");
}

async function removeRecipe(recipe) {
  const removeArtifacts = builder.purge.has(recipe.draft_id);
  const remote = hasNodeFiles(recipe) || removeArtifacts;
  const confirmed = await ctx.requestConfirmation({
    title: `Delete recipe ${recipe.display_name}?`,
    message: deleteConfirmation(recipe, removeArtifacts),
    confirmLabel: removeArtifacts ? "Delete recipe and files" : "Delete recipe",
  });
  if (!confirmed) return;
  await withBusy(`delete:${recipe.draft_id}`, async () => {
    if (remote) {
      await apiPost(`${recipePath(recipe)}/delete`, { remove_artifacts: removeArtifacts });
      ctx.toast("Deletion started. Progress appears in Operations.", "success");
    } else {
      await apiFetch(recipePath(recipe), { method: "DELETE" });
    }
    builder.purge.delete(recipe.draft_id);
    await refreshRecipes();
    if (remote) await ctx.refresh();
  });
}

function editAsNew(recipe) {
  const { repo_id, revision, weight_bytes, max_position_embeddings } = recipe.model;
  builder.link = `${repo_id}@${revision}`;
  builder.inspection = { model: { repo_id, revision, weight_bytes, max_position_embeddings, warnings: [] }, fit: [] };
  builder.form = {
    model_link: builder.link,
    release_tag: recipe.runtime.release_tag,
    cuda_variant: recipe.runtime.cuda_variant,
    local_image: recipe.runtime.local_image || "",
    head_node_id: recipe.placement.head_node_id,
    served_alias: recipe.served_alias,
    display_name: `${recipe.display_name} (copy)`,
    settings: { ...recipe.settings },
  };
  placeOn(recipe.placement.node_ids);
  render();
  root.querySelector("#recipe-form").scrollIntoView({ behavior: "smooth" });
}

function onClick(event) {
  const button = event.target.closest("[data-recipe-action]");
  if (!button) return;
  const recipe = builder.recipes.find((item) => item.draft_id === button.dataset.recipe);
  const action = button.dataset.recipeAction;
  if (action === "inspect") inspect();
  else if (action === "save") saveRecipe();
  else if (action === "discard") { closeForm(); render(); }
  else if (action === "prepare") prepare(recipe);
  else if (action === "delete") removeRecipe(recipe);
  else if (action === "copy") editAsNew(recipe);
  else if (action === "load") ctx.openDeployModal(recipe.profile_id);
  else if (action === "reload-releases") { builder.releasesError = ""; loadReleases(); }
}

function onChange(event) {
  const field = event.target;
  if (field.matches("[data-recipe-purge]")) {
    if (field.checked) builder.purge.add(field.dataset.recipePurge);
    else builder.purge.delete(field.dataset.recipePurge);
    return;
  }
  if (field.matches("[data-recipe-runtime]")) selectRuntime(field.value);
  else if (field.matches("[data-recipe-node]")) toggleNode(field.dataset.recipeNode, field.checked);
  if (field.tagName === "SELECT" || field.type === "checkbox") render();
}

// `option` is "release:<tag>", "local:<image id>" or empty.
function selectRuntime(option) {
  const name = option.slice(option.indexOf(":") + 1);
  builder.form.local_image = option.startsWith("local:") ? name : "";
  if (option.startsWith("release:")) builder.form.release_tag = name;
}

// Places the form on those of `nodeIds` that are configured, with one of them as head.
function placeOn(nodeIds) {
  const { form } = builder;
  form.node_ids = ctx.state.nodes.map((node) => node.id).filter((id) => nodeIds.includes(id));
  if (!form.node_ids.includes(form.head_node_id)) form.head_node_id = form.node_ids[0] || "";
}

function toggleNode(nodeId, checked) {
  const others = builder.form.node_ids.filter((id) => id !== nodeId);
  placeOn(checked ? [...others, nodeId] : others);
}

function updateField({ id, dataset, type, value, checked }) {
  if (id === "recipe-link") builder.link = value;
  if (dataset.recipeField) builder.form[dataset.recipeField] = value;
  const setting = dataset.recipeSetting;
  if (!setting) return;
  const { settings } = builder.form;
  if (type === "checkbox") settings[setting] = checked;
  else settings[setting] = type === "number" ? Number.parseFloat(value) : value;
}

function fitRow(row) {
  const known = row.weights_per_node_bytes !== null;
  return `<div class="recipe-fit-row" data-fits="${known ? row.fits : "unknown"}">
    <strong>${escapeHTML(countLabel(row.node_count, "node"))}</strong>
    <span>${escapeHTML(row.placement)} parallelism${row.engram_on_disk ? ", Engram tables on disk" : ""}</span>
    ${known ? `<span>${formatBytes(row.weights_per_node_bytes)} weights per node</span>
    <span>${row.fits ? "fits" : "does not fit"}</span>` : "<span>cannot be estimated</span>"}
  </div>`;
}

export function fitRows(fit) {
  if (!fit.length) return "";
  const onDisk = fit.some((row) => row.engram_on_disk);
  return `<div class="recipe-fit">${fit.map(fitRow).join("")}</div>
    ${onDisk ? `<p class="field-help">Engram tables on disk need a local image with the engram-disk-offload feature.</p>` : ""}`;
}

// An edited recipe carries only part of the model facts; the rest read "unknown".
function renderInspection({ model, fit }) {
  const facts = [
    ["Revision", model.revision.slice(0, 12)],
    ["Weights", model.weight_bytes ? formatBytes(model.weight_bytes) : "unknown"],
    ["Format", model.weight_format || "safetensors"],
    ["Quantization", model.quantization || "none reported"],
    ["Parameters", model.parameter_count ? `${(model.parameter_count / 1e9).toFixed(1)} B` : "unknown"],
    ["Max context", model.max_position_embeddings || "unknown"],
    ["Attention heads", model.attention_heads ? `${model.attention_heads} (${model.kv_heads || model.attention_heads} KV)` : "unknown"],
    ["Routed experts", model.routed_experts || "none reported"],
    ["Engram layers", model.engram_layers || "none"],
    ["Architecture", model.architectures?.join(", ") || "unknown"],
    ["License", model.license || "not stated"],
  ];
  return `
    <div class="recipe-inspection">
      <h3>${escapeHTML(model.repo_id)}${model.gated ? ` ${statusBadge("gated", "working")}` : ""}</h3>
      <dl class="facts-list">${factPairs(facts)}</dl>
      ${warningNotes(model.warnings)}
      ${fitRows(fit)}
    </div>`;
}

// Every choice the form holds has an option, so the select never shows another one.
function runtimeOptions(form) {
  const releases = builder.releases.map(({ tag, published_at }) =>
    selectOption(`release:${tag}`, `${tag} · ${published_at.slice(0, 10)}`, !form.local_image && tag === form.release_tag));
  if (!form.local_image && form.release_tag && !builder.releases.some(({ tag }) => tag === form.release_tag)) {
    releases.push(selectOption(`release:${form.release_tag}`, `${form.release_tag} (not in the release list)`, true));
  }
  const images = builder.localImages.map((image) =>
    selectOption(`local:${image.id}`, `${image.display_name} · vLLM ${image.release_tag}`, image.id === form.local_image));
  if (form.local_image && !builder.localImages.some((image) => image.id === form.local_image)) {
    images.push(selectOption(`local:${form.local_image}`, `${form.local_image} (no longer configured)`, true));
  }
  return (releases.join("") || `<option value="">Releases unavailable</option>`)
    + (images.length ? `<optgroup label="Local images (operator-pinned)">${images.join("")}</optgroup>` : "");
}

function runtimeHelp(form) {
  if (builder.releasesError) {
    return `<span class="field-help">${escapeHTML(builder.releasesError)} <button class="text-button" type="button" data-recipe-action="reload-releases">Retry</button></span>`;
  }
  return `<span class="field-help">${form.local_image
    ? "Built on the head node from its pinned files, then copied to every node."
    : "Official vllm/vllm-openai arm64 image, pinned by digest."}</span>`;
}

// `binding` is the data attribute that names the form field or setting.
function formSelect(binding, values, selected) {
  return `<select class="select-input" ${binding}>${values.map((value) => selectOption(value, value, value === selected)).join("")}</select>`;
}

// `attributes` is fixed markup.
function formInput(binding, value, attributes = "") {
  return `<input class="select-input" ${binding} value="${escapeHTML(value)}" ${attributes} />`;
}

function renderSettings(settings) {
  const numbers = NUMBER_SETTINGS.map(([key, label, help]) => {
    const bounds = key === "gpu_memory_utilization" ? ` step="0.01" min="0.30" max="0.95"` : "";
    return labelledField(label, formInput(`data-recipe-setting="${key}"`, settings[key], `type="number"${bounds}`), help);
  });
  const names = NAME_SETTINGS.map(([key, label, placeholder]) =>
    labelledField(label, formInput(`data-recipe-setting="${key}"`, settings[key], `placeholder="${escapeHTML(placeholder)}"`)));
  const toggles = TOGGLE_SETTINGS.map(([key, label]) =>
    `<label><input type="checkbox" data-recipe-setting="${key}" ${settings[key] ? "checked" : ""} /> ${escapeHTML(label)}</label>`);
  return `
    <div class="setup-grid">
      ${numbers.join("")}
      ${labelledField("KV cache dtype", formSelect(`data-recipe-setting="kv_cache_dtype"`, KV_DTYPES, settings.kv_cache_dtype))}
      ${labelledField(
        "Parallelism",
        formSelect(`data-recipe-setting="parallelism"`, PARALLELISM_MODES, settings.parallelism),
        "Expert: one data-parallel rank per node for mixture-of-experts models.",
      )}
      ${names.join("")}
    </div>
    <div class="recipe-toggles">${toggles.join("")}</div>`;
}

function renderForm(form) {
  const nodes = ctx.state.nodes.map((node) => targetOption(
    `<input type="checkbox" data-recipe-node="${escapeHTML(node.id)}" ${form.node_ids.includes(node.id) ? "checked" : ""} />`,
    node.name,
    node.id,
  ));
  const incomplete = !(form.release_tag || form.local_image) || !form.node_ids.length;
  return `
    <div class="recipe-form" id="recipe-form">
      <div class="setup-grid">
        <label class="field-group"><span class="field-label">vLLM runtime</span>
          <select class="select-input" data-recipe-runtime>${runtimeOptions(form)}</select>${runtimeHelp(form)}</label>
        ${form.local_image ? "" : labelledField("CUDA build", formSelect(`data-recipe-field="cuda_variant"`, CUDA_VARIANTS, form.cuda_variant))}
        ${labelledField("Served model name", formInput(`data-recipe-field="served_alias"`, form.served_alias))}
        ${labelledField("Recipe name", formInput(`data-recipe-field="display_name"`, form.display_name))}
      </div>
      <div class="field-group"><span class="field-label">Nodes (one rank per selected Spark)</span>
        <div class="target-list">${nodes.join("")}</div>
      </div>
      ${form.node_ids.length > 1 ? labelledField("Head node (serves the endpoint)", formSelect(`data-recipe-field="head_node_id"`, form.node_ids, form.head_node_id)) : ""}
      ${renderSettings(form.settings)}
      <div class="intro-actions">
        <button class="button button-secondary" type="button" data-recipe-action="discard">Discard</button>
        <button class="button button-primary" type="button" data-recipe-action="save" ${builder.busy.has("save") || incomplete ? "disabled" : ""}>Save recipe</button>
      </div>
    </div>`;
}

function nodeProgress([nodeId, { state, step, downloaded_bytes: downloaded, total_bytes: total }]) {
  const done = state === "succeeded";
  const percent = done ? 100 : Math.round(total ? Math.min(100, (downloaded / total) * 100) : 0);
  const size = done || !total
    ? formatBytes(total || downloaded || 0)
    : `${formatBytes(Math.min(downloaded, total))} of ${formatBytes(total)}`;
  return `<div class="field-group">
    <span class="field-help">${escapeHTML(nodeId)} · ${escapeHTML(step)} · ${size}</span>
    <progress class="setup-progress" max="100" value="${percent}" aria-label="${escapeHTML(nodeId)} ${percent}%">${percent}%</progress>
  </div>`;
}

// Uses <progress> elements because the CSP forbids inline styles.
export function nodeProgressMarkup(progressByNode) {
  const entries = Object.entries(progressByNode || {});
  return entries.length ? `<div class="recipe-fit">${entries.map(nodeProgress).join("")}</div>` : "";
}

function renderRecipe(recipe) {
  const { model, runtime, status } = recipe;
  const id = escapeHTML(recipe.draft_id);
  const busy = isRunning(recipe) || builder.busy.has(`prepare:${recipe.draft_id}`) || builder.busy.has(`delete:${recipe.draft_id}`);
  const runtimeLabel = runtime.local_image ? `${runtime.local_image} (vLLM ${runtime.release_tag})` : runtime.release_tag;
  const offerPurge = !isRunning(recipe) && (hasNodeFiles(recipe) || recipe.last_operation_id);
  return `
    <article class="model-card recipe-card">
      <div class="model-card-top">
        <div><p class="eyebrow">${escapeHTML(runtimeLabel)} · ${escapeHTML(countLabel(recipe.node_count, "node"))}</p><h2>${escapeHTML(recipe.display_name)}</h2></div>
        ${statusBadge(status, STATUS_TONES[status] || "neutral")}
      </div>
      <p class="model-card-description">${escapeHTML(model.repo_id)}@${escapeHTML(model.revision.slice(0, 8))} · serves <code>${escapeHTML(recipe.served_alias)}</code> · ${formatBytes(model.weight_bytes)} · ctx ${escapeHTML(recipe.settings.max_model_len)}</p>
      ${recipe.message ? `<p class="field-help">${escapeHTML(recipe.message)}</p>` : ""}
      ${status === "preparing" ? nodeProgressMarkup(recipe.progress_by_node) : ""}
      ${status === "failed" ? `<p class="field-help">Downloaded weights and the vLLM image stay on the nodes so the next prepare resumes. To free the space, delete the recipe with “Also remove weights and image”.</p>` : ""}
      <p class="field-help">Updated ${escapeHTML(formatRelativeTime(recipe.updated_at))}. Generated recipes stay unqualified until a live load passes readiness.</p>
      ${offerPurge ? `<div class="recipe-toggles"><label><input type="checkbox" data-recipe-purge="${id}" ${builder.purge.has(recipe.draft_id) ? "checked" : ""} /> Also remove weights and image when deleting (only where nothing else uses them)</label></div>` : ""}
      <div class="model-card-footer">
        <button class="text-button" type="button" data-recipe-action="copy" data-recipe="${id}">Edit as new</button>
        <button class="text-button" type="button" data-recipe-action="delete" data-recipe="${id}" ${busy ? "disabled" : ""}>Delete</button>
        ${status === "prepared" && recipe.profile_id
          ? `<button class="button button-primary" type="button" data-recipe-action="load" data-recipe="${id}" ${ctx.state.setup ? "" : "disabled"}>Load…</button>`
          : `<button class="button button-secondary" type="button" data-recipe-action="prepare" data-recipe="${id}" ${busy ? "disabled" : ""}>${status === "preparing" ? "Preparing…" : "Prepare"}</button>`}
      </div>
    </article>`;
}

function render() {
  const { recipes, inspection, form } = builder;
  const inspecting = builder.busy.has("inspect");
  redraw(root, `
    <div class="page-intro">
      <p class="eyebrow">Recipe builder</p>
      <h1>Change models and runtimes</h1>
      <p class="lede">Paste a Hugging Face link, choose a released vLLM version or an operator-pinned local image, and tune a bounded set of serving settings. Preparing downloads everything first; switching happens only when you load the prepared profile.</p>
    </div>
    ${ctx.state.nodes.length || !ctx.state.setup ? "" : emptyState("No nodes yet", "Finish Setup before building a recipe.")}
    <section class="diagnostics-card setup-section">
      ${cardHeading("New recipe", "Weights from Hugging Face")}
      <div class="setup-grid setup-grid-wide">
        ${labelledField("Model link", `<input class="select-input" id="recipe-link" value="${escapeHTML(builder.link)}" placeholder="https://huggingface.co/org/model" autocomplete="off" />`)}
        <div class="field-group setup-actions"><button class="button button-primary" type="button" data-recipe-action="inspect" ${inspecting ? "disabled" : ""}>${inspecting ? "Inspecting…" : "Inspect"}</button></div>
      </div>
      ${form ? renderInspection(inspection) + renderForm(form) : ""}
    </section>
    <section class="content-section">
      <div class="section-heading"><div><h2>Recipes</h2></div><span class="section-meta">${recipes.length}</span></div>
      <div class="model-grid">${recipes.map(renderRecipe).join("") || (builder.recipesError ? emptyState("", builder.recipesError) : emptyState("No recipes yet", "Inspect a model link to create the first one."))}</div>
    </section>`);
}
