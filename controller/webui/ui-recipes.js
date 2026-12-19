// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

// Recipe builder: paste a Hugging Face link, pick a released vLLM version or an
// operator-pinned local image, tune a bounded set of serving settings, prepare
// (pull or build the image + download weights on every node), then load the
// generated profile through the normal lifecycle.
// Deleting a prepared recipe is a journaled operation that removes its
// generated profiles and node files, optionally with unshared weights/images.

import {
  busyRunner,
  countLabel,
  emptyState,
  errorText,
  escapeHTML,
  factPairs,
  formatBytes,
  formatRelativeTime,
  statusBadge,
  warningNotes,
} from "./ui-core.js";

const SETTING_FIELDS = [
  ["max_model_len", "Context length", "number", "Tokens per request; capped by the model."],
  ["max_num_seqs", "Concurrent sequences", "number", "Upper bound on simultaneously served requests."],
  ["max_num_batched_tokens", "Batched tokens", "number", "Prefill chunk budget per step."],
  ["gpu_memory_utilization", "Memory fraction", "number", "Share of unified memory vLLM may reserve (0.30–0.95)."],
  ["port", "Endpoint port", "number", "Must be inside every node's configured port range."],
];
const SETTING_TOGGLES = [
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
const KV_DTYPES = ["auto", "fp8", "fp8_e4m3", "fp8_e5m2"];
const PARALLELISM_MODES = ["tensor", "expert"];
const CUDA_VARIANTS = ["default", "cu129"];

const builder = {
  link: "",
  inspection: null,
  releases: [],
  releasesError: "",
  localImages: [],
  form: null,
  recipes: [],
  busy: new Set(),
  purge: new Set(),
};
const BUSY_STATUSES = new Set(["preparing", "deleting"]);

let ctx = null;
let root = null;
let pollTimer = null;

const withBusy = busyRunner(builder.busy, render, (error) => ctx.toast(errorText(error), "danger"));

export function mountRecipes(element, context) {
  root = element;
  ctx = context;
  root.addEventListener("click", onClick);
  root.addEventListener("change", onChange);
  root.addEventListener("input", onInput);
}

export async function refreshRecipes() {
  if (!root) return;
  try {
    const payload = await ctx.apiFetch("/recipes");
    builder.recipes = payload.items || [];
  } catch (error) {
    if (error.code !== "setup_required") ctx.toast(error.message, "danger");
  }
  if (!builder.releases.length && !builder.releasesError) loadReleases();
  render();
  schedulePoll();
}

async function loadReleases() {
  try {
    const payload = await ctx.apiFetch("/catalog/vllm-releases");
    builder.releases = payload.items || [];
    builder.releasesError = "";
  } catch (error) {
    builder.releasesError = error.message;
  }
  try {
    builder.localImages = (await ctx.apiFetch("/catalog/local-images")).items || [];
  } catch (error) {
    builder.localImages = [];
    ctx.toast(error.message, "danger");
  }
  render();
}

// The runtime part of a draft body: a release tag or a local image id, never both.
export function runtimeBody(form) {
  return form.local_image
    ? { local_image: form.local_image }
    : { release_tag: form.release_tag, cuda_variant: form.cuda_variant };
}

function runtimeLabel(runtime) {
  return runtime.local_image ? `${runtime.local_image} (vLLM ${runtime.release_tag})` : runtime.release_tag;
}

function schedulePoll() {
  window.clearTimeout(pollTimer);
  if (!builder.recipes.some((recipe) => BUSY_STATUSES.has(recipe.status))) return;
  pollTimer = window.setTimeout(async () => {
    const wasBusy = new Set(builder.recipes.filter((r) => BUSY_STATUSES.has(r.status)).map((r) => r.draft_id));
    await refreshRecipes();
    const settled = [...wasBusy].some((id) => !builder.recipes.some((recipe) => recipe.draft_id === id && BUSY_STATUSES.has(recipe.status)));
    if (settled) await ctx.refresh();
  }, 4000);
}

function defaultForm({ suggested }) {
  const nodes = ctx.state().nodes;
  return {
    release_tag: builder.releases[0]?.tag || "",
    cuda_variant: "default",
    local_image: "",
    node_ids: nodes.slice(0, 1).map((node) => node.id),
    head_node_id: nodes[0]?.id || "",
    served_alias: suggested.served_alias,
    display_name: suggested.display_name,
    settings: { ...suggested.settings },
  };
}

async function inspect() {
  const link = root.querySelector("#recipe-link")?.value.trim() || "";
  builder.link = link;
  if (!link) return;
  await withBusy("inspect", async () => {
    builder.inspection = await ctx.apiFetch("/catalog/models/inspect", { method: "POST", body: { link } });
    builder.form = defaultForm(builder.inspection);
  });
}

async function saveRecipe() {
  const form = builder.form;
  if (!form) return;
  await withBusy("save", async () => {
    await ctx.apiFetch("/recipes", {
      method: "POST",
      body: {
        model_link: builder.link,
        ...runtimeBody(form),
        node_ids: form.node_ids,
        head_node_id: form.head_node_id,
        served_alias: form.served_alias,
        display_name: form.display_name,
        settings: form.settings,
      },
    });
    ctx.toast("Recipe saved. Prepare it to download the runtime and weights.", "success");
    builder.inspection = null;
    builder.form = null;
    await refreshRecipes();
  });
}

async function prepare(recipe) {
  const gib = (recipe.model.weight_bytes / 1024 ** 3).toFixed(1);
  const confirmed = await ctx.requestConfirmation({
    title: `Prepare ${recipe.display_name}?`,
    message: recipe.runtime.local_image
      ? `The head node builds local image ${recipe.runtime.local_image} and copies it to the other nodes; each of ${recipe.placement.node_ids.length} node(s) downloads ${gib} GiB of weights into its model root. The running model is not touched.`
      : `Each of ${recipe.placement.node_ids.length} node(s) pulls vLLM ${recipe.runtime.release_tag} and downloads ${gib} GiB of weights into its model root. The running model is not touched.`,
    confirmLabel: "Start preparation",
  });
  if (!confirmed) return;
  await withBusy(`prepare:${recipe.draft_id}`, async () => {
    await ctx.apiFetch(`/recipes/${encodeURIComponent(recipe.draft_id)}/prepare`, { method: "POST", body: {} });
    ctx.toast("Preparation started. Progress appears in Operations.", "success");
    await refreshRecipes();
    await ctx.refresh();
  });
}

export function hasNodeFiles(recipe) {
  return (recipe.generated_profile_ids || []).length > 0 || recipe.node_files_left === true;
}

export function deleteConfirmation(recipe, removeArtifacts) {
  const profiles = (recipe.generated_profile_ids || []).length;
  const nodes = recipe.placement?.node_ids?.length || recipe.node_count || 0;
  const leftover = recipe.node_files_left === true;
  if (!profiles && !leftover && !removeArtifacts) {
    return "This deletes the local draft only. Nothing on the nodes changes.";
  }
  const parts = [];
  if (leftover) parts.push("Removes the recipe directory an earlier prepare left on the nodes.");
  if (profiles) parts.push(`Removes ${profiles} generated profile${profiles === 1 ? " and its" : "s and their"} recipe directories on the nodes. A loaded profile must be unloaded first.`);
  parts.push(removeArtifacts
    ? `Also removes the downloaded weights and the vLLM image on ${nodes} node${nodes === 1 ? "" : "s"} where no other recipe or profile uses them, and the shared cache volume once a node has no generated profile left.`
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
    const path = `/recipes/${encodeURIComponent(recipe.draft_id)}`;
    if (remote) {
      await ctx.apiFetch(`${path}/delete`, { method: "POST", body: { remove_artifacts: removeArtifacts } });
      ctx.toast("Deletion started. Progress appears in Operations.", "success");
    } else {
      await ctx.apiFetch(path, { method: "DELETE" });
    }
    builder.purge.delete(recipe.draft_id);
    await refreshRecipes();
    if (remote) await ctx.refresh();
  });
}

function editFrom(recipe) {
  builder.link = `${recipe.model.repo_id}@${recipe.model.revision}`;
  builder.inspection = { model: { repo_id: recipe.model.repo_id, revision: recipe.model.revision, weight_bytes: recipe.model.weight_bytes, max_position_embeddings: recipe.model.max_position_embeddings }, fit: [], suggested: {} };
  builder.form = {
    release_tag: recipe.runtime.release_tag,
    cuda_variant: recipe.runtime.cuda_variant,
    local_image: recipe.runtime.local_image || "",
    node_ids: [...recipe.placement.node_ids],
    head_node_id: recipe.placement.head_node_id,
    served_alias: recipe.served_alias,
    display_name: `${recipe.display_name} (copy)`,
    settings: { ...recipe.settings },
  };
  render();
  root.querySelector("#recipe-form")?.scrollIntoView({ behavior: "smooth" });
}

function onClick(event) {
  const button = event.target.closest("[data-recipe-action]");
  if (!button) return;
  const recipe = builder.recipes.find((item) => item.draft_id === button.dataset.recipe);
  const action = button.dataset.recipeAction;
  if (action === "inspect") inspect();
  else if (action === "save") saveRecipe();
  else if (action === "discard") { builder.inspection = null; builder.form = null; render(); }
  else if (action === "prepare" && recipe) prepare(recipe);
  else if (action === "delete" && recipe) removeRecipe(recipe);
  else if (action === "copy" && recipe) editFrom(recipe);
  else if (action === "load" && recipe?.profile_id) ctx.openDeployModal(recipe.profile_id);
  else if (action === "reload-releases") { builder.releasesError = ""; loadReleases(); }
}

function onChange(event) {
  const field = event.target;
  if (field.matches("[data-recipe-purge]")) {
    if (field.checked) builder.purge.add(field.dataset.recipePurge); else builder.purge.delete(field.dataset.recipePurge);
    return;
  }
  if (!builder.form) return;
  if (field.matches("[data-recipe-runtime]")) {
    const separator = field.value.indexOf(":");
    const value = field.value.slice(separator + 1);
    builder.form.local_image = field.value.startsWith("local:") ? value : "";
    if (field.value.startsWith("release:")) builder.form.release_tag = value;
    render();
    return;
  }
  if (field.matches("[data-recipe-node]")) {
    const ids = new Set(builder.form.node_ids);
    if (field.checked) ids.add(field.dataset.recipeNode); else ids.delete(field.dataset.recipeNode);
    builder.form.node_ids = ctx.state().nodes.map((node) => node.id).filter((id) => ids.has(id));
    if (!ids.has(builder.form.head_node_id)) builder.form.head_node_id = builder.form.node_ids[0] || "";
    render();
    return;
  }
  updateFormField(field);
  if (field.tagName === "SELECT" || field.type === "checkbox") render();
}

function onInput(event) {
  if (builder.form && event.target.matches("[data-recipe-field], [data-recipe-setting]")) updateFormField(event.target);
}

function updateFormField(field) {
  if (field.dataset.recipeField) builder.form[field.dataset.recipeField] = field.value;
  if (field.dataset.recipeSetting) {
    const key = field.dataset.recipeSetting;
    let value = field.type === "checkbox" ? field.checked : field.value;
    if (field.type === "number") value = key === "gpu_memory_utilization" ? Number(Number(value).toFixed(2)) : Number.parseInt(value, 10);
    builder.form.settings[key] = value;
  }
}

export function fitRows(fit) {
  if (!fit?.length) return "";
  const onDisk = fit.some((row) => row.engram_on_disk);
  return `<div class="recipe-fit">${fit.map((row) => {
    const known = row.weights_per_node_bytes != null;
    return `<div class="recipe-fit-row" data-fits="${known ? row.fits : "unknown"}">
      <strong>${escapeHTML(countLabel(row.node_count, "node"))}</strong>
      <span>${escapeHTML(row.placement)} parallelism${row.engram_on_disk ? ", Engram tables on disk" : ""}</span>
      ${known ? `<span>${formatBytes(row.weights_per_node_bytes)} weights per node</span>
      <span>${row.fits ? "fits" : "does not fit"}</span>` : "<span>cannot be estimated</span>"}
    </div>`;
  }).join("")}</div>${onDisk ? `<p class="field-help">Engram tables on disk need a local image with the engram-disk-offload feature.</p>` : ""}`;
}

function renderInspection() {
  const inspection = builder.inspection;
  if (!inspection) return "";
  const model = inspection.model || {};
  const facts = [
    ["Revision", (model.revision || "").slice(0, 12)],
    ["Weights", model.weight_bytes ? formatBytes(model.weight_bytes) : "unknown"],
    ["Format", model.weight_format || "safetensors"],
    ["Quantization", model.quantization || "none reported"],
    ["Parameters", model.parameter_count ? `${(model.parameter_count / 1e9).toFixed(1)} B` : "unknown"],
    ["Max context", model.max_position_embeddings || "unknown"],
    ["Attention heads", model.attention_heads ? `${model.attention_heads} (${model.kv_heads || model.attention_heads} KV)` : "unknown"],
    ["Routed experts", model.routed_experts || "none reported"],
    ["Engram layers", model.engram_layers || "none"],
    ["Architecture", (model.architectures || []).join(", ") || "unknown"],
    ["License", model.license || "not stated"],
  ];
  return `
    <div class="recipe-inspection">
      <h3>${escapeHTML(model.repo_id || "")}${model.gated ? ` ${statusBadge("gated", "working")}` : ""}</h3>
      <dl class="facts-list">${factPairs(facts)}</dl>
      ${warningNotes(model.warnings)}
      ${fitRows(inspection.fit)}
    </div>`;
}

// Options whose value is their own label.
function plainOptions(values, selected) {
  return values.map((value) => `<option ${value === selected ? "selected" : ""}>${escapeHTML(value)}</option>`).join("");
}

function renderForm() {
  const form = builder.form;
  if (!form) return "";
  const nodes = ctx.state().nodes;
  const releaseOptions = builder.releases.map((release) => `<option value="release:${escapeHTML(release.tag)}" ${!form.local_image && release.tag === form.release_tag ? "selected" : ""}>${escapeHTML(release.tag)} · ${escapeHTML((release.published_at || "").slice(0, 10))}</option>`).join("");
  const missingLocal = form.local_image && !builder.localImages.some((image) => image.id === form.local_image);
  const localOptions = builder.localImages.map((image) => `<option value="local:${escapeHTML(image.id)}" ${image.id === form.local_image ? "selected" : ""}>${escapeHTML(image.display_name)} · vLLM ${escapeHTML(image.release_tag)}</option>`).join("")
    + (missingLocal ? `<option value="local:${escapeHTML(form.local_image)}" selected>${escapeHTML(form.local_image)} (no longer configured)</option>` : "");
  const settings = form.settings;
  return `
    <div class="recipe-form" id="recipe-form">
      <div class="setup-grid">
        <label class="field-group"><span class="field-label">vLLM runtime</span>
          <select class="select-input" data-recipe-runtime>${releaseOptions || `<option value="">Releases unavailable</option>`}${localOptions ? `<optgroup label="Local images (operator-pinned)">${localOptions}</optgroup>` : ""}</select>
          ${builder.releasesError ? `<span class="field-help">${escapeHTML(builder.releasesError)} <button class="text-button" type="button" data-recipe-action="reload-releases">Retry</button></span>` : `<span class="field-help">${form.local_image ? "Built on the head node from its pinned files, then copied to every node." : "Official vllm/vllm-openai arm64 image, pinned by digest."}</span>`}</label>
        ${form.local_image ? "" : `<label class="field-group"><span class="field-label">CUDA build</span>
          <select class="select-input" data-recipe-field="cuda_variant">${plainOptions(CUDA_VARIANTS, form.cuda_variant)}</select></label>`}
        <label class="field-group"><span class="field-label">Served model name</span>
          <input class="select-input" data-recipe-field="served_alias" value="${escapeHTML(form.served_alias)}" /></label>
        <label class="field-group"><span class="field-label">Recipe name</span>
          <input class="select-input" data-recipe-field="display_name" value="${escapeHTML(form.display_name)}" /></label>
      </div>
      <div class="field-group"><span class="field-label">Nodes (one rank per selected Spark)</span>
        <div class="target-list">${nodes.map((node) => `
          <label class="target-option"><input type="checkbox" data-recipe-node="${escapeHTML(node.id)}" ${form.node_ids.includes(node.id) ? "checked" : ""} />
            <span class="target-copy"><span class="target-name">${escapeHTML(node.name)}</span><span class="target-detail">${escapeHTML(node.id)}</span></span></label>`).join("")}</div>
      </div>
      ${form.node_ids.length > 1 ? `<label class="field-group"><span class="field-label">Head node (serves the endpoint)</span>
        <select class="select-input" data-recipe-field="head_node_id">${plainOptions(form.node_ids, form.head_node_id)}</select></label>` : ""}
      <div class="setup-grid">
        ${SETTING_FIELDS.map(([key, label, type, help]) => `<label class="field-group"><span class="field-label">${escapeHTML(label)}</span>
          <input class="select-input" type="${type}" ${key === "gpu_memory_utilization" ? `step="0.01" min="0.30" max="0.95"` : ""} data-recipe-setting="${key}" value="${escapeHTML(settings[key])}" />
          <span class="field-help">${escapeHTML(help)}</span></label>`).join("")}
        <label class="field-group"><span class="field-label">KV cache dtype</span>
          <select class="select-input" data-recipe-setting="kv_cache_dtype">${plainOptions(KV_DTYPES, settings.kv_cache_dtype)}</select></label>
        <label class="field-group"><span class="field-label">Parallelism</span>
          <select class="select-input" data-recipe-setting="parallelism">${plainOptions(PARALLELISM_MODES, settings.parallelism)}</select>
          <span class="field-help">Expert: one data-parallel rank per node for mixture-of-experts models.</span></label>
        ${NAME_SETTINGS.map(([key, label, placeholder]) => `<label class="field-group"><span class="field-label">${escapeHTML(label)}</span>
          <input class="select-input" data-recipe-setting="${key}" value="${escapeHTML(settings[key] || "")}" placeholder="${escapeHTML(placeholder)}" /></label>`).join("")}
      </div>
      <div class="recipe-toggles">
        ${SETTING_TOGGLES.map(([key, label]) => `<label><input type="checkbox" data-recipe-setting="${key}" ${settings[key] ? "checked" : ""} /> ${escapeHTML(label)}</label>`).join("")}
      </div>
      <div class="intro-actions">
        <button class="button button-secondary" type="button" data-recipe-action="discard">Discard</button>
        <button class="button button-primary" type="button" data-recipe-action="save" ${builder.busy.has("save") || !(form.release_tag || form.local_image) || !form.node_ids.length ? "disabled" : ""}>Save recipe</button>
      </div>
    </div>`;
}

function recipeTone(status) {
  return { prepared: "success", preparing: "working", deleting: "working", failed: "danger" }[status] || "neutral";
}

// Per-node prepare progress from the bounded `progress_by_node` resource field.
// Uses <progress> elements because the CSP forbids inline styles.
export function nodeProgressMarkup(progressByNode) {
  const entries = Object.entries(progressByNode && typeof progressByNode === "object" ? progressByNode : {});
  if (!entries.length) return "";
  return `<div class="recipe-fit">${entries.map(([nodeId, item]) => {
    const total = Math.max(0, Number(item?.total_bytes) || 0);
    const downloaded = Math.max(0, Number(item?.downloaded_bytes) || 0);
    const succeeded = item?.state === "succeeded";
    const percent = succeeded ? 100 : total ? Math.min(100, Math.round((downloaded / total) * 100)) : 0;
    const step = String(item?.step || item?.state || "waiting");
    const size = succeeded && total ? formatBytes(total)
      : total ? `${formatBytes(Math.min(downloaded, total))} of ${formatBytes(total)}` : formatBytes(downloaded);
    return `<div class="field-group">
      <span class="field-help">${escapeHTML(nodeId)} · ${escapeHTML(step)} · ${escapeHTML(size)}</span>
      <progress class="setup-progress" max="100" value="${percent}" aria-label="${escapeHTML(`${nodeId} ${percent}%`)}">${percent}%</progress>
    </div>`;
  }).join("")}</div>`;
}

function renderRecipe(recipe) {
  const busy = builder.busy.has(`prepare:${recipe.draft_id}`) || builder.busy.has(`delete:${recipe.draft_id}`) || BUSY_STATUSES.has(recipe.status);
  const offerPurge = !BUSY_STATUSES.has(recipe.status) && (hasNodeFiles(recipe) || recipe.last_operation_id);
  return `
    <article class="model-card recipe-card">
      <div class="model-card-top">
        <div><p class="eyebrow">${escapeHTML(runtimeLabel(recipe.runtime))} · ${escapeHTML(countLabel(recipe.node_count, "node"))}</p><h2>${escapeHTML(recipe.display_name)}</h2></div>
        ${statusBadge(recipe.status, recipeTone(recipe.status))}
      </div>
      <p class="model-card-description">${escapeHTML(recipe.model.repo_id)}@${escapeHTML(recipe.model.revision.slice(0, 8))} · serves <code>${escapeHTML(recipe.served_alias)}</code> · ${formatBytes(recipe.model.weight_bytes)} · ctx ${escapeHTML(recipe.settings.max_model_len)}</p>
      ${recipe.message ? `<p class="field-help">${escapeHTML(recipe.message)}</p>` : ""}
      ${recipe.status === "preparing" ? nodeProgressMarkup(recipe.progress_by_node) : ""}
      ${recipe.status === "failed" ? `<p class="field-help">Downloaded weights and the vLLM image stay on the nodes so the next prepare resumes. To free the space, delete the recipe with “Also remove weights and image”.</p>` : ""}
      <p class="field-help">Updated ${escapeHTML(formatRelativeTime(recipe.updated_at))}. Generated recipes stay unqualified until a live load passes readiness.</p>
      ${offerPurge ? `<div class="recipe-toggles"><label><input type="checkbox" data-recipe-purge="${escapeHTML(recipe.draft_id)}" ${builder.purge.has(recipe.draft_id) ? "checked" : ""} /> Also remove weights and image when deleting (only where nothing else uses them)</label></div>` : ""}
      <div class="model-card-footer">
        <button class="text-button" type="button" data-recipe-action="copy" data-recipe="${escapeHTML(recipe.draft_id)}">Edit as new</button>
        <button class="text-button" type="button" data-recipe-action="delete" data-recipe="${escapeHTML(recipe.draft_id)}" ${busy ? "disabled" : ""}>Delete</button>
        ${recipe.status === "prepared" && recipe.profile_id
          ? `<button class="button button-primary" type="button" data-recipe-action="load" data-recipe="${escapeHTML(recipe.draft_id)}">Load…</button>`
          : `<button class="button button-secondary" type="button" data-recipe-action="prepare" data-recipe="${escapeHTML(recipe.draft_id)}" ${busy ? "disabled" : ""}>${recipe.status === "preparing" ? "Preparing…" : "Prepare"}</button>`}
      </div>
    </article>`;
}

function render() {
  if (!root) return;
  const configured = ctx.state().nodes.length > 0;
  root.innerHTML = `
    <div class="page-intro">
      <p class="eyebrow">Recipe builder</p>
      <h1>Change models and runtimes</h1>
      <p class="lede">Paste a Hugging Face link, choose a released vLLM version or an operator-pinned local image, and tune a bounded set of serving settings. Preparing downloads everything first; switching happens only when you load the prepared profile.</p>
    </div>
    ${configured ? "" : emptyState("No nodes yet", "Finish Setup before building a recipe.")}
    <section class="diagnostics-card setup-section">
      <div class="card-heading-row"><div><p class="eyebrow">New recipe</p><h2>Weights from Hugging Face</h2></div></div>
      <div class="setup-grid setup-grid-wide">
        <label class="field-group"><span class="field-label">Model link</span>
          <input class="select-input" id="recipe-link" value="${escapeHTML(builder.link)}" placeholder="https://huggingface.co/org/model" autocomplete="off" /></label>
        <div class="field-group setup-actions"><button class="button button-primary" type="button" data-recipe-action="inspect" ${builder.busy.has("inspect") ? "disabled" : ""}>${builder.busy.has("inspect") ? "Inspecting…" : "Inspect"}</button></div>
      </div>
      ${renderInspection()}
      ${renderForm()}
    </section>
    <section class="content-section">
      <div class="section-heading"><div><h2>Recipes</h2></div><span class="section-meta">${builder.recipes.length}</span></div>
      <div class="model-grid">${builder.recipes.length ? builder.recipes.map(renderRecipe).join("") : emptyState("No recipes yet", "Inspect a model link to create the first one.")}</div>
    </section>`;
}
