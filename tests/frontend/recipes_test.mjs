import assert from "node:assert/strict";
import test from "node:test";
import { normalizeNode } from "../../controller/webui/ui-core.js";
import {
  deleteConfirmation,
  fitRows,
  hasNodeFiles,
  mountRecipes,
  nodeProgressMarkup,
  refreshRecipes,
  runtimeBody,
} from "../../controller/webui/ui-recipes.js";
import { answerWith, check, enter, openPage, settle } from "./dom.mjs";
import { GIB, countMatches, nodeResource } from "./helpers.mjs";

const settings = {
  max_model_len: 32768, max_num_seqs: 16, max_num_batched_tokens: 8192, gpu_memory_utilization: 0.85, port: 8000,
  enable_prefix_caching: true, enforce_eager: false, trust_remote_code: false, engram_disk_offload: false,
  tool_call_parser: "", reasoning_parser: "", tokenizer_mode: "", moe_backend: "", kv_cache_dtype: "auto", parallelism: "tensor",
};
const recipe = {
  draft_id: "r-1", display_name: "Qwen3 8B", served_alias: "qwen3-8b", status: "draft", message: "", profile_id: null,
  last_operation_id: null, updated_at: "2026-12-23T09:00:00Z", node_count: 1, generated_profile_ids: [], node_files_left: false,
  progress_by_node: {}, settings,
  model: { repo_id: "Qwen/Qwen3-8B", revision: "b968826d9c46dd6066d109eabc6255188de91218", weight_bytes: 16 * GIB, max_position_embeddings: 40960 },
  runtime: { release_tag: "v0.35.0", cuda_variant: "default", local_image: null },
  placement: { node_ids: ["spark-a"], head_node_id: "spark-a" },
};

async function openRecipes(routes) {
  const page = openPage(`<section id="page-recipes"></section>`);
  const root = page.querySelector("#page-recipes");
  const requests = answerWith({
    "GET /recipes": { items: [recipe] },
    "GET /catalog/vllm-releases": { items: [{ tag: "v0.35.0", published_at: "2026-12-01T00:00:00Z" }] },
    "GET /catalog/local-images": { items: [] },
    "POST /recipes": {},
    ...routes,
  });
  const state = { nodes: ["spark-a", "spark-b"].map((id) => normalizeNode(nodeResource(id))), setup: {} };
  const failures = [];
  mountRecipes(root, { state, toast: (message, tone) => { if (tone === "danger") failures.push(message); }, refresh() {} });
  await refreshRecipes();
  await settle();
  const act = (action) => root.querySelector(`[data-recipe-action="${action}"]`);
  const save = async () => { act("save").click(); await settle(); return requests.findLast(([route]) => route === "POST /recipes")[1]; };
  return { page, root, state, requests, failures, act, save };
}

// The releases are loaded once and then kept, so this test comes first.
test("a form that was opened without a release list gets the newest release on retry", async () => {
  const inspection = {
    model: { ...recipe.model, warnings: [] }, fit: [], suggested: { served_alias: "qwen3-8b", display_name: "Qwen3 8B", settings },
  };
  const releases = [new Error("Rate limited."), { items: [{ tag: "v0.35.0", published_at: "2026-12-01T00:00:00Z" }] }];
  const { root, act, save } = await openRecipes({ "GET /catalog/vllm-releases": () => releases.shift(), "POST /catalog/models/inspect": inspection });
  enter(root.querySelector("#recipe-link"), "Qwen/Qwen3-8B");
  act("inspect").click();
  await settle();
  assert.equal(act("save").disabled, true);
  act("reload-releases").click();
  await settle();
  assert.equal(root.querySelector("[data-recipe-runtime]").value, "release:v0.35.0");
  assert.equal(act("save").disabled, false);
  assert.equal((await save()).release_tag, "v0.35.0");
});

test("a copied recipe shows and keeps a release that is not in the list", async () => {
  const old = { ...recipe, runtime: { ...recipe.runtime, release_tag: "v0.31.0" } };
  const { root, act, save } = await openRecipes({ "GET /recipes": { items: [old] } });
  act("copy").click();
  const runtime = root.querySelector("[data-recipe-runtime]");
  assert.equal(runtime.value, "release:v0.31.0");
  assert.match(runtime.textContent, /v0\.31\.0 \(not in the release list\)/);
  assert.equal((await save()).release_tag, "v0.31.0");

  act("copy").click();
  enter(root.querySelector("[data-recipe-runtime]"), "release:v0.35.0");
  assert.doesNotMatch(root.querySelector("[data-recipe-runtime]").textContent, /not in the release list/);
  act("discard").click();
});

test("a copied recipe shows and keeps each CUDA build that the controller accepts", async () => {
  for (const cuda of ["default", "cu129", "cu130"]) {
    const old = { ...recipe, runtime: { ...recipe.runtime, cuda_variant: cuda } };
    const { root, act, save } = await openRecipes({ "GET /recipes": { items: [old] } });
    act("copy").click();
    assert.equal(root.querySelector(`[data-recipe-field="cuda_variant"]`).value, cuda);
    assert.equal((await save()).cuda_variant, cuda);
  }
});

test("a copied recipe uses only nodes that are still configured", async () => {
  const old = { ...recipe, node_count: 2, placement: { node_ids: ["spark-gone", "spark-b"], head_node_id: "spark-gone" } };
  const { root, act, save } = await openRecipes({ "GET /recipes": { items: [old] } });
  const box = (id) => root.querySelector(`[data-recipe-node="${id}"]`);
  act("copy").click();
  assert.ok(!root.querySelector(`[data-recipe-field="head_node_id"]`), "one node is left, so there is no head to choose");
  check(box("spark-a"), true);
  assert.equal(root.querySelector(`[data-recipe-field="head_node_id"]`).value, "spark-b");
  const { node_ids, head_node_id } = await save();
  assert.deepEqual({ node_ids, head_node_id }, { node_ids: ["spark-a", "spark-b"], head_node_id: "spark-b" });
});

test("a preparing recipe shows one progress bar per node", () => {
  const markup = nodeProgressMarkup({
    "spark-a": { state: "running", step: "downloading", downloaded_bytes: 4 * GIB, total_bytes: 16 * GIB },
    "spark-b": { state: "succeeded", step: "done", downloaded_bytes: null, total_bytes: 16 * GIB },
  });
  assert.equal(countMatches(markup, /<progress /g), 2);
  assert.match(markup, /value="25"/);
  assert.match(markup, /value="100"/);
  assert.match(markup, /spark-a · downloading · 4\.0 GB of 16 GB/);
  assert.doesNotMatch(markup, /style=/, "CSP forbids inline styles");
  assert.equal(nodeProgressMarkup(null), "");
  assert.equal(nodeProgressMarkup({}), "");
});

test("progress markup is escaped and clamped to the total", () => {
  const hostile = nodeProgressMarkup({ "<img src=x>": { state: "running", step: "<b>", downloaded_bytes: 2 * GIB, total_bytes: GIB } });
  assert.doesNotMatch(hostile, /<img|<b>/);
  assert.match(hostile, /value="100"/);
});

test("the delete confirmation says what a delete removes", () => {
  const placement = { node_ids: ["spark-a", "spark-b"] };
  const prepared = { generated_profile_ids: ["g-qwen3-8b-00aa11"], placement };
  assert.match(deleteConfirmation({ generated_profile_ids: [], placement }, false), /local draft only/);
  assert.match(deleteConfirmation(prepared, false), /1 generated profile and its recipe directories.*weights and the vLLM image stay/);
  assert.match(deleteConfirmation(prepared, true), /removes the downloaded weights and the vLLM image on 2 nodes/);
});

test("an earlier prepare that could not clean up routes the delete through the nodes", () => {
  const leftover = { generated_profile_ids: [], node_files_left: true, placement: { node_ids: ["spark-a"] } };
  assert.equal(hasNodeFiles(leftover), true);
  assert.equal(hasNodeFiles({ generated_profile_ids: [] }), false);
  assert.match(deleteConfirmation(leftover, false), /recipe directory an earlier prepare left/);
  assert.doesNotMatch(deleteConfirmation(leftover, false), /local draft only/);
});

test("a draft names a local image by id only, never with a release", () => {
  const form = { release_tag: "v0.35.0", cuda_variant: "cu129", local_image: "" };
  assert.deepEqual(runtimeBody(form), { release_tag: "v0.35.0", cuda_variant: "cu129" });
  assert.deepEqual(runtimeBody({ ...form, local_image: "vllm-v0.35.0-engram-disk" }), { local_image: "vllm-v0.35.0-engram-disk" });
});

test("a fit row names its placement and shows no size it could not estimate", () => {
  const markup = fitRows([
    { node_count: 6, placement: "expert", engram_on_disk: true, weights_per_node_bytes: 57 * GIB, fits: true },
    { node_count: 6, placement: "expert", engram_on_disk: false, weights_per_node_bytes: null, fits: false },
  ]);
  assert.match(markup, /expert parallelism, Engram tables on disk/);
  assert.match(markup, /data-fits="unknown">[\s\S]*cannot be estimated/);
  assert.equal(countMatches(markup, /weights per node/g), 1);
  assert.equal(countMatches(markup, /fits</g), 1);
  assert.match(markup, /engram-disk-offload/);
});

test("the refresh during a prepare does not interrupt typing", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { page, root, act } = await openRecipes({ "GET /recipes": { items: [{ ...recipe, status: "preparing" }] } });
  const refresh = async () => { t.mock.timers.tick(4000); await settle(); };
  enter(root.querySelector("#recipe-link"), "Qwen/Qwen3");
  await refresh();
  assert.equal(page.activeElement?.id, "recipe-link");
  assert.equal(page.activeElement.value, "Qwen/Qwen3");
  act("copy").click();
  assert.equal(root.querySelector("#recipe-link").value, `Qwen/Qwen3-8B@${recipe.model.revision}`);
  enter(root.querySelector(`[data-recipe-setting="gpu_memory_utilization"]`), "0.");
  await refresh();
  assert.equal(page.activeElement?.dataset.recipeSetting, "gpu_memory_utilization");
  assert.equal(page.activeElement.value, "0.");
  enter(root.querySelector(`[data-recipe-setting="port"]`), "");
  await refresh();
  assert.equal(page.activeElement?.dataset.recipeSetting, "port");
  assert.equal(page.activeElement.value, "");
  act("discard").click();
});

test("the field in use shows the new model once its inspection has answered", async () => {
  const inspected = (name) => ({
    model: { ...recipe.model, warnings: [] }, fit: [], suggested: { served_alias: name, display_name: name, settings },
  });
  let answer;
  const answers = [inspected("model-a"), new Promise((resolve) => { answer = resolve; })];
  const { page, root, act, save } = await openRecipes({ "POST /catalog/models/inspect": () => answers.shift() });
  const alias = () => root.querySelector(`[data-recipe-field="served_alias"]`);
  enter(root.querySelector("#recipe-link"), "org/model-a");
  act("inspect").click();
  await settle();
  enter(root.querySelector("#recipe-link"), "org/model-b");
  act("inspect").click();
  enter(alias(), "typed-for-a");
  answer(inspected("model-b"));
  await settle();
  assert.equal(alias().value, "model-b");
  assert.ok(page.activeElement === alias());
  const { model_link, served_alias } = await save();
  assert.deepEqual({ model_link, served_alias }, { model_link: "org/model-b", served_alias: "model-b" });
});

test("a number is sent as typed, so the controller refuses one that it cannot use", async () => {
  const { root, act, save } = await openRecipes({ "POST /recipes": () => new Error("Refused.") });
  act("copy").click();
  const field = (name) => root.querySelector(`[data-recipe-setting="${name}"]`);
  for (const [name, text, sent] of [
    ["max_num_seqs", "1e2", 100], ["max_num_seqs", "1.5", 1.5], ["max_num_seqs", "12e", null], ["max_num_seqs", "", null],
    ["gpu_memory_utilization", "0.855", 0.855], ["gpu_memory_utilization", "0.72", 0.72], ["gpu_memory_utilization", "", null],
  ]) {
    enter(field(name), text);
    assert.equal((await save()).settings[name], sent, `${name} ${text}`);
    assert.equal(field(name).value === "" ? null : Number(field(name).value), sent, "the page shows it after the redraw");
  }
  act("discard").click();
});

test("a refused setting is named as the form names it", async () => {
  const messages = ["max_num_seqs must be an integer between 1 and 1024.", "The recipe name must be 1-120 printable characters."];
  const { failures, act, save } = await openRecipes({ "POST /recipes": () => new Error(messages.shift()) });
  act("copy").click();
  await save();
  await save();
  assert.deepEqual(failures, [
    "Concurrent sequences must be an integer between 1 and 1024. Try again.",
    "The recipe name must be 1-120 printable characters. Try again.",
  ]);
  act("discard").click();
});

test("typing while a recipe is saved does not touch the closed form", async () => {
  const { root, failures, act } = await openRecipes({});
  act("copy").click();
  act("save").click();
  enter(root.querySelector(`[data-recipe-field="served_alias"]`), "too-late");
  await settle();
  assert.equal(root.querySelector("#recipe-form"), null);
  assert.deepEqual(failures, []);
});

test("a form that stays open after a failed inspection is saved for its own model", async () => {
  const { root, act, save } = await openRecipes({ "POST /catalog/models/inspect": () => new Error("Not found.") });
  act("copy").click();
  enter(root.querySelector("#recipe-link"), "org/other");
  act("inspect").click();
  await settle();
  assert.equal((await save()).model_link, `Qwen/Qwen3-8B@${recipe.model.revision}`);
  assert.equal(root.querySelector("#recipe-link").value, "org/other");
});

test("a recipe list that cannot be read is not shown as empty", async () => {
  const { root } = await openRecipes({ "GET /recipes": { items: [] } });
  assert.match(root.textContent, /No recipes yet/);

  answerWith({ "GET /recipes": new Error("The recipe folder cannot be read.") });
  await refreshRecipes();
  assert.match(root.textContent, /The recipe folder cannot be read\./);
  assert.doesNotMatch(root.textContent, /No recipes yet/);
});

test("a prepared recipe can be loaded once the first snapshot is there", async () => {
  const { state, act } = await openRecipes({ "GET /recipes": { items: [{ ...recipe, status: "prepared", profile_id: "r-1" }] } });
  assert.equal(act("load").disabled, false);
  state.setup = null;
  await refreshRecipes();
  assert.equal(act("load").disabled, true);
});
