import assert from "node:assert/strict";
import test from "node:test";
import { deleteConfirmation, fitRows, hasNodeFiles, nodeProgressMarkup, runtimeBody } from "../../controller/webui/ui-recipes.js";
import { GIB, countMatches } from "./helpers.mjs";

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
  const local = deleteConfirmation({ generated_profile_ids: [], placement: { node_ids: ["spark-a"] } }, false);
  assert.match(local, /local draft only/);
  const prepared = deleteConfirmation({ generated_profile_ids: ["g-qwen3-8b-00aa11"], placement: { node_ids: ["spark-a", "spark-b"] } }, false);
  assert.match(prepared, /1 generated profile and its recipe directories/);
  assert.match(prepared, /weights and the vLLM image stay/);
  const purge = deleteConfirmation({ generated_profile_ids: ["g-qwen3-8b-00aa11"], placement: { node_ids: ["spark-a", "spark-b"] } }, true);
  assert.match(purge, /removes the downloaded weights and the vLLM image on 2 nodes/);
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
