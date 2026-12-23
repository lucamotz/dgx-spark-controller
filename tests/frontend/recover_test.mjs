// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test, { mock } from "node:test";
import { answerWith, enter, openPage, settle } from "./dom.mjs";
import { nodeResource, operationResource, profileResource } from "./helpers.mjs";

const shared = (id, name) => profileResource({ id, display_name: name, api_alias: id, deployment_mode: "shared-vllm" });
const snapshot = {
  nodes: [nodeResource("spark-a")], deployments: [], operations: [], warnings: [],
  models: ["single", "model-b", "model-a"].map((id) => ({ profile_id: id, nodes: [] })),
  profiles: [profileResource({ id: "single" }), shared("model-b", "Model <B>"), shared("model-a", "Model A")],
  watchdog: { paused: false, deployments: [] }, health: { status: "ok" }, setup: { setup_required: false, config_error: null },
};

mock.timers.enable({ apis: ["setTimeout", "setInterval"] });
const page = openPage(readFileSync(new URL("../../controller/webui/index.html", import.meta.url), "utf8"));
const recovery = operationResource({ id: "op-recover", action: "recover", state: "succeeded" });
const requests = answerWith({
  "GET /api/health": { status: "ok", loading: false },
  "GET /bootstrap": () => snapshot, "GET /telemetry": { items: [] }, "GET /operations/op-recover": recovery, "POST /recover": { operation: recovery },
});
await import("../../controller/webui/app.js");
await settle();

const choice = () => page.querySelector("#confirm-modal select");
const options = () => choice().querySelectorAll("option").map((option) => option.textContent);
const recovered = () => requests.filter(([route]) => route === "POST /recover").map(([, body]) => body.profile_id);
const click = async (id) => { page.querySelector(id).click(); await settle(); };
const openDialog = async (changes) => {
  Object.assign(snapshot, changes);
  await click("#refresh-button");
  await click("#recover-button");
};

test("the operator chooses which profile to recover", async () => {
  await openDialog({});
  assert.deepEqual(options(), ["model-b · Model <B>", "model-a · Model A"], "only profiles that can be recovered");
  assert.equal(choice().value, "model-b");
  assert.match(choice().closest("label").textContent, /^Profile to recover/);
  enter(choice(), "model-a");
  await click("#confirm-modal-accept");
  assert.deepEqual(recovered(), ["model-a"]);
});

test("the profile that probably runs is preselected, and cancelling recovers nothing", async () => {
  const before = recovered().length;
  await openDialog({ nodes: [nodeResource("spark-a", { active_model_alias: "model-a" })] });
  assert.equal(choice().value, "model-a");
  await click("#confirm-modal-cancel");
  await openDialog({ nodes: [nodeResource("spark-a")], deployments: [{ id: "dep-1", profile_id: "model-a", state: "unknown", node_ids: ["spark-a"] }] });
  assert.equal(choice().value, "model-a");
  await click("#confirm-modal-cancel");
  assert.equal(recovered().length, before);
});

test("a single profile is only named", async () => {
  await openDialog({ profiles: [shared("model-a", "Model A")], deployments: [] });
  assert.equal(choice(), null);
  assert.match(page.querySelector("#confirm-modal-message").textContent, /matching Model A, then/);
  await click("#confirm-modal-accept");
  assert.equal(recovered().at(-1), "model-a");
});
