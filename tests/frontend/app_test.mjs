// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test, { mock } from "node:test";
import { answerWith, enter, openPage, settle } from "./dom.mjs";
import { nodeResource, operationResource } from "./helpers.mjs";

/* One controller for the whole file, because app.js boots once when it is
 * imported. `operations` is its journal, newest first; a test changes it and
 * lets time pass. `held` delays the answers for one operation. */
const operations = [
  operationResource({ id: "running", profile_id: "p-running" }),
  operationResource({ id: "older", profile_id: "p-older", state: "succeeded", phase: "complete" }),
];
const held = new Map();
const find = (id) => operations.find((operation) => operation.id === id);
const bootstrap = () => ({
  nodes: [nodeResource("spark-a", { last_refresh_at: "2099-01-01T00:00:00Z" })],
  models: [], profiles: [], deployments: [], operations, warnings: [], watchdog: { paused: false, deployments: [] }, health: { status: "ok" },
  setup: { setup_required: false, config_error: null },
});
let health = { status: "ok", loading: true };
const routes = {
  "GET /api/health": () => health,
  "GET /bootstrap": bootstrap, "GET /telemetry": { items: [] },
  "GET /recipes": { items: [] }, "GET /catalog/vllm-releases": { items: [] }, "GET /catalog/local-images": { items: [] },
};
const serve = (operation) => {
  routes[`GET /operations/${operation.id}`] = async () => { await held.get(operation.id); return find(operation.id); };
};
operations.forEach(serve);

mock.timers.enable({ apis: ["setTimeout", "setInterval"] });
const page = openPage(readFileSync(new URL("../../controller/webui/index.html", import.meta.url), "utf8"));
const requests = answerWith(routes);
await import("../../controller/webui/app.js");
await settle();

const row = (id) => page.querySelector(`#operation-list [data-operation-id="${id}"]`);
const shown = () => page.querySelector("#operation-detail .detail-id")?.textContent;
const pass = async (milliseconds) => { mock.timers.tick(milliseconds); await settle(); };
const openPageNamed = (name) => page.querySelector(`button[data-page-link="${name}"]`).click();
const polls = (id) => requests.filter(([route]) => route === `GET /operations/${id}`).length;

test("before the first snapshot the page does not say that something is missing", async () => {
  const press = (selector) => page.querySelector(selector).click();
  const search = page.querySelector("#operation-search");
  const lists = ["#node-grid", "#recent-operation-list", "#model-grid", "#operation-list", "#warning-list", "#watchdog-list"];
  const listed = () => lists.map((list) => page.querySelector(list).textContent).join("");
  for (const button of ["#recover-button", "#copy-support-button"]) {
    press(button);
    await settle();
    assert.equal(page.querySelector("#toast").textContent, "");
  }
  press("#dashboard-load-button");
  assert.ok(page.querySelector("#deploy-modal-backdrop").hidden);
  press('[data-model-filter="all"]');
  enter(search, "load");
  enter(search, "");
  press("#health-refresh-button");
  await settle();
  assert.equal(listed(), "");

  health = new Error("The controller is gone.");
  await pass(1000);
  assert.equal(page.querySelector("#api-status .connection-label").textContent, "Controller offline");
  assert.equal(listed(), "");
  health = { status: "ok", loading: true };
  press("#refresh-button");
  await settle();
});

test("while the controller loads, the page says that it contacts the nodes", async () => {
  const notice = page.querySelector("#global-notice");
  await pass(60000);
  assert.match(notice.textContent, /is contacting the nodes/);
  assert.equal(notice.dataset.tone, "neutral");
  assert.equal(page.querySelector("#api-status .connection-label").textContent, "Syncing");
  assert.equal(page.querySelector("#node-grid").textContent, "", "not that there are no nodes");
  page.querySelector("#health-refresh-button").click();
  await settle();
  assert.equal(page.querySelector("#api-status .connection-label").textContent, "Contacting nodes");
});

test("the first snapshot also reaches a Recipes page that was drawn before it", async () => {
  const recipes = page.querySelector("#page-recipes");
  openPageNamed("recipes");
  await settle();
  assert.doesNotMatch(recipes.textContent, /No nodes yet/);
  routes["GET /bootstrap"] = () => ({ ...bootstrap(), nodes: [], setup: { setup_required: true, config_error: null } });
  health = { status: "ok", loading: false };
  await pass(1000);
  assert.match(recipes.textContent, /No nodes yet/);
  for (const button of ["#recover-button", "#dashboard-load-button", "#copy-support-button"]) assert.ok(!page.querySelector(button).disabled);
  openPageNamed("dashboard");
  routes["GET /bootstrap"] = bootstrap;
  await pass(15000);
  assert.ok(page.querySelector("#global-notice").hidden);
  assert.match(page.querySelector("#node-grid").textContent, /spark-a/);
});

test("the operation the user selects stays selected while another one runs", async () => {
  openPageNamed("operations");
  await pass(1800);
  assert.equal(shown(), "running", "after a reload the running operation is shown");
  row("older").click();
  for (const wait of [1800, 1800, 15000]) {
    await pass(wait);
    assert.equal(shown(), "older");
  }
  const before = polls("running");
  await pass(1800);
  assert.equal(polls("running"), before + 1, "the running operation is still followed");
});

test("the late answer of a poll that was replaced does not stop the new one", async () => {
  operations.unshift(operationResource({ id: "second", profile_id: "p-second" }));
  serve(find("second"));
  await pass(15000);
  let release;
  held.set("running", new Promise((resolve) => { release = resolve; }));
  row("running").click();
  row("second").click();
  await settle();
  Object.assign(find("running"), { state: "succeeded", phase: "complete" });
  routes["GET /bootstrap"] = () => new Error("Busy."); // The next snapshot would start the poll again.
  release();
  await settle();
  const before = polls("second");
  await pass(1800);
  assert.equal(polls("second"), before + 1);
  assert.equal(shown(), "second");
  routes["GET /bootstrap"] = bootstrap;
});

test("a new operation is shown when the user opens Operations, but does not replace what is read there", async () => {
  Object.assign(find("second"), { state: "succeeded", phase: "complete" });
  await pass(1800);
  row("older").click();
  operations.unshift(operationResource({ id: "third", profile_id: "p-third" }));
  serve(find("third"));
  await pass(15000);
  await pass(1800);
  assert.equal(shown(), "older");
  Object.assign(find("third"), { state: "succeeded", phase: "complete" });
  await pass(1800);
  openPageNamed("dashboard");
  operations.unshift(operationResource({ id: "fourth", profile_id: "p-fourth" }));
  serve(find("fourth"));
  await pass(15000);
  openPageNamed("operations");
  await pass(1800);
  assert.equal(shown(), "fourth");
});

test("an operation that begins on another page while a load runs is shown and followed", async () => {
  openPageNamed("recipes");
  operations.unshift(operationResource({ id: "prepare", profile_id: "p-prepare" }));
  serve(find("prepare"));
  await pass(15000);
  openPageNamed("operations");
  assert.equal(shown(), "prepare");
  const before = polls("prepare");
  await pass(1800);
  assert.equal(polls("prepare"), before + 1);
  row("fourth").click();
  await pass(15000);
  assert.equal(shown(), "fourth", "on the page, the user's choice counts");
});

test("after an operation the page asks again until its nodes were read", async () => {
  openPageNamed("dashboard");
  Object.assign(find("fourth"), { action: "unload", state: "succeeded", phase: "complete", updated_at: "2099-01-01T00:00:10Z" });
  const node = (nodeState, last_refresh_at) => () => ({ ...bootstrap(), nodes: [nodeResource("spark-a", { state: nodeState, last_refresh_at })] });
  routes["GET /bootstrap"] = node("ready", "2099-01-01T00:00:09Z");
  await pass(1800);
  assert.match(page.querySelector("#node-grid").textContent, /Ready/);
  routes["GET /bootstrap"] = node("idle", "2099-01-01T00:00:11Z");
  await pass(1800);
  assert.match(page.querySelector("#node-grid").textContent, /Idle/);
  routes["GET /bootstrap"] = bootstrap;
});
