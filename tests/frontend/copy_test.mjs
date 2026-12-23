// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test, { mock } from "node:test";
import { answerWith, openPage, settle } from "./dom.mjs";
import { operationResource } from "./helpers.mjs";

// Answers a request for logs once the operation's entry here has resolved.
const held = new Map();
const logsOf = (id) => async () => { await held.get(id); return { logs: [{ message: `log of ${id}` }] }; };

mock.timers.enable({ apis: ["setTimeout", "setInterval"] });
const page = openPage(readFileSync(new URL("../../controller/webui/index.html", import.meta.url), "utf8"));
answerWith({
  "GET /api/health": { status: "ok", loading: false },
  "GET /bootstrap": {
    nodes: [], models: [], profiles: [], deployments: [], warnings: [], watchdog: { paused: false, deployments: [] },
    operations: ["first", "second"].map((id) => operationResource({ id, state: "succeeded", phase: "complete" })),
    health: { status: "ok" }, setup: { setup_required: false, config_error: null },
  },
  "GET /telemetry": { items: [] },
  "GET /operations/first/logs": logsOf("first"),
  "GET /operations/second/logs": logsOf("second"),
});
await import("../../controller/webui/app.js");
await settle();

// What the page says after a click on "Copy redacted context".
async function copySupportContext({ clipboard, execCommand }) {
  Object.defineProperty(navigator, "clipboard", { value: clipboard, configurable: true });
  page.execCommand = execCommand;
  page.querySelector("#copy-support-button").click();
  await settle();
  const toast = page.querySelector("#toast");
  return [toast.dataset.tone, toast.textContent];
}

test("the user learns whether a copy worked", async () => {
  const copied = ["success", "Redacted support context copied."];
  const refused = ["danger", "The browser did not allow copying. Select the text and copy it with the keyboard."];
  assert.deepEqual(await copySupportContext({ clipboard: { writeText: async () => {} } }), copied);
  assert.deepEqual(await copySupportContext({ clipboard: { writeText: async () => { throw new Error("NotAllowedError"); } } }), refused);
  // Without a clipboard interface, the page uses the older copy command.
  assert.deepEqual(await copySupportContext({ execCommand: () => true }), copied);
  assert.deepEqual(await copySupportContext({ execCommand: () => false }), refused);
});

test("Copy logs copies the logs of the operation that the window names", async () => {
  const copied = [];
  Object.defineProperty(navigator, "clipboard", { value: { writeText: async (text) => { copied.push(text); } }, configurable: true });
  const open = async (id) => {
    page.querySelector(`#operation-list [data-operation-id="${id}"]`).click();
    page.querySelector("#operation-detail [data-operation-logs]").click();
    await settle();
  };
  const hold = (id) => { let release; held.set(id, new Promise((resolve) => { release = resolve; })); return release; };
  const copy = async () => { page.querySelector("#log-copy-button").click(); await settle(); return copied.at(-1); };
  await open("first");
  assert.equal(await copy(), "log of first");

  const answerSecond = hold("second");
  await open("second");
  await copy();
  assert.equal(copied.length, 1, "there is nothing to copy while the logs load");
  answerSecond();
  await settle();
  assert.equal(await copy(), "log of second");

  const answerFirst = hold("first");
  await open("first");
  await open("second");
  answerFirst();
  await settle();
  assert.match(page.querySelector("#log-modal-meta").textContent, /^second /);
  assert.equal(await copy(), "log of second", "a late answer for another operation is ignored");
});
