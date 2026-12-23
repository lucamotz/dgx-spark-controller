// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test, { mock } from "node:test";
import { answerWith, openPage, settle } from "./dom.mjs";

mock.timers.enable({ apis: ["setTimeout", "setInterval"] });
const page = openPage(readFileSync(new URL("../../controller/webui/index.html", import.meta.url), "utf8"));
answerWith({
  "GET /bootstrap": {
    nodes: [], models: [], profiles: [], deployments: [], operations: [], warnings: [], watchdog: { paused: false, deployments: [] },
    health: { status: "ok" }, setup: { setup_required: false, config_error: null },
  },
  "GET /telemetry": { items: [] },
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
