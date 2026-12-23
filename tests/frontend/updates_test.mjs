// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

import assert from "node:assert/strict";
import test from "node:test";
import {
  helperTone,
  mountUpdates,
  nodeRowMarkup,
  refreshUpdates,
  scheduleSummary,
  updateConfirmation,
} from "../../controller/webui/ui-updates.js";
import { answerWith, enter, openPage, settle } from "./dom.mjs";
import { countMatches } from "./helpers.mjs";

const node = {
  node_id: "spark-a", display_name: "DGX Spark 1", reachable: true, helper: "ready", message: "",
  os_version: "Ubuntu 24.04.5 LTS", dgx_version: "7.5.0", kernel: "7.0.0-1019-nvidia", driver: "580.178.04",
  packages: 197, firmware: 0, reboot_required: false, checked: true,
  run: { state: "failed", mode: "apply", step: "apt-upgrade", failed_step: "apt-upgrade" },
};

test("a node row shows its versions, pending updates and last helper run", () => {
  const row = nodeRowMarkup(node);
  assert.match(row, /<dt>Packages<\/dt><dd>197<\/dd>/);
  assert.match(row, /<dt>Firmware<\/dt><dd>0<\/dd>/);
  assert.match(row, /<dt>Reboot required<\/dt><dd>no<\/dd>/);
  assert.match(row, /apply failed at apt-upgrade/);
  assert.doesNotMatch(row, /style=/, "CSP forbids inline styles");
});

test("before the first relay check the counts are unknown, not zero", () => {
  const unchecked = nodeRowMarkup({ ...node, packages: null, firmware: null, reboot_required: null, checked: false, run: null });
  assert.equal(countMatches(unchecked, /<dd>not checked<\/dd>/g), 3);
  assert.equal(countMatches(nodeRowMarkup({ ...node, checked: false }), /<dd>not checked<\/dd>/g), 2);
});

test("node facts are escaped", () => {
  const hostile = nodeRowMarkup({ ...node, node_id: '"><svg onload=x>', display_name: "<img src=x>", kernel: "<script>", message: "<b>sudo</b>" });
  assert.doesNotMatch(hostile, /<img|<script|<svg|<b>/);
});

test("a helper that cannot run yet is a warning; an unreachable node is a danger", () => {
  assert.equal(helperTone("ready"), "success");
  for (const state of ["missing", "outdated", "no-sudo"]) assert.equal(helperTone(state), "warning");
  assert.equal(helperTone("unreachable"), "danger");
});

test("the confirmation names the serving model it stops and reloads", () => {
  const appState = {
    deployments: [{ state: "ready", profileId: "glm" }, { state: "stopped", profileId: "qwen" }],
    profiles: [{ id: "glm", name: "GLM-5.3-Flash NVFP4" }, { id: "qwen", name: "Qwen3 8B" }],
  };
  const serving = updateConfirmation({ nodes: [node, { ...node, node_id: "spark-b" }] }, appState);
  assert.match(serving.message, /stops GLM-5\.3-Flash NVFP4, installs the updates on all 2 nodes, reboots each node that installed something, and loads GLM-5\.3-Flash NVFP4 again/);
  assert.doesNotMatch(serving.message, /Qwen3/, "only a ready deployment is serving");
  assert.match(updateConfirmation({ nodes: [node] }, { deployments: [], profiles: [] }).message, /^No model is serving\. .*reboots each node that installed something/);
});

test("the schedule summary names the days, time and next run", () => {
  assert.equal(scheduleSummary({ enabled: false, weekdays: ["sun"], time: "03:00" }, null, "CET"), "Scheduled updates are off.");
  assert.match(scheduleSummary({ enabled: true, weekdays: ["sun", "mon"], time: "03:00" }, "2026-11-01T03:00:00+01:00", "CET"), /^Mon, Sun at 03:00\. Next run: .*2026.* \(CET\)\.$/);
});

test("the refresh during a check keeps the focus and the typed password", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const page = openPage(`<section id="page-updates"></section>`);
  const root = page.querySelector("#page-updates");
  const settings = { enabled: false, weekdays: ["sun"], time: "03:00", source: "directory", directory: "/mirror" };
  answerWith({
    "GET /updates": () => ({
      nodes: [{ ...node, helper: "missing" }], checking: true, checked_at: null, check_error: null, active_operation_id: null, last_operation: null,
      settings, settings_error: null, schedule_error: null, next_run_at: null, timezone: "CET",
    }),
  });
  mountUpdates(root, { state: { page: "updates" }, toast: assert.fail });
  await refreshUpdates();
  const refresh = async () => { t.mock.timers.tick(3000); await settle(); };
  enter(root.querySelector("#update-sudo-password"), "secret");
  await refresh();
  assert.equal(page.activeElement?.id, "update-sudo-password");
  root.querySelector(`[data-updates-field="directory"]`).focus();
  settings.directory = "/mirror/new"; // Saved in another window.
  await refresh();
  assert.equal(page.activeElement?.dataset.updatesField, "directory");
  assert.equal(page.activeElement.value, "/mirror/new");
  enter(root.querySelector(`[data-updates-field="directory"]`), "/mirror/up");
  await refresh();
  assert.equal(root.querySelector("#update-sudo-password").value, "secret");
  assert.equal(page.activeElement?.dataset.updatesField, "directory");
  assert.equal(page.activeElement.value, "/mirror/up");
  const directorySource = root.querySelector(`[data-updates-field="source"][value="directory"]`);
  directorySource.focus();
  await refresh();
  assert.equal(page.activeElement?.attributes.value, "directory");
});

test("the directory shown after a save is the one that the next save sends", async () => {
  const root = openPage(`<section id="page-updates"></section>`).querySelector("#page-updates");
  const overview = (directory) => ({
    nodes: [node], checking: false, checked_at: null, check_error: null, active_operation_id: null, last_operation: null,
    settings: { enabled: false, weekdays: ["sun"], time: "03:00", source: "directory", directory },
    settings_error: null, schedule_error: null, next_run_at: null, timezone: "CET",
  });
  const requests = answerWith({ "GET /updates": overview("/mirror"), "POST /updates/settings": ({ directory }) => overview(directory) });
  mountUpdates(root, { state: { page: "updates" }, toast() {} });
  await refreshUpdates();
  const directory = () => root.querySelector(`[data-updates-field="directory"]`);
  const save = () => root.querySelector(`[data-updates-action="save"]`).click();
  enter(directory(), "/mirror/a");
  save();
  enter(directory(), "/mirror/ab");
  await settle();
  const shown = directory().value;
  save();
  await settle();
  assert.equal(requests.at(-1)[1].directory, shown);
});

test("a driver version that a node did not report is unknown", async () => {
  const root = openPage(`<section id="page-updates"></section>`).querySelector("#page-updates");
  const versions = { kernel_before: "7.0.0-1018-nvidia", kernel_after: "7.0.0-1019-nvidia", driver_before: "", driver_after: "580.178.04" };
  answerWith({
    "GET /updates": {
      nodes: [node], checking: false, checked_at: null, check_error: null, active_operation_id: null,
      last_operation: { id: "op-1", state: "succeeded", updated_at: "2026-12-23T09:00:00Z", result: { nodes: [{ node_id: "spark-a", packages: 3, firmware: null, rebooted: true, ...versions }] } },
      settings: { enabled: false, weekdays: ["sun"], time: "03:00", source: "online", directory: null },
      settings_error: null, schedule_error: null, next_run_at: null, timezone: "CET",
    },
  });
  mountUpdates(root, { state: { page: "updates" }, toast: assert.fail });
  await refreshUpdates();
  assert.match(root.textContent, /kernel 7\.0\.0-1018-nvidia → 7\.0\.0-1019-nvidia · driver unknown → 580\.178\.04/);
});

test("a refresh leaves the time field in the page, so its cursor stays on the minute", async () => {
  const root = openPage(`<section id="page-updates"></section>`).querySelector("#page-updates");
  const overview = {
    nodes: [node], checking: false, checked_at: null, check_error: null, active_operation_id: null, last_operation: null,
    settings: { enabled: true, weekdays: ["sun"], time: "03:00", source: "online", directory: null },
    settings_error: null, schedule_error: null, next_run_at: null, timezone: "CET",
  };
  answerWith({ "GET /updates": overview });
  mountUpdates(root, { state: { page: "updates" }, toast: assert.fail });
  await refreshUpdates();
  let interruptions = 0;
  root.addEventListener("focusout", () => { interruptions += 1; });
  enter(root.querySelector(`[data-updates-field="time"]`), "05:00");
  overview.nodes = [{ ...node, kernel: "7.0.0-1020-nvidia" }, { ...node, node_id: "spark-b" }];
  overview.schedule_error = "The last run failed.";
  await refreshUpdates();
  assert.equal(interruptions, 0);
  const text = root.textContent;
  assert.match(text, /7\.0\.0-1020-nvidia.*spark-b.*The last run failed\./s, "the rest of the page is current");
  root.querySelector(`[data-updates-action="save"]`).focus();
  await refreshUpdates();
  assert.equal(root.textContent, text, "and complete, in the same order");
  assert.equal(root.querySelector(`[data-updates-field="time"]`).value, "05:00");
});
