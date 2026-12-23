// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

import assert from "node:assert/strict";
import test from "node:test";
import {
  fingerprintListMarkup,
  hostKeyConflict,
  hostKeyConflictMarkup,
  knownHostsNote,
  mountSetup,
  refreshSetup,
} from "../../controller/webui/ui-setup.js";
import { answerWith, enter, openPage, settle } from "./dom.mjs";
import { countMatches } from "./helpers.mjs";

const overview = {
  setup_required: true,
  nodes_file_exists: false,
  default_targets: ["192.0.2.0/24"],
  default_ssh_user: "operator",
  ssh_keys: [{ id: "key-1", display_path: "~/.ssh/id_ed25519", source: "user" }],
};

async function openSetup(routes) {
  const page = openPage(`<section id="page-setup"></section>`);
  const root = page.querySelector("#page-setup");
  const toasts = [];
  const requests = answerWith({ "GET /setup": overview, ...routes });
  mountSetup(root, { toast: (message) => toasts.push(message), requestConfirmation: async () => true });
  await refreshSetup();
  return { page, root, toasts, requests, act: (action) => root.querySelector(`[data-setup-action="${action}"]`) };
}

const ed25519 = { key_type: "ssh-ed25519", fingerprint_sha256: "SHA256:ZkAslGjFiUHdGf/WUL8rQvkib4PTvQatUV0OUQSncCA", trusted: false, user_known_hosts: "match" };
const ecdsa = { key_type: "ecdsa-sha2-nistp256", fingerprint_sha256: "SHA256:fcnX8bTy2fadY1720RFvPERxO/I/Edqh2SAA8+K0OBs", trusted: false, user_known_hosts: "absent" };
const rsa = { key_type: "ssh-rsa", fingerprint_sha256: "SHA256:TabztiQrWJmAw5SZMv3Dd+xRME/F9Hx/4hq6EyUFdks", trusted: false, user_known_hosts: "mismatch" };

const identity = {
  ok: true, hostname: "spark-1a2b", product_name: "NVIDIA DGX Spark", sys_vendor: "NVIDIA", gpus: ["GB10"], memory_total_bytes: 1, docker_version: "29.0",
  disk_free_bytes: 1, interfaces: [], hf_token_present: false, is_dgx_spark: true, spark_evidence: [], warnings: [],
};

// A server that is another machine on another port, and has a home directory per user.
async function openIdentifiedNode(host) {
  const setup = await openSetup({
    "POST /setup/host-keys": { keys: [{ ...ed25519, trusted: true }] },
    "POST /setup/identify": ({ port, user }) => ({
      identity: { ...identity, suggested: { id: `spark-${port}`, display_name: `Spark ${port}`, model_roots: [`/home/${user}/models`] } },
    }),
  });
  const { root, act } = setup;
  enter(root.querySelector("#setup-manual-host"), host);
  act("add-manual").click();
  const field = (name) => root.querySelector(`[data-node-field="${name}"][data-host="${host}"]`);
  const start = (action) => root.querySelector(`[data-setup-action="${action}"][data-host="${host}"]`).click();
  const run = async (action) => { start(action); await settle(); };
  const text = () => field("port").closest(".setup-node").textContent;
  await run("host-keys");
  await run("identify");
  assert.match(text(), /trusted/);
  assert.equal(field("nodeId").value, "spark-22");
  return { ...setup, field, start, run, text };
}

test("another SSH port is another server: its host key and identity are asked for again", async () => {
  const { page, requests, field, run, text } = await openIdentifiedNode("192.0.2.7");
  enter(field("port"), "2222");
  assert.doesNotMatch(text(), /trusted|SHA256:|DGX Spark identified/);
  assert.ok(page.activeElement === field("port"), "the redraw does not interrupt typing");
  assert.equal(field("port").value, "2222");
  await run("host-keys");
  assert.deepEqual(requests.at(-1), ["POST /setup/host-keys", { host: "192.0.2.7", port: 2222 }]);
  await run("identify");
  assert.equal(field("nodeId").value, "spark-2222");
  assert.equal(field("displayName").value, "Spark 2222");
});

test("another SSH user keeps the host key but not the identity or the model root", async () => {
  const { field, run, text } = await openIdentifiedNode("192.0.2.8");
  enter(field("displayName"), "Rack 1");
  enter(field("user"), "admin");
  assert.match(text(), /trusted/);
  assert.doesNotMatch(text(), /DGX Spark identified/);
  await run("identify");
  assert.equal(field("modelRoot").value, "/home/admin/models");
  assert.equal(field("displayName").value, "Rack 1");
});

test("the connection of a node cannot change while a request for it runs", async () => {
  const { root, field, start } = await openIdentifiedNode("192.0.2.9");
  start("identify");
  for (const name of ["user", "port", "keyId"]) assert.equal(field(name).disabled, true, name);
  await settle();
  assert.equal(field("port").disabled, false);
  field("port").focus();
  root.querySelector(`[data-setup-action="identify"][data-host="192.0.2.9"]`).dispatch("click"); // Without moving the focus.
  assert.equal(field("port").disabled, true, "also in the field in use");
  await settle();
});

test("an SSH port that is no number is not taken for port 22", async () => {
  const { requests, field, run, text } = await openIdentifiedNode("192.0.2.12");
  enter(field("port"), "2222e");
  assert.doesNotMatch(text(), /trusted|SHA256:|DGX Spark identified/);
  await run("host-keys");
  assert.deepEqual(requests.at(-1), ["POST /setup/host-keys", { host: "192.0.2.12", port: null }], "the controller refuses it");
  assert.equal(field("port").value, "2222e", "and the text is there to correct");
});

test("what surrounds the field in use follows a new identification", async () => {
  const { page, root, field } = await openIdentifiedNode("192.0.2.11");
  const card = () => field("nodeId").closest(".setup-identity").getAttribute("data-spark");
  assert.equal(card(), "true");
  field("nodeId").focus();
  identity.is_dgx_spark = false;
  root.querySelector(`[data-setup-action="identify"][data-host="192.0.2.11"]`).dispatch("click"); // Without moving the focus.
  await settle();
  identity.is_dgx_spark = true;
  assert.equal(card(), "false");
  assert.ok(page.activeElement === field("nodeId"));
});

test("an emptied field stays empty, and shows a default that is filled in later", async () => {
  const { page, requests, field, run } = await openIdentifiedNode("192.0.2.10");
  enter(field("port"), "2222");
  enter(field("port"), "");
  await refreshSetup();
  assert.equal(field("port").value, "");
  assert.ok(page.activeElement === field("port"));
  enter(field("user"), "");
  await refreshSetup();
  assert.equal(field("user").value, "operator");
  assert.ok(page.activeElement === field("user"));
  await run("identify");
  assert.deepEqual(requests.at(-1), ["POST /setup/identify", { host: "192.0.2.10", port: 22, user: "operator", key_id: "key-1" }]);
});

test("each known_hosts comparison has its own note", () => {
  assert.deepEqual(knownHostsNote("match"), { tone: "success", text: "matches your ~/.ssh/known_hosts" });
  assert.deepEqual(knownHostsNote("mismatch"), { tone: "danger", text: "differs from your ~/.ssh/known_hosts" });
  assert.equal(knownHostsNote("revoked").tone, "danger");
  assert.deepEqual(knownHostsNote("absent"), { tone: "neutral", text: "not in your known_hosts" });
  assert.equal(knownHostsNote("unknown"), null);
  assert.equal(knownHostsNote(undefined), null);
});

test("a first run needs a controller without nodes and without a nodes.json", async () => {
  for (const [setup_required, nodes_file_exists, eyebrow] of [
    [true, false, "First run"],
    [true, true, "Cluster membership"], // It cannot be read.
    [false, false, "Cluster membership"], // Started with --nodes and another file.
  ]) {
    const { root } = await openSetup({ "GET /setup": { ...overview, setup_required, nodes_file_exists } });
    assert.equal(root.querySelector(".eyebrow").textContent, eyebrow);
  }
});

test("one list item per key: type and full fingerprint, never joined on one line", () => {
  const markup = fingerprintListMarkup([ed25519, ecdsa, rsa]);
  assert.equal(countMatches(markup, /<li class="fingerprint-item">/g), 3);
  assert.match(markup, /^<ul class="fingerprint-list">/);
  assert.match(markup, /<span class="fingerprint-type">ssh-ed25519<\/span><code class="fingerprint-value">SHA256:ZkAslGjFiUHdGf\/WUL8rQvkib4PTvQatUV0OUQSncCA<\/code>/);
  assert.match(markup, /data-tone="success">matches your ~\/\.ssh\/known_hosts</);
  assert.match(markup, /data-tone="neutral">not in your known_hosts</);
  assert.match(markup, /data-tone="danger">differs from your ~\/\.ssh\/known_hosts</);
  assert.equal(fingerprintListMarkup([]), "");
  assert.doesNotMatch(fingerprintListMarkup([{ ...ed25519, user_known_hosts: "unknown" }]), /known-hosts-note/);
});

test("fingerprint values are escaped even though the server validates them", () => {
  const hostile = fingerprintListMarkup([{ key_type: "<img src=x onerror=bad()>", fingerprint_sha256: '"><script>', user_known_hosts: "absent" }]);
  assert.doesNotMatch(hostile, /<img|<script/);
});

test("a mismatched or revoked key is a danger-toned warning; matches are not", () => {
  assert.equal(hostKeyConflict([ed25519, ecdsa]), false);
  assert.equal(hostKeyConflict([ed25519, rsa]), true);
  assert.equal(hostKeyConflict([{ ...ed25519, user_known_hosts: "revoked" }]), true);
  assert.equal(hostKeyConflictMarkup([ed25519]), "");
  assert.match(hostKeyConflictMarkup([rsa]), /class="setup-error" role="alert"/);
});

test("a refused scan leaves the typed subnets and host for a correction", async () => {
  const { root, toasts, requests, act } = await openSetup({ "POST /setup/scans": () => new Error("Too many targets.") });
  const targets = () => root.querySelector("#setup-targets");
  assert.equal(targets().value, "192.0.2.0/24");
  enter(root.querySelector("#setup-manual-host"), "spark-1a2b.local");
  enter(targets(), "10.0.0.0/24, 10.0.1.0/24");
  act("scan").click();
  await settle();
  assert.deepEqual(toasts, ["Too many targets. Try again."]);
  assert.equal(targets().value, "10.0.0.0/24, 10.0.1.0/24");
  assert.equal(root.querySelector("#setup-manual-host").value, "spark-1a2b.local");

  enter(targets(), "");
  act("scan").click();
  await settle();
  assert.equal(targets().value, "", "an emptied list scans every local network");
  assert.deepEqual(requests.at(-1), ["POST /setup/scans", {}]);

  act("add-manual").click();
  assert.match(root.textContent, /spark-1a2b\.local/);
  assert.equal(root.querySelector("#setup-manual-host").value, "");
});

test("the progress of a scan does not interrupt typing or move the focus", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const scan = { id: "scan-1", state: "running", targets: ["192.0.2.0/24"], progress: { done: 1, total: 4 }, candidates: [], error: null };
  const { page, root, act } = await openSetup({ "POST /setup/scans": { scan }, "GET /setup/scans/scan-1": { scan } });
  const progress = async () => { t.mock.timers.tick(700); await settle(); };
  act("scan").click();
  await settle();
  enter(root.querySelector("#setup-manual-host"), "spark-");
  await progress();
  assert.equal(page.activeElement?.id, "setup-manual-host");
  assert.equal(page.activeElement.value, "spark-");
  act("cancel-scan").focus();
  await progress();
  assert.equal(page.activeElement?.dataset.setupAction, "cancel-scan");
});

test("a scan that cannot be cancelled says why", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const root = openPage(`<section id="page-setup"></section>`).querySelector("#page-setup");
  const scan = { id: "scan-1", state: "running", targets: ["192.0.2.0/24"], progress: { done: 1, total: 4 }, candidates: [], error: null };
  answerWith({
    "GET /setup": { setup_required: true, nodes_file_exists: false, default_targets: ["192.0.2.0/24"], default_ssh_user: "operator", ssh_keys: [] },
    "POST /setup/scans": { scan },
    "POST /setup/scans/scan-1/cancel": () => new Error("The scan does not exist."),
  });
  const toasts = [];
  mountSetup(root, { toast: (message) => toasts.push(message) });
  await refreshSetup();
  root.querySelector(`[data-setup-action="scan"]`).click();
  await settle();
  root.querySelector(`[data-setup-action="cancel-scan"]`).click();
  await settle();
  assert.deepEqual(toasts, ["The scan does not exist. Try again."]);
});
