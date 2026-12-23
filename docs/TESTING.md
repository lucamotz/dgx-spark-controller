# Testing

All normal verification is offline. Tests use local JSON, recorded upstream
responses, an in-memory fake transport and a loopback HTTP server. They never
contact a DGX Spark, run SSH against a real host, or change a remote model.

## Set up

Create the `.venv` as in [AGENTS.md](../AGENTS.md#development-workflow). Its
`dev` extra installs pytest and pre-commit, which installs the linters at the
versions pinned in `.pre-commit-config.yaml`.

## Run the checks

```bash
.venv/bin/python -m pytest tests -q                       # all Python tests
.venv/bin/python -m pytest tests/unit/test_config.py -q   # one module
.venv/bin/python tests/e2e_fake/ui_static_test.py         # UI static checks on their own
for test_file in tests/frontend/*_test.mjs; do node "$test_file"; done  # Node.js, no packages
.venv/bin/pre-commit run --all-files
.venv/bin/pre-commit run eslint --all-files                # JavaScript lint only
```

The frontend tests import the UI modules directly. Most cover pure, exported
helpers. Tests that use a page like an operator run it on the small DOM in
`tests/frontend/dom.mjs`, which has no layout and no real focus or input
handling: check those in a browser. Without a system Node.js, the runtime that
pre-commit provisions for the ESLint and markdownlint hooks works too, for
example `~/.cache/pre-commit/repo*/node_env-lts/bin/node`.

The `prepare.sh` contract tests in `test_recipe_templates.py` need GNU coreutils
and run only on Linux. The PyObjC launcher test runs only on macOS with the
`desktop` extra.

## What the tests cover

A test file without a folder is in `tests/unit/`.

| Layer | Location | Scope |
| --- | --- | --- |
| domain and config | `test_domain.py`, `test_config.py`, `test_paths.py` | operation state transitions, node selection, strict parsing, equal defaults, the committed examples, per-OS directories |
| journal and service | `test_operation_journal.py`, `test_application_service.py` | durability, idempotency, redaction, identifier-only projection |
| SSH and runners | `test_ssh_transport.py`, `test_managed_ssh_transport.py`, `test_telemetry.py`, `test_remote_script_goldens.py` | exact argv, reverse tunnels, secrets on stdin only, ownership, per-node and head-script launch, canary and copy probes, bounded telemetry, every remote script pinned byte for byte in `tests/fixtures/remote_scripts/` |
| discovery | `test_discovery_network.py`, `test_discovery_scanner.py`, `test_discovery_mdns.py`, `test_discovery_hostkeys.py`, `test_discovery_sshkeys.py`, `test_discovery_identify.py` | private-range validation, scan bounds, banner and mDNS parsing, host-key pinning, the read-only `known_hosts` comparison, key discovery and generation (temporary files only), recorded identify probes |
| setup and host | `test_setup_and_host.py` | host-key trust, identify-before-save, setup mode, reload, a generated recipe from setup to load |
| catalog | `test_catalog_http.py`, `test_catalog_huggingface.py`, `test_catalog_vllm_releases.py` | allowlist and redirects, size caps, link parsing, safetensors headers, fit estimates, digest pinning, against `tests/fixtures/catalog/` |
| recipe drafts | `test_recipe_spec.py`, `test_recipe_store.py`, `test_recipe_render.py`, `test_recipe_local_images.py` | draft bounds, damaged draft files, rendered environment and profile, operator-pinned images |
| recipe runs | `test_recipe_service.py`, `test_recipe_prepare.py`, `test_recipe_delete.py` | request checks, progress, lingering, cleanup, restart reattach, delete and its refusals |
| recipe scripts | `test_recipe_templates.py`, `test_recipe_nodeops.py` | the template scripts and the removal scripts run in a local `bash`, status parsing |
| updates | `test_updates_settings.py`, `test_updates_relay.py`, `test_updates_nodeops.py`, `test_updates_helper_script.py` | schedule slots and DST, fail-closed settings, the relay's allowlist, path confinement, cache and tunnels against a local upstream, the helper hash gate before `sudo`, the password on stdin only, the helper's argument and sudoers checks |
| watchdog | `test_watchdog.py` | crash confirmation, crash and quality reports, GPU faults, foreign workloads, recovery with its budget and backoff, pause, draft acceptance windows, copy probes, the hold |
| launcher | `test_launcher.py` | window/browser choice, child ownership, no lifecycle calls |
| lifecycle | `tests/integration/test_fake_operation_engine.py`, `tests/integration/test_operation_traces.py` | load, switch (including across placements), unload, recovery, wrong alias, completion canary, unmanaged conflicts, partial failures, restart proof, journal traces pinned in `tests/fixtures/lifecycle/` |
| cluster update | `tests/integration/test_cluster_update.py` | download while serving, up to date, a pending reboot alone, failed download, partial or unstartable install, a refused reboot, a lost answer to an install start or a reboot request, a node that stays silent after it, a node that never returns, relay tunnel failure, failed restore, unmanaged refusal |
| HTTP | `tests/integration/test_http_api.py`, `test_http_service_routes.py` | loopback binding, the loopback `Host` guard, envelopes, idempotency, lifecycle, watchdog and update routes; setup mode, setup, catalog and recipe routes |
| UI | `tests/e2e_fake/ui_static_test.py`, `tests/frontend/*_test.mjs` | assets, accessibility markers, the route list in [UI.md](UI.md); rendering of status, deployments, models, operations, recipes, setup, telemetry and updates |

The fake transport models memory use, delayed readiness, wrong aliases,
unreachable nodes, unmanaged processes, start/stop failures and completion
canary responses. A healthy fake endpoint with the wrong alias must fail
readiness, an unmanaged process must never be stopped by a switch (also on a
node outside the requested placement), and a failed canary must roll back.
The SSH canary script is exercised through `bash` with a stub `curl`.

Remote scripts and lifecycle journal traces are pinned fixtures. A deliberate
change to either updates the fixture in the same commit: rerun the test with
`DGX_UPDATE_SCRIPT_GOLDENS=1` (scripts) or `DGX_UPDATE_TRACE_GOLDENS=1`
(traces), then review the fixture diff as part of the change.

## Fake mode by hand

Run the service against a throwaway directory:

```bash
DGX_CONTROLLER_HOME=$(mktemp -d) .venv/bin/python -m controller --mode fake --open-browser
```

1. **Setup** opens first. **Scan network** finds two simulated Sparks. Fetch
   and trust each host key, create a controller SSH key (this runs
   `ssh-keygen` inside the temporary directory), enter a user name such as
   `spark`, **Identify** both nodes, **Check direct links**, and save.
2. **Recipes**: inspect a public model such as `Qwen/Qwen3-8B` and pick a
   release. This step contacts Hugging Face, GitHub and Docker Hub. **Prepare**
   is simulated and finishes after a few polls.
3. **Load…** the generated profile, watch the operation, then unload it from
   the Dashboard. Telemetry is labelled **Demo**.
4. **Updates**: install the helper with any password, check, and **Update
   now**. Fake nodes simulate the downloads, installs and reboots; the relay
   listens on loopback but opens no outbound connection.

For the lifecycle alone, without network access or the wizard:

```bash
DGX_CONTROLLER_HOME=$(mktemp -d) .venv/bin/python -m controller --mode fake --open-browser \
  --nodes config/examples/nodes.cluster.example.json \
  --profiles config/examples/profiles
```

Fake mode never becomes a live qualification; do not switch it to
`--mode live` as a shortcut.

## Continuous integration

`.github/workflows/ci.yml` runs on every pull request, every push to `main`, and on demand:

| Job | Runs |
| --- | --- |
| `pre-commit` | Python 3.14: all hooks on all files |
| `test` | Ubuntu and macOS × Python 3.12, 3.13, 3.14: `pytest tests -q`, `bash -n` on the packaging scripts |
| `frontend` | Node.js 22: every `tests/frontend/*_test.mjs` |
| `package` | Python 3.14: builds the sdist and wheel, checks the wheel contains the UI and assets, installs it, and runs both entry points with `--help` |
| `macos-app` | builds `build/DGXSparkController.app`, checks the plist, icon and executable, and verifies the ad-hoc signature |

The pre-commit hooks are ruff (lint and format), typos, markdownlint-cli2,
actionlint, shellcheck, JSON and whitespace checks, mypy on `controller` and
`tools`, ESLint, an SPDX header check, a no-spaces-in-file-names check, and a
`commit-msg` hook that adds a DCO `Signed-off-by` line.

ESLint runs the recommended rules (`eslint.config.mjs`) on the Node.js runtime
that pre-commit installs. There is no formatter for JavaScript.

## Live checks

There is no automated live test. Loading, switching or unloading on real nodes
interrupts whatever they serve, and an update also reboots them, so run live
checks only deliberately, on nodes you own, when an interruption is
acceptable. A generated profile stays `qualified: false` regardless of a
successful live load; see [Model profiles](MODEL_PROFILES.md#qualification).
