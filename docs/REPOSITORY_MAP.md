# Repository map

Every module and its task. How the modules depend on each other, and what each
part must not do, is in [Architecture](ARCHITECTURE.md).

## Tree

```text
controller/                 the installable package
├── main.py, __main__.py    the service command: options, ServiceHost and HTTP server
├── launcher.py             the desktop launcher command: native window or browser
├── launcher_service.py     the launcher's local service child: reuse, start, stop
├── launcher_window.py      the launcher's native pywebview window and its pages
├── server.py               loopback HTTP routes and static UI files
├── host.py                 ServiceHost: setup mode, hot reload, long-lived services
├── app.py                  ControllerApplication: lifecycle requests and one worker
├── resources.py            browser-safe API resource shapes and text redaction
├── projection.py           profile + node IDs -> DeploymentSpec
├── orchestrator.py         load, unload, recover, maintenance restarts; rollback
├── verification.py         preflight, readiness, completion canary and release proofs
├── leases.py               cluster and node leases, renewed in the background
├── reconcile.py            settles deployments and interrupted operations
├── watchdog.py             probes serving deployments; queues reports and recoveries
├── quality_watch.py        degraded output: draft acceptance and copy probes
├── crash_report.py         the journaled crash and quality reports
├── operations.py           operation and deployment records, legal transitions
├── persistence.py          SQLite journal: operations, events, deployments, leases
├── domain.py               immutable records of nodes, profiles and local images
├── config.py               strict JSON parsing into these records
├── errors.py               base class of failures with a code and a next step
├── paths.py                per-OS directories, DGX_CONTROLLER_HOME, private files
├── telemetry.py            shared, rate-limited cache of capacity samples
├── transport/              observations and lifecycle commands on the nodes
│   ├── base.py             the NodeTransport protocol and its records
│   ├── fake.py             NodeTransport over deterministic in-memory nodes
│   ├── managed_ssh.py      NodeTransport over SSH
│   ├── managed_config.py   validated node and cluster-recipe settings
│   ├── observation.py      unit and cluster probes and their parsers
│   ├── vllm_identity.py    exact argv and environment identity of a container
│   ├── preflight_checks.py read-only launch gates
│   ├── cluster_scripts.py  cluster start, stop, overlay and marker scripts
│   ├── telemetry.py        the capacity probe
│   ├── script_output.py    parsing of KEY=VALUE script output
│   └── ssh.py              bounded `ssh ... bash -s` execution of fixed scripts
├── runners/systemd_user.py named `systemd --user` units for single-node profiles
├── discovery/              onboarding wizard backend
│   ├── setup.py            SetupService: wizard state; writes nodes.json
│   ├── network.py          local interfaces and private scan targets
│   ├── scanner.py          bounded subnet scan and candidate ranking
│   ├── probes.py           bounded TCP, SSH banner, DNS and HTTP probes of one host
│   ├── mdns.py             minimal mDNS browser
│   ├── hostkeys.py         ssh-keyscan, fingerprints, known_hosts files
│   ├── sshkeys.py          key discovery and generation; never reads a private key
│   ├── identify.py         read-only identity probe and link check over SSH
│   └── commands.py         bounded argv-only local command runner
├── catalog/                read-only upstream lookups
│   ├── http.py             allowlisted, bounded HTTPS requests; TTL cache
│   ├── huggingface/        from a model link to a memory fit
│   │   ├── links.py        repository ID and revision of a pasted link
│   │   ├── model_info.py   metadata pinned to one commit
│   │   ├── tensor_split.py expert and Engram table sizes from safetensors headers
│   │   └── memory_fit.py   advisory per-node memory fit
│   └── vllm_releases.py    vLLM releases and digest-pinned arm64 images
├── recipes/                recipe builder
│   ├── service.py          RecipeService: drafts, requests and the recipe worker
│   ├── spec.py             validated drafts and their bounded settings
│   ├── store.py            one JSON file per draft
│   ├── catalog_client.py   cached access to catalog/
│   ├── local_images.py     operator-pinned local vLLM images
│   ├── render.py           remote environment files and the generated profile
│   ├── generated.py        generated profile files in the data directory
│   ├── prepare.py          the journaled prepare run
│   ├── delete.py           the journaled delete-recipe run
│   ├── artifacts.py        which weights and images a delete may remove
│   ├── journaling.py       shared operation outcomes and prepare history
│   ├── nodeops.py          prepare and removal steps over SSH
│   ├── fake.py             the same steps on in-memory nodes, for fake mode
│   ├── removal_scripts.py  the fixed scripts that delete files on a node
│   └── templates/vllm-release/   pinned prepare.sh, start.sh, stop.sh
├── updates/                scheduled system updates of the nodes
│   ├── service.py          UpdateService: Updates page, helper install, schedule
│   ├── settings.py         schedule and download source in update-settings.json
│   ├── engine.py           ClusterUpdateEngine: the journaled update run
│   ├── nodeops.py          helper calls, node probe, reverse tunnels, and a fake
│   ├── node_reports.py     records and parsers of what a node reports
│   ├── relay.py            loopback download relay: Internet with a cache, or a local directory
│   └── templates/          root helper dgx-spark-controller-update.sh
├── assets/                 application icons; generate_icon.py renders them
└── webui/                  static UI; its modules are listed in UI.md
config/examples/            node and local-image examples and, in profiles/, one reviewed profile
packaging/macos/            build_app.sh, Info.plist and launcher templates
packaging/linux/            install.sh, uninstall.sh, desktop entry and user unit templates
run.sh                      runs the service from the checkout's .venv
tools/pre_commit/           repository-local pre-commit checks (SPDX headers)
tests/                      unit, integration, UI and Node.js tests, listed in TESTING.md
docs/                       this documentation; docs/adr/ holds decision records
.github/workflows/ci.yml    CI
eslint.config.mjs           ESLint flat config for controller/webui and tests/frontend
```

`build/` (the macOS app bundle) and `.venv/` are generated and not committed.

## Entry points

| Command | Module | Purpose |
| --- | --- | --- |
| `dgx-spark-controller`, `python -m controller` | `controller.main` | run the loopback service |
| `dgx-spark-controller-app`, `python -m controller.launcher` | `controller.launcher` | start or reuse the service and open the UI |

Service options: `--mode live|fake` (default `live`), `--host` (loopback
only), `--port` (default 18876), `--nodes`, `--profiles` (repeatable),
`--database`, `--open-browser`, and `--no-startup-reconcile` (diagnostics
only). `live` is the only mode that can change a remote node. Installation is
in [Install](INSTALL.md).

## Where to change what

Node and profile fields, operation states, error codes and safety invariants
are in [AGENTS.md](../AGENTS.md#files-that-change-together).

| Change | Files that change together |
| --- | --- |
| lifecycle invariant | the profile, [Model profiles](MODEL_PROFILES.md), [Operations](OPERATIONS.md), a fake-node scenario test before the code |
| API shape | `server.py`, `app.py`, `resources.py` or `host.py`, [API](API.md), [UI](UI.md), `tests/integration/test_http_api.py` or `tests/unit/test_http_service_routes.py` |
| transport or runner | the protocol, the fake transport, the SSH tests and the remote-script goldens in `tests/fixtures/remote_scripts/`, [Security](SECURITY.md) or [Operations](OPERATIONS.md) if ownership or command boundaries change |
| setup wizard | `discovery/`, `webui/ui-setup.js`, discovery and setup tests, [Setup](SETUP.md) |
| recipe builder or templates | `recipes/`, `catalog/`, `webui/ui-recipes.js`, `tests/unit/test_recipe_*.py`, [Recipes](RECIPES.md); a template change produces new script hashes, so existing generated profiles keep their old pinned copies on the nodes |
| system updates or the node helper | `updates/`, `webui/ui-updates.js`, `tests/unit/test_updates_*.py`, `tests/integration/test_cluster_update.py`, [Operations](OPERATIONS.md#update-the-cluster), [Security](SECURITY.md#system-updates); a helper change changes its SHA-256, so every node reports `outdated` until the helper is installed again from the Updates page |
| watchdog | `watchdog.py`, `quality_watch.py`, `crash_report.py`, `tests/unit/test_watchdog.py`, [Operations](OPERATIONS.md#crash-detection-and-automatic-recovery), [state and error catalog](STATE_AND_ERROR_CATALOG.md#watchdog-codes) |
| launcher | `launcher.py`, `launcher_service.py`, `launcher_window.py`, `tests/unit/test_launcher.py`, [Install](INSTALL.md#what-closing-the-app-does), [UI](UI.md#desktop-launcher) |
| UI only | the page's module in `webui/`, its test in `tests/frontend/`, `tests/e2e_fake/ui_static_test.py`, [UI](UI.md); a new file also needs an entry in the static file list of `server.py` |
