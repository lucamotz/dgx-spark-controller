# Agent and contributor instructions

These instructions apply to all human and AI-assisted changes to this
repository. The project controls model processes on real, shared GPU nodes, so
correctness and safety come before convenience. The rules follow the
[vLLM project's](https://github.com/vllm-project/vllm/blob/main/AGENTS.md).

## Contribution policy

- Search the open issues and pull requests before you start. Do not open a
  second pull request for the same change; explain a different approach in the
  issue.
- One concern per pull request, and no busywork: collect small fixes of one
  kind into one pull request instead of opening one for each.
- A refactor changes no behavior: no API field, error code, journal event or
  remote script byte.
- A human submitter understands and defends every changed line, also when an
  agent wrote it. The description says that AI assistance was used, what
  changes and why, and which checks ran with their results.

## Start here

Read, in order:

1. `README.md`: product scope and safety model.
2. `docs/ARCHITECTURE.md` and `docs/REPOSITORY_MAP.md`: module boundaries.
3. `controller/domain.py` and `controller/config.py`: reviewed desired-state inputs.
4. `controller/server.py`, `app.py`: routes, requests, and the lifecycle worker.
5. `controller/operations.py`, `persistence.py`, `leases.py`, `orchestrator.py`,
   `verification.py`: operation records, journal, locks, side-effect sequencing, proofs.
6. `controller/transport/` and `controller/runners/`: remote boundaries.
7. `controller/host.py`, `watchdog.py`, `discovery/`, `catalog/`, `recipes/`,
   `updates/`: setup mode, crash recovery, onboarding, recipe builder, system updates.
8. `docs/SECURITY.md` and `docs/STATE_AND_ERROR_CATALOG.md`.

## Development workflow

- Never use system `python3` or bare `pip`. Use `uv` and `.venv/bin/python`.

```bash
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/pre-commit install
```

### Tests

```bash
.venv/bin/python -m pytest tests -q
.venv/bin/python -m pytest tests/unit/test_recipe_render.py -v
.venv/bin/python tests/e2e_fake/ui_static_test.py
for test_file in tests/frontend/*_test.mjs; do node "$test_file"; done
```

When adding tests: decide what failure you are guarding against and test it at
the cheapest level (unit over integration over end to end). Assert observable
behavior through public APIs. Extend existing files and helpers before adding
new ones: `harness.py` (polling, error codes, inline executors, remote scripts in a
local `bash`), `catalog_fakes.py`, `discovery_fakes.py`, `recipe_fakes.py` and
`transport_specs.py` in `tests/unit/`, `tests/integration/lifecycle_fakes.py`,
`tests/frontend/helpers.mjs`, `tests/frontend/dom.mjs` (a page used like an
operator), and the fakes of fake mode: `FakeNodeTransport`,
`FakeDiscoveryBackend`, `FakeRecipeNodeOps`, `FakeUpdateNodeOps`. Tests must be
offline and deterministic; they never touch a real node. One behavior per
test with the smallest setup; no trivial tests (defaults, getters, "no
exception") and no tests for states real deployments cannot reach. Never
synchronize with a fixed sleep; poll a condition with a timeout.

### Linters

```bash
.venv/bin/pre-commit run --all-files
.venv/bin/pre-commit run ruff-check --all-files
.venv/bin/pre-commit run mypy --all-files
```

### Coding style

- Match the existing style: frozen dataclasses for records, explicit
  validation with stable error codes, absolute imports, at most 88 characters
  per line, and the two SPDX lines at the top of every Python file.
- Make the most surgical change. Do not touch unrelated code or formatting.
- Name functions so that a call reads without its docstring: a verb plus the
  object (`write_private_json`, `_require_loopback_host`), no abbreviations.
- Split a function that does several things into named steps. Inline a trivial
  helper that has one caller.
- Code that appears a third time becomes a helper in the module that owns the
  concept. Search for an existing one first, above all these:

  | Need | Use |
  | --- | --- |
  | an error with a code and a next step | a subclass of `errors.ControllerError` |
  | a private local file | `paths.write_private_file`, `paths.write_private_json` |
  | a timestamp or a cutoff | `operations.utc_now` |
  | a lowercase hash, digest, commit or release tag check | the patterns in `domain` |
  | end a load, unload, recover or update with an `OperationError` | `OperationJournal.finish_with_error` |
  | end a recipe operation with an error | `recipes.journaling` |
  | `KEY=VALUE` output of a remote script | `transport.script_output` |
  | text shown in the browser | `resources.safe_text` |
  | a local command whose output you read | `discovery.commands.run_captured` |
  | a script on a node | `transport.ssh.SSHExecutor` |
  | a request, markup or click handler in the UI | `webui/ui-core.js` |

- No speculative generality: no unused options, flags, parameters or
  single-implementation abstractions, and no defensive `try`/`except` or
  checks for states that cannot happen. Validation at trust boundaries and the
  fail-closed checks in "Frozen contracts" are required, not defensive.
- Comments and docstrings are brief and explain a non-obvious *why*: no
  restating the code, no history of a fix. One line is the normal docstring;
  add Google-style sections (`Args:`/`Returns:`/`Raises:`) only for what the
  signature does not show.
- Shell scripts pass `shellcheck -s bash` with the repository `.shellcheckrc`.
- Give these rules to every coding subagent before it starts.

### Dependencies

The service uses only the Python standard library, and the UI has no packages
and no build step. Keep both that way. A new development tool needs a reason
that the present ones do not cover. Linters are pinned in
`.pre-commit-config.yaml` only, pytest and pre-commit in `pyproject.toml` only.

### Commit messages

Use imperative subject lines and add trailers:

```text
Add per-node launch for generated recipes

Co-authored-by: Agent Name Here
Signed-off-by: Your Name <you@example.com>
```

The pre-commit `commit-msg` hook adds `Signed-off-by` automatically.

## Frozen contracts

- JSON `schema_version` is required and equals `1` for nodes and profiles.
  Unknown JSON keys fail closed. `controller/config.py` and
  `controller/domain.py` hold the same defaults; `test_config.py` compares them.
- The browser never submits a shell command, arbitrary path, flag, environment
  variable, or SSH invocation. New request fields must be identifiers or
  bounded values validated server-side. The one path is the update source
  directory, which only the update relay reads ([ADR-0007](docs/adr/0007-controller-mediated-node-updates.md)).
- The controller never stores a password. The node user's sudo password is
  accepted once, in memory, to install the update helper; afterwards sudo
  allows only the helper's fixed subcommands, and its SHA-256 is verified
  before every call.
- Remote model/script paths in profiles are absolute. Launch scripts are pinned
  by SHA-256 and verified before every start and stop.
- The recipe template scripts (`controller/recipes/templates/`) parse their
  environment file as data with an explicit key allowlist; values are limited
  to `[A-Za-z0-9._:/@+-]`. Never `source` or `eval` recipe input.
- Readiness requires process identity, HTTP `/health == 200`, and the exact
  `/v1/models` alias. A healthy port alone is insufficient.
- A conflicting model is stopped and memory recovery is verified before a new
  model starts.
- Closing the app or the service never stops a model. Only a journaled load,
  unload, recover or update may.
- Recipe preparation never starts, stops, or adopts a model process. Each
  successful prepare registers a new generated profile; a running deployment's
  contract is never mutated.
- Discovery only reads: private subnets of at most /22, SSH banners, and a
  fixed read-only probe. Host keys are trusted only after the operator confirms
  the fingerprint.
- A cluster update downloads before it stops anything, reboots only nodes
  that installed updates, and restores the stopped deployments through the
  normal readiness checks. Nodes download updates only through the controller's
  relay; a recipe prepare pulls its image and weights on the node itself.

## Files that change together

- Node or profile field, or its default: `controller/domain.py`,
  `controller/config.py`, the examples in `config/examples/`,
  `tests/unit/test_config.py`, `docs/CONFIGURATION.md`.
- Operation state, transition, or error code: the code, its test, and
  `docs/STATE_AND_ERROR_CATALOG.md`.
- API route: `controller/server.py`, `docs/API.md`, an HTTP test, the UI module
  that calls it, and `docs/UI.md`.
- Recipe template: the script, `controller/recipes/render.py` (identity
  fragments must match the launched command), and
  `tests/unit/test_recipe_templates.py` (the contract tests run the real script).
- Safety invariant: the code, `docs/SECURITY.md`, an ADR in `docs/adr/`, and a
  scenario test written before the implementation.

## Known traps

- Do not add `pkill -f`, broad process names, or port-only checks to runtime
  code.
- Do not duplicate launch flags outside the pinned script; profiles carry
  identity fragments as verification evidence only.
- Do not treat an inventory file as runnable; only a reviewed or generated
  profile is runnable.
- Do not silently adopt or kill an unmanaged process during reconciliation.
- Do not put private key contents, API tokens, or unredacted command output in
  JSON, operation events, fixtures, logs, or documentation.
- Controller node ids are configuration identity; never require them to equal
  the remote hostname.
- Live operations interrupt whatever model is serving on the selected nodes.
  Never run live-node commands from the test suite.
