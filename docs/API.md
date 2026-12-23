# Local API

The API is implemented by `controller.server`, `controller.host` and
`controller.app`. It listens on a loopback address only and serves the UI from
the same origin. There is no CORS support (`OPTIONS` answers `405`) and no
remote administration surface. No route accepts a shell command, script path,
flag, environment variable, SSH option or arbitrary URL. The update settings
accept one local directory path, which only the update relay reads.

## Run a fake service

Use fake mode to explore the API. It never opens an SSH connection:

```bash
DGX_CONTROLLER_HOME=$(mktemp -d) .venv/bin/python -m controller --mode fake --port 18876
```

This starts in setup mode with two simulated nodes to discover. To start with
nodes and the example profile already configured instead:

```bash
DGX_CONTROLLER_HOME=$(mktemp -d) .venv/bin/python -m controller --mode fake --port 18876 \
  --nodes config/examples/nodes.cluster.example.json \
  --profiles config/examples/profiles
```

Recipe catalog routes contact Hugging Face, GitHub and Docker Hub even in fake
mode. Stopping the service with `Ctrl-C` never unloads a remote model.

## Routes

GET routes also answer `HEAD`.

### Always available

| Method | Route | Status | Response |
| --- | --- | --- | --- |
| GET | `/api/health` | `200` | health object |
| GET | `/api/v1/bootstrap` | `200` | combined snapshot with `health` and `setup` |

### Lifecycle

These routes answer `409 setup_required` while no node is configured.

| Method | Route | Status | Response |
| --- | --- | --- | --- |
| GET | `/api/v1/nodes` | `200` | `{"items": [...]}` |
| GET | `/api/v1/nodes/{id}` | `200` | one node |
| POST | `/api/v1/nodes/{id}/refresh` | `200` | refreshed node (synchronous) |
| GET | `/api/v1/telemetry` | `200` | cached capacity samples and `interval_seconds` |
| GET | `/api/v1/models` | `200` | `{"items": [...]}` |
| GET | `/api/v1/profiles` | `200` | `{"items": [...]}` |
| GET | `/api/v1/deployments` | `200` | `{"items": [...]}` |
| POST | `/api/v1/deployments` | `202` | `{"operation": {...}}` load or switch |
| DELETE | `/api/v1/deployments/{id}` | `202` | `{"operation": {...}}` unload |
| GET | `/api/v1/operations?limit=50` | `200` | `{"items": [...]}`, newest first |
| GET | `/api/v1/operations/{id}` | `200` | one operation |
| GET | `/api/v1/operations/{id}/logs?node={node}&cursor={cursor}` | `200` | bounded log chunk |
| POST | `/api/v1/operations/{id}/cancel` | `202` | `{"operation": {...}}` |
| POST | `/api/v1/reconcile` | `202` | `{"operation": {...}}` read-only reconciliation |
| POST | `/api/v1/recover` | `202` | `{"operation": {...}}` baseline recovery |
| GET | `/api/v1/watchdog` | `200` | pause switch and watched deployments |
| POST | `/api/v1/watchdog` | `200` | the same, after pausing or resuming |

### System updates

These routes also answer `409 setup_required` while no node is configured.

| Method | Route | Status | Response |
| --- | --- | --- | --- |
| GET | `/api/v1/updates` | `200` | settings, schedule, helper and per-node update status |
| POST | `/api/v1/updates/settings` | `200` | the same, after saving |
| POST | `/api/v1/updates/check` | `202` | the same, with a background check started |
| POST | `/api/v1/updates/helper` | `200` | `{"results": [...], "updates": {...}}` |
| POST | `/api/v1/updates/run` | `202` | `{"operation": {...}}` cluster update |

### Setup wizard

| Method | Route | Status | Response |
| --- | --- | --- | --- |
| GET | `/api/v1/setup` | `200` | host status plus local networks, default targets and SSH keys |
| POST | `/api/v1/setup/scans` | `202` | `{"scan": {...}}` |
| GET | `/api/v1/setup/scans/{id}` | `200` | `{"scan": {...}}` |
| POST | `/api/v1/setup/scans/{id}/cancel` | `202` | `{"scan": {...}}` |
| GET | `/api/v1/setup/ssh-keys` | `200` | `{"items": [...]}` |
| POST | `/api/v1/setup/ssh-keys` | `201` | `{"key": {...}, "public_key": "..."}` |
| POST | `/api/v1/setup/host-keys` | `200` | `{"host", "port", "keys": [...]}` |
| POST | `/api/v1/setup/host-keys/trust` | `200` | `{"host", "port", "trusted": n}` |
| POST | `/api/v1/setup/identify` | `200` | `{"identity": {...}}` |
| POST | `/api/v1/setup/links` | `200` | `{"host", "links": {...}}` |
| POST | `/api/v1/setup/nodes` | `200` | `{"nodes": [...], "path": "..."}` |

### Catalog and recipes

| Method | Route | Status | Response |
| --- | --- | --- | --- |
| POST | `/api/v1/catalog/models/inspect` | `200` | `{"model", "fit", "suggested"}` |
| GET | `/api/v1/catalog/vllm-releases?prereleases=1` | `200` | `{"items": [...]}` |
| GET | `/api/v1/catalog/local-images` | `200` | `{"items": [...]}` |
| GET | `/api/v1/recipes` | `200` | `{"items": [...]}` |
| POST | `/api/v1/recipes` | `201` | `{"recipe": {...}}` |
| GET | `/api/v1/recipes/{id}` | `200` | `{"recipe": {...}}` |
| POST | `/api/v1/recipes/{id}` | `200` | `{"recipe": {...}}` partial update |
| DELETE | `/api/v1/recipes/{id}` | `200` | `{"deleted": "<id>"}`, only without generated profiles |
| POST | `/api/v1/recipes/{id}/prepare` | `202` | `{"operation": {...}}` |
| POST | `/api/v1/recipes/{id}/delete` | `202` | `{"operation": {...}}` journaled delete |

## Request rules

- Bodies are JSON objects sent with `Content-Type: application/json` (`415
  invalid_content_type` otherwise) and a `Content-Length` of at most 64 KiB
  (`413 request_too_large`). Routes without a body accept no body or `{}`.
- Unknown body keys are rejected. Query parameters may appear only once.
  `limit` is an integer from 1 to 100.
- Every lifecycle mutation, `prepare`, recipe `delete` and update run needs an
  `Idempotency-Key` header matching `[A-Za-z0-9][A-Za-z0-9._:-]{0,199}`. Reusing a key for the same
  action returns the existing operation; reusing it for a different lifecycle
  action is `409 idempotency_conflict`. Setup, recipe-draft and the other
  update routes do not use keys.
- Every `/api/v1/` request must carry a `Host` header naming `localhost` or
  a loopback address, on any port (`403 invalid_host_header` otherwise). This
  blocks DNS-rebinding pages and still allows an SSH tunnel to another local
  port.
- A browser may send a POST or DELETE only from the controller's own page: an
  `Origin` header must be `http://` plus the `Host` header, and
  `Sec-Fetch-Site` must be `same-origin` or `none` (`403 cross_origin_request`
  otherwise). Other clients send neither header. A local proxy that adds HTTPS
  or rewrites `Host` breaks this rule, so its users can only read.
- A newly created operation that the worker cannot accept because the
  controller is shutting down is cancelled (event
  `queued_operation_interrupted`) and the request answers `503
  controller_shutting_down`.
- Unknown routes answer `404 route_not_found`. OPTIONS answers `405
  method_not_allowed`, and methods other than GET, HEAD, POST, DELETE and
  OPTIONS answer `501`.

## Health, bootstrap and setup mode

`GET /api/health` describes only the local process:

```json
{"status": "ok", "version": "0.2.0", "schema_version": 1, "loading": false, "mode": "live", "setup_required": false}
```

`loading` is true while the service starts and contacts the nodes, and when it
does so later because the configuration could not be loaded at the start. Until
then `mode` and `setup_required` are missing, GET requests under `/api/v1/` wait,
and POST and DELETE answer `503 controller_loading` and change nothing. `mode` is
`live` or `fake`. `setup_required` is true while no valid `nodes.json` is loaded.
The route also answers while the configuration is loaded again; requests that
need the nodes wait for that.

`GET /api/v1/bootstrap` returns `nodes`, `models`, `profiles`, `deployments`,
`operations` (latest 50), `warnings`, `watchdog` (as `GET /api/v1/watchdog`),
`health` and `setup`. In setup mode the
collections are empty. `setup` is the host status:

```json
{
  "mode": "live",
  "configured": true,
  "setup_required": false,
  "reload_pending": false,
  "config_error": null,
  "nodes_path": "/home/user/.config/dgx-spark-controller/nodes.json"
}
```

`reload_pending` is true while a configuration change waits for a lifecycle
operation to finish, or for another try after an error. `config_error` holds
`{"code", "message"}` when `nodes.json` or a profile file cannot be read or fails
validation, or when the last reload failed (`internal_error`). Every request
tries again until the configuration loads.

## Read resources

Node state is observed state; it is never inferred from a request. The nested
`deployment` is null unless the observation identifies that exact journaled
deployment on this node.

```json
{
  "id": "spark-a",
  "display_name": "DGX Spark 1",
  "management_address": "192.0.2.10",
  "state": "idle",
  "last_refresh_at": "2026-10-10T14:02:00+00:00",
  "endpoint": "http://192.0.2.10:8000",
  "active_model_alias": null,
  "runtime_version": null,
  "memory": {"total_bytes": 137438953472, "used_bytes": 0, "used_percent": 0.0, "free_bytes": 137438953472, "swap_used_bytes": null},
  "gpu": {"name": "GB10", "utilization_percent": null},
  "warnings": [],
  "deployment": null
}
```

`GET /api/v1/models` lists one artifact record per profile, named by its
`profile_id`, with the nodes that profile admits; presence on a node is
`unverified` until proven. `GET /api/v1/profiles` exposes safe metadata
only, never a command:

```json
{
  "id": "g-qwen3-8b-1a2b3c",
  "display_name": "Qwen3-8B (vLLM v0.31.0)",
  "model_id": "hf-qwen-qwen3-8b-b968826d",
  "api_alias": "qwen3-8b",
  "backend": "vllm",
  "deployment_mode": "shared-vllm",
  "node_count": 2,
  "startup_timeout_seconds": 2400,
  "expected_memory_bytes": 16381516776,
  "weights_bytes": 16381516776,
  "gpu_memory_utilization": 0.85,
  "reserved_memory_bytes": 116822900736,
  "validation_state": "generated",
  "origin": "generated",
  "qualified": false,
  "provenance": {"hf_repo": "Qwen/Qwen3-8B", "hf_revision": "b968826d9c46dd6066d109eabc6255188de91218", "vllm_release": "v0.31.0", "vllm_version": "0.31.0", "draft_id": "r-0123456789ab"},
  "node_ids": ["spark-a", "spark-b"],
  "endpoint_port": 8000,
  "invariants": ["generated-recipe-unqualified", "served-alias-exact-match"]
}
```

`origin` is `reviewed` or `generated`; `qualified` is true only for reviewed
profiles. `weights_bytes` is the size of the model weights
(`expected_memory_bytes` carries the same value under its older name; it is
not a memory estimate). Several generated recipes can share one set of
weights, so for generated profiles `gpu_memory_utilization` is the recipe's
vLLM setting and `reserved_memory_bytes` the unified memory the recipe
reserves on each node: the utilization times the smallest node memory of its
placement, as pinned in the profile's start gate. Both are `null` for
reviewed profiles. Deployments:

```json
{
  "id": "dep-g-qwen3-8b-1a2b3c",
  "profile_id": "g-qwen3-8b-1a2b3c",
  "desired_state": "ready",
  "state": "ready",
  "node_ids": ["spark-a", "spark-b"],
  "endpoint": "http://192.0.2.10:8000",
  "alias": "qwen3-8b",
  "owning_operation_id": "op-example",
  "created_at": "2026-10-10T14:00:00+00:00",
  "updated_at": "2026-10-10T14:05:00+00:00"
}
```

## Live capacity monitoring

`GET /api/v1/telemetry` reads memory and GPU counters independently of
lifecycle observations. It accepts no parameters, creates no operation, and
cannot establish readiness.

```json
{
  "interval_seconds": 10,
  "items": [{
    "node_id": "spark-a",
    "sampled_at": "2026-10-10T12:00:00+00:00",
    "status": "ok",
    "simulated": false,
    "memory": {"total_bytes": 137438953472, "available_bytes": 34359738368, "used_bytes": 103079215104, "used_percent": 75.0, "swap_used_bytes": 0},
    "gpu": {"utilization_percent": 42.0},
    "message": ""
  }]
}
```

- Memory is unified system RAM; used bytes are `MemTotal - MemAvailable`. GPU
  utilization is the driver-reported busy percentage of GPU 0, not memory
  occupancy.
- `status` is `ok`, `partial` (one of memory or GPU missing) or `unavailable`.
  Unknown values are `null`, never zero. Fake mode sets `simulated: true`.
- Collection is serialized and cached across browser tabs: each node is
  sampled at most once per ten seconds, failures included. An uncached request
  can take up to eight seconds per node. There is no background collector.
- The remote script reads `/proc/meminfo` and runs one `nvidia-smi` query
  under a three-second hard timeout. Below 1 GiB `MemAvailable` the GPU query
  is skipped and `message` says why.

## Lifecycle mutations

### Load or switch

```bash
curl -fsS -X POST http://127.0.0.1:18876/api/v1/deployments \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: load-001' \
  --data '{"profile_id":"g-qwen3-8b-1a2b3c","node_ids":["spark-a","spark-b"]}'
```

The body accepts `profile_id`, `node_ids` and an optional `confirmation`
(UI metadata, not an authorization bypass). The `202` response wraps a
queued operation:

```json
{
  "operation": {
    "id": "op-example",
    "action": "load",
    "state": "queued",
    "phase": "queued",
    "progress_percent": 0,
    "message": "Operation accepted and queued.",
    "profile_id": "g-qwen3-8b-1a2b3c",
    "deployment_id": "dep-g-qwen3-8b-1a2b3c",
    "node_ids": ["spark-a", "spark-b"],
    "requester": null,
    "requested_at": "2026-10-10T14:00:00+00:00",
    "started_at": null,
    "updated_at": "2026-10-10T14:00:00+00:00",
    "events": [{"sequence": 1, "timestamp": "2026-10-10T14:00:00+00:00", "phase": "queued", "code": "operation_queued", "message": "Operation accepted and queued."}]
  }
}
```

Poll `GET /api/v1/operations/{id}` until `state` is `succeeded`, `failed`,
`cancelled` or `needs-attention`. A finished operation may carry `result`
(for example `{"deployment_id": ..., "expected_alias": ...}`) or `error` with
`code`, `message` and `remediation`.

When the profile enables a completion canary, a load's `result` (on success,
and on a `completion_canary_failed` failure) also carries text-free evidence:

```json
{"completion_canary": {"node_id": "spark-a", "passed": true, "http_status": 200, "latency_ms": 840, "completion_tokens": 4, "finish_reason": "stop"}}
```

A load whose selected nodes run part of a larger managed deployment stops that
deployment on all of its nodes; the operation's `node_ids` stay the requested
placement. Such a switch can fail before any mutation with `operation_locked`,
`unmanaged_conflict` or `partial_cluster_conflict` (see
[Operations](OPERATIONS.md#switching-across-placements)). Lifecycle failures
are reported in the finished operation's `error`, not as HTTP errors.

### Unload, refresh, reconcile, recover, logs

```bash
curl -fsS -X DELETE http://127.0.0.1:18876/api/v1/deployments/dep-g-qwen3-8b-1a2b3c \
  -H 'Idempotency-Key: unload-001'
curl -fsS -X POST http://127.0.0.1:18876/api/v1/nodes/spark-a/refresh
curl -fsS -X POST http://127.0.0.1:18876/api/v1/reconcile -H 'Idempotency-Key: reconcile-001'
curl -fsS -X POST http://127.0.0.1:18876/api/v1/recover \
  -H 'Content-Type: application/json' -H 'Idempotency-Key: recover-001' \
  --data '{"profile_id":"g-qwen3-8b-1a2b3c","confirmation":true}'
curl -fsS 'http://127.0.0.1:18876/api/v1/operations/op-example/logs?node=spark-a'
```

- Unload stops only the proven deployment, then verifies process, endpoint and
  alias removal and memory recovery. Closing the browser or app never calls it.
- Refresh is a synchronous read. Reconcile is a durable operation that only
  reads the nodes and updates the journal's deployment states. It cannot be
  cancelled once it has started.
- Recover accepts only a registered `shared-vllm` profile ID (`409
  recovery_not_supported` otherwise). It proves the profile's exact runtime
  identity on every present rank, runs the paired stop script, and verifies
  the post-stop baseline.

### Watchdog

```bash
curl -fsS http://127.0.0.1:18876/api/v1/watchdog
curl -fsS -X POST http://127.0.0.1:18876/api/v1/watchdog \
  -H 'Content-Type: application/json' --data '{"paused":true}'
```

```json
{
  "paused": false,
  "deployments": [
    {
      "deployment_id": "dep-g-qwen3-8b-1a2b3c",
      "profile_id": "g-qwen3-8b-1a2b3c",
      "auto_recover": true,
      "quality_watch": {
        "min_acceptance_percent": 12,
        "consecutive_windows": 2,
        "recover": true,
        "acceptance_percent": null,
        "low_windows": 0,
        "copy_probe": {
          "consecutive_failures": 2,
          "failures": 0,
          "last": null
        }
      },
      "degraded": true,
      "state": "recovery-scheduled",
      "failed_probes": 0,
      "operation_id": "op-quality-report",
      "attempt": 2,
      "max_attempts": 3,
      "next_attempt_at": "2026-10-10T14:10:00.000+00:00",
      "message": null
    }
  ]
}
```

`operation_id` is the operation that last left the deployment in its state,
`message` the error message of one that needs attention. `quality_watch` is
`null` unless the profile enables it; otherwise it holds the profile's
floor, run length and `recover` switch, the last counted window's
`acceptance_percent` (`null` until one was counted) and the number of
`low_windows` in a row so far. Its `copy_probe` is `null` unless the profile
enables it; otherwise it holds the failures needed to trip, the `failures`
in a row so far and the `last` verdict (`pass`, `fail`, `inconclusive`, or
`null` before the first). `degraded` is `true` while a quality report
owns the deployment, so a `recovery-scheduled`, `superseded` or
`needs-attention` state follows a degradation rather than a crash. The pause
switch is the only request field; a JSON body keeps other sites from
sending it.

Operations the watchdog queues carry `"requester": "watchdog"`. A finished
`crash-report` has `result.crashed`, `result.ranks` (`node_id`, `role`,
`problem`, `exit_code`), `result.support_bundle` (the bundle's path below
the log directory) and, when a recovery is scheduled,
`result.auto_recovery` (`attempt`, `max_attempts`, `not_before`). A finished
`quality-report` has the same fields except `result.crashed`; its message
names the low windows' acceptance. See
[Operations](OPERATIONS.md#crash-detection-and-automatic-recovery) and
[the quality watch](OPERATIONS.md#output-quality-watch).

### Cancel

`POST /api/v1/operations/{id}/cancel` takes no body:

- A **live prepare** is signalled to stop and the response is
  `202 {"operation": {"id": "<id>", "cancel_requested": true}}`. The prepare
  stops its node units and download containers at its next poll, removes its
  own recipe directory, and finishes `cancelled` (event `prepare_cancelled`);
  downloaded weights and the image are kept. `cancel_requested` does not promise
  that state. Once the controller has seen every node finish, the prepare only
  copies the recipe's files to the nodes and registers its profile, and it ends
  `succeeded` although it was asked to stop. It ends `failed` if a step fails. A
  controller restart forgets a request that the prepare has not acted on yet,
  and the prepare goes on. Read the final `state` of the operation.
- A **queued recipe delete** is cancelled at once with the same response.
  A running delete is short and is not cancellable.
- Any other operation needs an `Idempotency-Key`. A **queued** lifecycle
  operation is cancelled before any remote work. A **running** one answers
  `409 operation_not_cancellable`. A finished operation is returned
  unchanged.

## Setup wizard routes

All setup routes work in setup mode. None of them changes anything on a node.

- `GET /api/v1/setup` returns the host status fields above plus `networks`
  (`interface`, `address`, `network`), `default_targets`, `ssh_keys`,
  `nodes_file_exists` and `default_ssh_user` (the controller host's login
  name, or `""` when it is not a valid node user name).
- `POST /api/v1/setup/scans` with `{"targets": ["192.0.2.0/24"]}` (optional;
  up to eight private IPv4 networks of at most /22 each) starts a background
  scan. Only one scan runs at a time (`409 scan_in_progress`). A scan has
  `id`, `state` (`running`, `succeeded`, `failed`, `cancelled`), `targets`,
  `progress` (`done`, `total`), `candidates` and `error`. Each candidate has
  `address`, `hostname`, `ssh_open`, `ssh_banner`, `open_ports`,
  `served_models`, `likely_spark`, `confidence` (`high`, `medium`, `low`) and
  `reasons`. A cancelled scan keeps the hosts found so far, but their facts can
  be missing, and a Spark is then not marked as likely.
- `GET /api/v1/setup/ssh-keys` lists selectable keys: `id`, `path`,
  `display_path`, `source` (`nvidia-sync`, `ssh-dir`, `controller`),
  `has_public_key`, `key_type`. `POST` generates the controller key and
  returns it with its public key; it never overwrites an existing key
  (`400 ssh_key_exists`).
- `POST /api/v1/setup/host-keys` with `{"host", "port"}` returns
  `keys: [{"key_type", "fingerprint_sha256", "trusted", "user_known_hosts"}]`.
  `trusted` refers to the controller `known_hosts`. `user_known_hosts`
  compares the key with the operator's own `~/.ssh/known_hosts`, read with
  `ssh-keygen -F` and never written: `match`, `mismatch` (a different key of
  the same type is recorded), `revoked` (marked `@revoked`), `absent` (no key
  of that type is recorded) or `unknown` (the file could not be read).
  `POST /api/v1/setup/host-keys/trust` with `{"host", "port",
  "fingerprints": [...]}` re-fetches the keys and pins only matching ones
  (`409 host_key_mismatch` if none match).
- `POST /api/v1/setup/identify` with `{"host", "port", "user", "key_id"}`
  returns `{"identity": {...}}`. Connection problems are not HTTP errors:
  `identity.ok` is false and `identity.error_code` is one of `auth_failed`
  (with `copy_id_command`), `host_key_untrusted`, `host_key_changed`,
  `unreachable`, `ssh_refused`, `host_unresolvable`, `ssh_key_not_found`,
  `ssh_missing`, `ssh_failed` or `probe_failed`. A successful identity carries
  hardware, Docker, systemd and network facts, `is_dgx_spark`, `warnings`,
  `cluster_addresses` and a `suggested` node entry. `gpu_container_support`
  says how Docker exposes the GPU: `runtime` (the `nvidia` runtime is
  registered), `cdi` (an `nvidia.com/gpu` CDI device is discovered, Docker 28
  and later) or `null` (neither, which adds a warning); `nvidia_runtime`
  remains as a boolean.
- `POST /api/v1/setup/links` with `{"host", "port"}` pings the cluster
  addresses of every other identified node from that node and returns
  `{"links": {"198.51.100.2": true}}`. More than 256 addresses are refused with
  `too_many_cluster_addresses` before anything runs on a node.
- `POST /api/v1/setup/nodes` with `{"nodes": [...], "replace": false}` writes
  `nodes.json` from nodes identified in the last 30 minutes (`409
  node_not_identified` otherwise). Each entry needs `host`, `port` and
  `key_id`, and may override `node_id`, `display_name`, `model_root` and
  `cluster_addresses` (only addresses the node reported). A `port` other than
  22 is saved as `ssh.port`. Two entries with the same host are refused with
  `invalid_node_config`, also when their ports differ. The response is the
  merged node list and the file path. The controller then reloads.

## Catalog routes

- `POST /api/v1/catalog/models/inspect` with `{"link": "<model link>"}`
  returns `model` (repository, resolved 40-character `revision`, `gated`,
  `license`, `architectures`, `max_position_embeddings`, `quantization`,
  `parameter_count`, `weight_format`, `weight_files`, `weight_bytes`,
  `warnings`, `requires_remote_code`, `routed_experts`, `attention_heads`,
  `kv_heads`, `engram_layers`, `routed_expert_bytes`, `engram_table_bytes`),
  `fit` and `suggested` (`served_alias`, `display_name` and `settings`).
  `suggested.settings` holds every recipe setting with the default
  `POST /api/v1/recipes` applies when the placement is every configured node;
  the UI prefills its form with it.

  `fit` has estimates for each node count up to `min(configured nodes, 8)`:
  `placement` `tensor` from one node, `expert` from two nodes for a model with
  routed experts, and, for a model with Engram layers, each again with
  `engram_on_disk: true`, which needs a runtime with the `engram-disk-offload`
  feature. Those estimates use `routed_expert_bytes` and `engram_table_bytes`,
  which the inspection reads from the safetensors shard headers only for such
  a model; when the headers cannot be read, both stay `null` and a warning
  says why. Each estimate has `node_count`, `placement`, `engram_on_disk`,
  `weights_per_node_bytes`, `usable_per_node_bytes`, `headroom_per_node_bytes`,
  `required_headroom_bytes`, `fits` and `message`; `weights_per_node_bytes`
  and `headroom_per_node_bytes` are `null`, and `fits` is `false`, when a size
  the estimate needs is unknown.
- `GET /api/v1/catalog/vllm-releases` lists recent stable vLLM releases
  (`tag`, `version`, `published_at`, `prerelease`, `html_url`,
  `aarch64_wheels`). `?prereleases=1` includes release candidates.
- `GET /api/v1/catalog/local-images` lists the operator-pinned local images
  from `local-images.json` (`id`, `display_name`, `release_tag`,
  `base_image`, `features`), without paths or hashes, and an empty list
  without the file. An invalid file answers `400 local_images_invalid`. See
  [Configuration](CONFIGURATION.md#local-images).

Catalog results are cached for ten minutes. Upstream failures map to `502`
(`upstream_unavailable`, `upstream_rate_limited`, `upstream_unauthorized`).
A missing model is `404 model_not_found`; a gated model without access is
`400 model_gated`.

## Recipe routes

`POST /api/v1/recipes` requires `model_link`, `node_ids` and either
`release_tag` (with optional `cuda_variant`) or `local_image` (the id of an
operator-pinned [local image](RECIPES.md#local-images)), and accepts
`head_node_id`, `served_alias`, `display_name` and `settings`.
`POST /api/v1/recipes/{id}` accepts the same keys, all optional, and resets
the draft to `draft`. Naming `local_image` together with `release_tag` or
`cuda_variant` is `400 invalid_request`; an unknown id is
`400 local_image_unknown`. Bounds are listed in
[Recipes](RECIPES.md#2-choose-a-runtime-placement-and-settings). A draft
resource:

```json
{
  "draft_id": "r-0123456789ab",
  "display_name": "Qwen3-8B",
  "served_alias": "qwen3-8b",
  "model": {"repo_id": "Qwen/Qwen3-8B", "revision": "b968826d9c46dd6066d109eabc6255188de91218", "weight_bytes": 16381516776, "weight_files": [["model-00001-of-00005.safetensors", 3996250744]], "max_position_embeddings": 40960, "architectures": ["Qwen3ForCausalLM"], "quantization": null, "gated": false, "needs_remote_code": false, "routed_experts": null, "attention_heads": 32, "kv_heads": 8, "engram_layers": null},
  "runtime": {"release_tag": "v0.31.0", "reference": "vllm/vllm-openai@sha256:<64 hex>", "arm64_digest": "sha256:<64 hex>", "cuda_variant": "default", "local_image": null, "build_sha256": null, "features": []},
  "placement": {"node_ids": ["spark-a", "spark-b"], "head_node_id": "spark-a"},
  "settings": {"max_model_len": 32768, "max_num_seqs": 8, "max_num_batched_tokens": 16384, "gpu_memory_utilization": 0.85, "kv_cache_dtype": "auto", "enable_prefix_caching": true, "trust_remote_code": false, "enforce_eager": false, "tool_call_parser": null, "reasoning_parser": null, "parallelism": "tensor", "tokenizer_mode": null, "moe_backend": null, "engram_disk_offload": false, "port": 8000, "startup_timeout_s": 2400},
  "status": "draft",
  "profile_id": null,
  "last_operation_id": null,
  "message": "",
  "created_at": "2026-10-10T09:00:00+00:00",
  "updated_at": "2026-10-10T09:00:00+00:00",
  "schema_version": 1,
  "node_count": 2,
  "model_dir": "Qwen--Qwen3-8B-b968826d",
  "qualified": false
}
```

`GET /api/v1/recipes` answers `400 invalid_recipe` if the folder of the drafts
cannot be read. A single damaged file is left out and logged.

`status` is `draft`, `preparing`, `prepared`, `failed` or `deleting`.
Updating, preparing or deleting a draft that is `preparing` or `deleting`
answers `409 recipe_busy`. Three fields are derived on every read:

- `generated_profile_ids`: the generated profiles this draft produced and that
  still exist (one per successful prepare).
- `node_files_left`: true when an earlier prepare left its recipe directory on a
  node: a failed or cancelled one could not remove it, or the profile file of a
  successful one is gone. The journaled delete removes the directory.
- `progress_by_node`: only while `preparing`, the latest per-node progress of
  its prepare, in the shape below.

`POST /api/v1/recipes/{id}/prepare` takes no body, needs an `Idempotency-Key`,
and returns a `prepare` operation (`409 setup_required` without nodes, `409
update_in_progress` while a cluster update is queued or running). Its
phases are `validating`, `preparing`, `committing` and `complete`; progress
events use the codes `prepare_started`, `prepare_progress`,
`profile_generated` and `prepare_succeeded`, and for a local image
`local_image_building` and `local_image_copying`. A prepare fails with
`linger_required` before touching any node whose user does not linger. On
success, `result` is `{"profile_id": "...", "draft_id": "..."}` and the
operation's `profile_id` names the generated profile.

A `prepare` operation resource also carries `progress_by_node` once the first
progress event is journaled (the last values stay after it finishes). Keys are
the operation's node IDs; values contain no paths or remote text:

```json
"progress_by_node": {
  "spark-a": {"state": "running", "step": "downloading", "downloaded_bytes": 6442450944, "total_bytes": 16381516776},
  "spark-b": {"state": "running", "step": "pulling", "downloaded_bytes": 0, "total_bytes": 16381516776}
}
```

`state` is `running`, `succeeded`, `failed`, `absent` or `unknown`; `step` is
a short lowercase word (`unknown` if the node reported anything else); a byte
count the node did not report is `null`. `downloaded_bytes` is the size of the
model directory, temporary download files included, so it can exceed
`total_bytes`, for example when an earlier cancelled download left a partial
file. A successful prepare removes such stale temporary files.

`DELETE /api/v1/recipes/{id}` deletes a draft that has no generated profiles
and changes nothing on the nodes. For a draft with generated profiles, or with
`node_files_left` (an earlier prepare left its recipe directory on a node), it
answers `409 recipe_prepared`. While one of the draft's own profiles cannot be
read, this route and the next one answer `400 invalid_recipe`.

`POST /api/v1/recipes/{id}/delete` accepts no body, `{}` or
`{"remove_artifacts": true}`, needs an `Idempotency-Key`, and returns a
`delete-recipe` operation (`409 setup_required` without nodes). It also works
for a draft without profiles, for example to remove the weights a failed
prepare left behind. It answers `409 profile_in_use` while a deployment
of one of the draft's profiles is not stopped or a load, unload or recovery
for one of them is queued or running, and `400 invalid_recipe` to
`remove_artifacts` while a recipe, a profile or the record of a deployment that
may need the same weights cannot be read.
Phases are `validating`, `deleting` and `complete`. Events: `delete_started`,
`profile_deleted`, `profile_kept`, `delete_node_skipped`, `artifact_removed`,
`artifact_absent`, `artifact_in_use`, `artifact_refused`, `artifact_failed`,
then `delete_succeeded` or `delete_failed`. On success the draft is gone and
`result` is:

```json
{
  "draft_id": "r-0123456789ab",
  "deleted_profiles": ["g-qwen3-8b-1a2b3c"],
  "artifacts": [
    {"node_id": "spark-a", "kind": "weights", "state": "removed"},
    {"node_id": "spark-a", "kind": "image", "state": "in-use"},
    {"node_id": "spark-a", "kind": "cache-volume", "state": "removed"}
  ]
}
```

`artifacts` is empty without `remove_artifacts`. `kind` is `weights`, `image`
or `cache-volume`; `state` is `removed`, `absent`, `in-use` (another profile,
recipe or deployment on that node still needs it), `refused` or `failed`. A profile whose
node directory could not be removed is kept, and the operation fails with
`recipe_delete_incomplete`; run the delete again once the cause is fixed.
What a delete may remove is described in [Recipes](RECIPES.md#5-delete).

## Update routes

The procedure, helper and relay are described in
[Operations](OPERATIONS.md#update-the-cluster). `GET /api/v1/updates`:

```json
{
  "settings": {"enabled": true, "weekdays": ["sun"], "time": "03:00", "source": "online", "directory": null, "updated_at": "2026-10-29T09:00:00+00:00"},
  "settings_error": null,
  "schedule_error": null,
  "timezone": "CET",
  "next_run_at": "2026-11-01T03:00:00+01:00",
  "helper": {"sha256_prefix": "3f2a9c0d1e4b"},
  "checking": false,
  "check_error": null,
  "checked_at": "2026-10-29T09:05:00+00:00",
  "active_operation_id": null,
  "last_operation": null,
  "nodes": [{
    "node_id": "spark-a",
    "display_name": "DGX Spark 1",
    "reachable": true,
    "helper": "ready",
    "message": "",
    "os_version": "Ubuntu 24.04.5 LTS",
    "dgx_version": "7.5.0",
    "kernel": "6.17.0-1000-nvidia",
    "driver": "580.95.05",
    "packages": 12,
    "firmware": 1,
    "reboot_required": false,
    "checked": true,
    "run": {"state": "succeeded", "mode": "download", "step": "complete", "failed_step": ""}
  }]
}
```

- `time` and `next_run_at` are in the controller host's local time zone
  (`timezone`). `settings_error` holds `{"code", "message"}` when
  `update-settings.json` cannot be read; the defaults, with the schedule
  off, apply until the settings are saved again. `schedule_error` is the
  message of the last refused scheduled submission; `check_error` that of
  the last failed check.
- Node rows come from the last probe (at service start, after a helper
  install, at every check and after each update) and the last check.
  `helper` is `ready`, `missing`, `outdated`, `no-sudo` or `unreachable`.
  Counts are `null` until a check reaches the node; an update that did not
  end `failed` clears them. `run` is the helper's last `download` or `apply`
  run; its `state` is `idle`, `running`, `succeeded`, `failed` or
  `interrupted`.
- `helper.sha256_prefix` identifies the packaged helper the nodes must run.
- `active_operation_id` is the queued or running `update` operation;
  `last_operation` is the newest one as an operation resource.

`POST /api/v1/updates/settings` accepts any of `enabled`, `weekdays`
(`mon` to `sun`), `time` (`HH:MM`), `source` (`online` or `directory`) and
`directory`, merges them over the saved settings and returns the overview.
`directory` must be the absolute path of an existing, readable directory on
the controller host and is stored resolved; it is ignored unless `source` is
`directory`. Errors are `400 invalid_schedule` or `400 invalid_update_source`.

`POST /api/v1/updates/check` requires the body `{}` sent as
`application/json`, so a cross-site form cannot trigger it. It starts one
background check of every node whose helper is `ready` and returns the
overview with `checking` true. It changes no package on a node.

`POST /api/v1/updates/helper` with `{"password": "...", "node_ids": [...]}`
installs the helper synchronously, node by node. `node_ids` is optional and
defaults to every node not reported `ready`. The password must be 1 to 256
characters without a line break (`400 invalid_sudo_password`); it is used for
this request only and never returned. The response holds `updates`, the
overview after a fresh probe of those nodes, and one result per node;
failures are results, not HTTP errors:

```json
"results": [
  {"node_id": "spark-a", "state": "installed"},
  {"node_id": "spark-b", "state": "failed", "code": "sudo_authentication_failed", "message": "sudo on spark-b did not accept the password, or the node user may not use sudo."}
]
```

Check and helper install answer `409 update_in_progress` while an update
operation is queued or running.

`POST /api/v1/updates/run` accepts `{}` or `{"confirmation": true}`, needs
an `Idempotency-Key`, and queues an `update` of every configured node. It
answers `409 update_check_running` while a check runs, `409
helper_install_running` while the helper is being installed, `409
update_in_progress` with the `operation_id` of the queued or running update
(a replay with that operation's key returns it instead), and `409
updates_unavailable` in a controller built without update support. A
running update operation carries `progress_by_node` in the prepare shape
with byte counts `null`; `state` is `running`, `succeeded`, `failed` or
`unknown`, and `step` the helper's step (`starting`, `apt-update`,
`firmware-refresh`, `apt-download`, `firmware-download`, `dpkg-configure`,
`apt-upgrade`, `firmware-update`, `complete`). A finished update's `result`:

```json
{
  "up_to_date": false,
  "restored_deployments": ["dep-g-qwen3-8b-1a2b3c"],
  "nodes": [{"node_id": "spark-a", "packages": 12, "firmware": 1, "rebooted": true, "kernel_before": "6.17.0-1000-nvidia", "kernel_after": "6.17.0-1001-nvidia", "driver_before": "580.95.05", "driver_after": "580.105.08"}],
  "relay": {"files": 15, "bytes": 412316860, "cache_hits": 0, "upstream_bytes": 412316860, "tunnels": 0, "missing": 0, "errors": 0},
  "completion_canary": {"node_id": "spark-a", "passed": true, "http_status": 200, "latency_ms": 840, "completion_tokens": 4, "finish_reason": "stop"}
}
```

`nodes` lists every configured node with its kernel and driver before and
after; `restored_deployments` is set only after a successful restore. An
up-to-date cluster finishes with `up_to_date: true`, zero counts, no reboot
and no restored deployment. A `failed` or `needs-attention` update carries
`result` once it has started to stop the deployments.

## Errors

Every error uses one envelope; mutation errors may add `operation_id`:

```json
{
  "error": {
    "code": "operation_not_found",
    "message": "The requested operation does not exist.",
    "retryable": false,
    "remediation": "Refresh operation history and choose an existing operation."
  }
}
```

Status codes:

| Status | Codes |
| --- | --- |
| `400` | `invalid_json`, `invalid_request`, `invalid_idempotency_key`, `invalid_limit`, `invalid_query`, `content_length_required`, and every setup, catalog, recipe or update validation code not listed below |
| `403` | `invalid_host_header` (a non-loopback `Host` header), `cross_origin_request` (a change sent by another page) |
| `404` | `route_not_found`, `node_not_found`, `profile_not_found`, `deployment_not_found`, `operation_not_found`, `scan_not_found`, `recipe_not_found`, `model_not_found`, `not_found` |
| `405` | `method_not_allowed` |
| `409` | `setup_required`, `idempotency_conflict`, `operation_not_cancellable`, `recovery_not_supported`, `scan_in_progress`, `host_key_mismatch`, `node_not_identified`, `recipe_busy`, `recipe_prepared`, `profile_in_use`, `update_in_progress`, `update_check_running`, `helper_install_running`, `updates_unavailable` |
| `413` | `request_too_large` |
| `415` | `invalid_content_type` |
| `500` | `internal_error`, `static_asset_missing` |
| `502` | `upstream_unavailable`, `upstream_rate_limited`, `upstream_unauthorized` |
| `503` | `controller_loading`, `controller_shutting_down` (lifecycle) |

Setup, catalog and recipe errors set `retryable` to true for `409` and `502`.
Codes are listed in the [state and error catalog](STATE_AND_ERROR_CATALOG.md).
Messages are bounded and redacted before they leave the service: absolute
paths, secret-looking values and command fragments are replaced. This is
[pattern matching](SECURITY.md#data-and-logs), not a guarantee.
