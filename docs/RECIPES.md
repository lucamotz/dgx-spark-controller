# Build and load a recipe

The **Recipes** page turns a Hugging Face model link and a released vLLM
version, or an operator-pinned [local image](#local-images), into a runnable
profile. The flow has three separate steps, plus a
delete that cleans up after it:

1. **Inspect and save** a draft. Only the controller host talks to Hugging
   Face, GitHub and Docker Hub. Nothing happens on a node.
2. **Prepare** the draft. Every selected node pulls the pinned runtime image
   (a local image is built on the head and copied to the others) and
   downloads the pinned weights. The model that is currently serving is
   not touched.
3. **Load** the generated profile through the normal lifecycle: preflight,
   stop the conflicting deployment, verify memory recovery, start, verify
   readiness, and run one short completion canary.
4. **Delete** a recipe you no longer need. A prepared recipe is deleted by a
   journaled operation that removes its generated profiles and node files,
   and optionally the weights and image that nothing else uses.

Finish [Setup](SETUP.md) first; a draft can only name configured nodes.

## 1. Inspect a model

Paste a model link and press **Inspect**. Accepted forms:

- `https://huggingface.co/<org>/<name>` (also `hf.co`, without scheme, or with
  `/tree/<rev>`, `/blob/<rev>/...`, `/resolve/<rev>/...` or `/commit/<sha>`)
- `<org>/<name>` or `<org>/<name>@<revision>`

The controller resolves the revision to its 40-character commit and pins the
draft to it. It reads the model API document and `config.json` at that commit
and shows the weight size and format, quantization, parameter count, maximum
context, architecture, license, whether the repository is gated, and, from
`config.json`, the attention and KV heads, the routed experts and the Engram
layers (`engram_layer_ids`). Like vLLM, it reads these counts from
`text_config` when `config.json` has one.

It also estimates the memory fit for each node count up to the number of
configured nodes (at most eight): the weights on each node must leave at
least 5% of 85% of 128 GiB for KV cache and activations.

- **Tensor parallelism**, from one node: the weights split evenly.
- **Expert parallelism**, from two nodes, for a model whose `config.json`
  names routed experts: every node holds all non-expert weights and its share
  of the routed experts.
- **Engram tables on disk**, for a model with Engram layers: each placement
  again without the Engram embedding tables, as with `engram_disk_offload`,
  which needs a local image with the `engram-disk-offload` feature. Resident
  tables split under tensor parallelism; every expert-parallel rank holds a
  full copy.

The routed-expert and Engram table sizes come from the safetensors header of
every shard at the pinned commit, read only for **Inspect**: tensors named
`.experts.` (not `shared_experts`) and `.engram.embed.`. If a header cannot
be read, the repository has more than 256 shards, or no tensor matches the
experts or Engram layers `config.json` names, the inspection warns and those
estimates show *cannot be estimated*; inspecting again retries. The estimate
is arithmetic, not a qualification.

For gated or private repositories, set `HF_TOKEN` in the controller's
environment so it can read `config.json` and the shard headers, and run
`hf auth login` on every node for the download. See
[Configuration](CONFIGURATION.md#environment-variables).

## 2. Choose a runtime, placement and settings

- **vLLM release.** The list shows published GitHub releases of
  `vllm-project/vllm` (no nightlies). The controller resolves the official
  `vllm/vllm-openai` image tag on Docker Hub to its `linux/arm64` manifest
  digest and stores the immutable reference
  `vllm/vllm-openai@sha256:<digest>`. A release without an arm64 image fails
  with `runtime_image_unavailable`.
- **CUDA build.** `default`, `cu129` or `cu130`. These map to the image tags
  `vX.Y.Z`, `vX.Y.Z-cu129` and `vX.Y.Z-cu130`.
- **Local image.** Instead of a release, a draft can name an operator-pinned
  local image by its id; see [Local images](#local-images).
- **Nodes.** One to eight configured nodes, one rank per node; the
  `parallelism` setting chooses how the model is split across them. The head
  node (rank 0) serves the endpoint. All selected nodes must report the same
  home directory and have the same first model root.
- **Served model name.** The exact alias clients use and readiness checks,
  `[a-z0-9][a-z0-9._-]{0,63}`. The default is derived from the model name.

Settings are bounded; unknown keys are rejected. The UI form starts from the
defaults the inspect response suggests:

| Setting | Default | Allowed values |
| --- | --- | --- |
| `max_model_len` | model maximum, capped at 32,768 | 512–4,194,304 and at most the model's `max_position_embeddings` |
| `max_num_seqs` | 8 | 1–1,024 |
| `max_num_batched_tokens` | max(8,192, min(default context, 16,384)) | 256–1,048,576 and at least min(context, 2,048) |
| `gpu_memory_utilization` | 0.85 | 0.30–0.95, two decimals |
| `kv_cache_dtype` | `auto` | `auto`, `fp8`, `fp8_e4m3`, `fp8_e5m2` |
| `enable_prefix_caching` | `true` | boolean |
| `enforce_eager` | `false` | boolean |
| `trust_remote_code` | `true` only if the repository ships custom code | boolean; required for such repositories |
| `tool_call_parser` | none | a vLLM parser name, `[a-z0-9_]{1,40}`; also enables auto tool choice |
| `reasoning_parser` | none | a vLLM parser name, `[a-z0-9_]{1,40}` |
| `tokenizer_mode` | none | a vLLM tokenizer mode, `[a-z0-9_]{1,40}`, such as `deepseek_v41` |
| `moe_backend` | none (vLLM chooses) | a vLLM MoE backend, `[a-z0-9_]{1,40}`, such as `marlin` |
| `engram_disk_offload` | `false` | boolean; reads Engram tables from the node's NVMe; see below |
| `parallelism` | `tensor` | `tensor` or `expert`; see below |
| `port` | 8000, 8888 or 8080, whichever every node allows | 1,024–65,535, inside every selected node's `endpoint_ports` |
| `startup_timeout_s` | 2,400 | 120–14,400 (API only) |

For the four vLLM names, `null`, an empty text and `none` all mean that the
option is not set. If an older controller prepared a recipe with `none` as
`tokenizer_mode` or `moe_backend`, its profile never becomes ready: prepare the
recipe again.

Enable `trust_remote_code` only after reviewing the repository's code: vLLM
then runs that code on every node.

vLLM uses prefix caching unless it is told not to, so
`"enable_prefix_caching": false` starts it with `--no-enable-prefix-caching`. A
recipe that an older controller prepared with `false` still uses prefix caching:
prepare it again to turn it off.

`parallelism` decides how the selected nodes share the model:

- `tensor` (default): the nodes form one tensor-parallel group of the node
  count. When `config.json` names the attention heads, the node count must
  divide them, and must divide or be a multiple of the KV heads; for example,
  a model with 64 heads cannot run on six nodes. vLLM would refuse such a
  split only at load, after the serving model was stopped.
- `expert`: one data-parallel and expert-parallel rank per node, for
  mixture-of-experts models. Attention and other non-expert weights are
  replicated on every node and the routed experts are split across them. It
  needs at least two nodes, and the routed experts named in `config.json`
  (the first of `num_experts`, `moe_num_experts`, `n_routed_experts` and
  `num_local_experts`, as vLLM reads them) must divide by the node count; for
  example, 384 experts on six nodes gives 64 per node. vLLM would accept an
  uneven split, but every step would then wait for the rank holding the most
  experts. `max_num_seqs` and `max_num_batched_tokens` apply to each rank.

The `b12x` and `flashinfer_b12x` MoE backends reject expert parallelism, so
an expert-parallel draft must use another backend, such as `marlin`.

`engram_disk_offload` passes `--engram-config.disk_offload true`, which vLLM
expands to `--engram-config '{"disk_offload": true}'`: each rank maps its
Engram tables from the checkpoint on its own NVMe instead of holding them in
memory. It needs a model whose `config.json` lists `engram_layer_ids`, and a
local image that declares the `engram-disk-offload` feature; official
releases do not accept it.

A draft that breaks these rules is refused when it is saved
(`invalid_placement`; `invalid_setting` for an expert-parallel draft of a
model without routed experts or with a b12x backend, or for Engram offload on
a model without Engram layers; `runtime_feature_missing` for Engram offload on
a runtime that does not declare it).

### Local images

A local image is a vLLM image the operator builds from a reviewed Dockerfile
on top of an official release, for example to carry an upstream pull request
that is not released yet. Only the operator can add one, by editing
`config/local-images.json` in the controller home (see
[Configuration](CONFIGURATION.md#local-images)); the UI and the API can only
select an entry by its id.

Each entry pins the base image by its arm64 digest, its release tag, and every
file of its build context by SHA-256. The draft stores the entry's id, its
release tag and base image, and a build hash over the base image, the
Dockerfile name and the pinned hashes. The image is tagged
`dgx-spark-controller/vllm-local:<id>-<build hash[:16]>`, so a changed entry
is a different image. Saving a draft and starting its prepare both re-read
the entry and verify every file; a file whose hash changed fails with
`local_image_changed`, and an entry that changed since the draft was saved
fails the same way until you save the draft again.

**Save recipe** stores the draft as `<data dir>/recipes/r-<id>.json`. Editing a
prepared draft resets it to `draft`; **Edit as new** copies it. Deleting a
draft that never produced a profile removes only that file; see
[Delete](#5-delete) for prepared recipes.

## 3. Prepare

**Prepare** starts a durable `prepare` operation; follow it on the Operations
page. It runs on its own worker, so a long download never blocks loading or
unloading the current model, and it never starts, stops or adopts a model
process.

Before it changes anything on a node, the controller checks that lingering
is enabled for the node user on every selected node
(`loginctl show-user "$(id -un)" -p Linger --value` must print `yes`). Without
lingering, the user's `systemd` manager, and with it the prepare unit, stops
when the controller's SSH session ends. A node without lingering fails the
prepare with `linger_required`; the remediation names the node and the exact
command, for example `sudo loginctl enable-linger spark`. The setup wizard
already warns about this.

On each selected node the controller then:

1. Creates `~/.local/share/dgx-spark-controller/recipes/<profile-id>/` (mode
   `0700`) and installs `prepare.sh`, a `prepare-<id>.env` data file and the
   expected weight-file list, verifying each file's SHA-256 after transfer.
2. For a local image only: runs `docker pull` on the base digest and
   `docker build` on the head, with exactly the pinned files streamed over
   SSH as the build context (skipped when the tag already exists, event
   `local_image_building`), then streams `docker save` from the head into
   `docker load` on each worker that does not already hold the same image
   content (event `local_image_copying`). The content is the image's layer
   diff IDs, environment and user, which unlike the image ID do not depend on
   the Docker image store. A worker whose copy differs fails the prepare with
   `prepare_mismatch`. Cancelling closes the
   SSH sessions at once; a build the head's Docker already started may still
   finish there, and the next prepare reuses it once it has finished.
3. Starts `prepare.sh` in a transient `systemd --user` unit
   `dgx-prepare-<id>.service`, so it survives the SSH session.

`prepare.sh` then:

1. Parses its environment file as data (allowlisted keys and characters).
2. Skips the download if every expected weight file already has the expected
   size. Otherwise it requires free space of the weight size plus 5% plus
   2 GiB in the model root.
3. Runs `docker pull` on the digest-pinned image (for a local image, checks
   that it is present instead) and records its local image ID. It reads the vLLM version from the installed package metadata in a
   short container without GPU access, network, or more than 1 GiB of memory,
   and checks that `/usr/local/bin/vllm` exists. The `vllm` CLI itself is not
   run: recent releases detect the GPU while building their argument parser,
   and prepare never claims the GPU, so it cannot disturb a model that is
   still serving.
4. For a tensor-parallel placement of more than one node, checks that the
   release's engine arguments include `--nnodes`; for an expert-parallel
   placement, that they include `--all2all-backend`; with `moe_backend`,
   that they include `--moe-backend`; with `engram_disk_offload`, that the
   image's Engram configuration has `disk_offload`. It fails otherwise.
5. Downloads the pinned revision with `huggingface_hub.snapshot_download`
   inside the pinned image (capped at 4 GiB of memory), as the node user, into
   `<model root>/<org>--<name>-<commit[:8]>`. The node's token file is mounted
   read-only when present.
6. Verifies every weight file's size and records the SHA-256 of
   `model.safetensors.index.json` (or `config.json`).

The controller polls every node about every 5 seconds and journals progress
when a node's step changes and at least every 15 seconds. Each progress event
carries `progress_by_node`: the step (`checking`, `pulling`, `inspecting`,
`downloading`, `verifying`, `done`), the state, the bytes in the model
directory and the expected weight size. The recipe card shows one progress bar
per node while the recipe is preparing, and the operation resource exposes the
latest values (see [API](API.md#recipe-routes)). It requires all nodes to
report the same vLLM version and manifest hash. Local image IDs may differ between the head and the
workers: the containerd image store reports the manifest digest and the classic
`overlay2` store the config digest for the same pinned pull, so the head and
the workers are pinned separately. All workers must agree. This holds for a
local image too, whose content prepare already compared. It then installs the pinned `start.sh`,
`stop.sh`, the rendered `recipe.env` and a recipe-revision file next to the
prepare files, writes the generated profile to `<data dir>/profiles/`, and
marks the draft `prepared`. The controller reloads its profile registry as soon
as no lifecycle operation is running.

Each successful prepare registers a new profile ID,
`g-<alias>-<6 hex characters>`, so a deployment that is still serving keeps
the exact contract it was started with. See
[ADR-0005](adr/0005-generated-recipes.md).

**Cancel** a running prepare from the Operations page
(`POST /api/v1/operations/{id}/cancel`). The controller stops the prepare
units and any download container on every node. Once the controller has seen
every node finish, the prepare still registers its profile and succeeds; delete
the recipe if you do not want it. If the controller restarts right after the
request, the request is forgotten and the prepare goes on: cancel it again. A
prepare fails after 6 hours, or when a node stops reporting progress for six
consecutive polls, for example because SSH or the node user's systemd does not
answer.

After a failed or cancelled prepare, once its units have stopped and no
profile was registered from it, the controller removes exactly that prepare's
directory, `~/.local/share/dgx-spark-controller/recipes/<profile-id>/`, on
every node it installed files on (event `prepare_directory_removed`). If a
node is unreachable or the unit still runs, the directory is kept, the
event `prepare_cleanup_incomplete` names the node, and the recipe reports
`node_files_left`; deleting the recipe removes that directory later.
Stopping a prepare removes its download container, because the download ignores
the stop signal, and waits up to 30 seconds until the unit and the container are
gone. Downloaded weights and the
pulled image are kept on purpose: the next prepare resumes the download, and
recipes of the same model revision and release share them. To free that
space, delete the recipe with **Also remove weights and image**
(see [Delete](#5-delete)).

### Controller restarts

Quitting or restarting the controller never stops a prepare: the units keep
downloading on the nodes and the operation stays `running`. On the next
start the controller reattaches:

- A **running** prepare is probed on every node. If every unit is still
  running or has already succeeded, the controller resumes polling and
  finishes normally, registering the profile on success (event
  `prepare_reattached`). If a node reports failure, or its unit is gone
  without a result, the prepare fails as usual and its directory is removed
  (`prepare_interrupted` when the unit vanished). Only when a node's state
  cannot be read (SSH fails, the node is no longer configured) does the
  operation end `needs-attention` with `prepare_interrupted`; its files and
  any unit are then left untouched, and preparing again resumes the download.
- A **queued** prepare never reached a node. It is cancelled
  (`queued_operation_interrupted`), like queued lifecycle operations, and the
  draft returns to `draft`. Prepare it again when you want it.

## 4. Load

A prepared draft shows **Load…**, which opens the load dialog for its profile.
Loading is the ordinary lifecycle operation described in
[Operations](OPERATIONS.md): if another deployment owns the selected nodes, you
confirm that it will be stopped first. A deployment that also uses other nodes
is stopped on all of them, and the dialog names those nodes too.

After the readiness checks pass, the load sends one chat completion (`Reply
with OK.`, at most 16 tokens, 120-second timeout) to the served alias from the
head node. The load succeeds only if it returns HTTP 200, a `stop` or `length`
finish reason and at least one completion token; a reasoning model that spends
all 16 tokens thinking still passes. Otherwise it fails with
`completion_canary_failed` and is rolled back. Profiles prepared before this
canary existed keep running without it.

Each rank runs as a Docker container named `dgxc-<profile-id>` with host
networking, `--ipc host`, `--gpus all`, the model root mounted read-only at
`/models`, and the Docker volume `dgx-spark-controller-cache` at
`/root/.cache`. The command is `vllm serve /models/<model dir>` with the saved
settings. With several tensor-parallel nodes, the ranks use vLLM's
multiprocessing backend (`--nnodes`, `--node-rank`, `--master-addr`, master
port 29501, workers `--headless`). Expert-parallel ranks run
`--tensor-parallel-size 1 --enable-expert-parallel --data-parallel-size <nodes>
--data-parallel-size-local 1` with the head's address as
`--data-parallel-address`, RPC port 29501 and
`--all2all-backend allgather_reducescatter`; the other ranks add
`--data-parallel-start-rank <rank> --headless`. `tokenizer_mode`, `moe_backend`
and `engram_disk_offload` add `--tokenizer-mode`, `--moe-backend` and
`--engram-config.disk_offload true`. Collective traffic is bound to
the interface that owns the rank's cluster address. The controller prefers a /24 shared by a head cluster
address and a cluster address on every worker, and otherwise uses management
addresses. `/dev/infiniband` is passed through when present.

The endpoint is `http://<head management address>:<port>` with the
OpenAI-compatible routes under `/v1`. `/v1/models` lists exactly the served
model name.

## 5. Delete

**Delete** on a recipe card asks for confirmation and says what it removes.

- A draft that never produced a profile and left no node files is deleted
  locally (`DELETE /api/v1/recipes/{id}`); nothing on the nodes changes.
- A prepared recipe, or any recipe with **Also remove weights and image**
  checked, is deleted by a journaled `delete-recipe` operation
  (`POST /api/v1/recipes/{id}/delete`). The plain `DELETE` route refuses a
  recipe that has generated profiles, or whose earlier prepare left node
  files, with `409 recipe_prepared`, so neither can be orphaned.

Both are refused with `400 invalid_recipe` while the file of one of the
recipe's own profiles cannot be read, or the folder `<data dir>/profiles/` is
missing or cannot be listed: the delete would leave the profile and its recipe
directories behind. Repair or remove the file, or restore the folder, then
delete again.

If the profile file is gone, the recipe directories are still on the nodes. The
recipe then reports `node_files_left`, and only the journaled delete accepts it.
As after a failed prepare, that delete needs every node with such a directory to
be reachable, or no longer configured.

The request is refused with `409 profile_in_use` while any deployment of one
of the recipe's profiles is not `stopped`, even if the profile file is gone, or
while a load, unload or recovery for one of them is queued or running. Unload
first. The operation runs on the recipe worker, after any prepare that is already
running, and never starts or stops a model. It holds the node leases of the affected nodes
while it removes files, so a lifecycle operation cannot start a profile that
is being deleted. Every removal step is idempotent; a failed or interrupted
delete can simply be run again.

It always removes, for every generated profile of the recipe (each prepare
registers one):

1. The profile's recipe directory on each of its nodes. A node refuses while
   the profile's container (`dgxc-<profile-id>`) runs or its prepare unit
   exists. A container that no longer runs, such as one that crashed before
   another model was loaded, is removed first, together with the unit that
   started it. A node that is no longer configured is skipped. Once
   the last recipe directory on a node is gone, the empty
   `~/.local/share/dgx-spark-controller/recipes/` and its parent go too.
2. The generated profile file in `<data dir>/profiles/`, only after every
   directory is gone, followed by a profile registry reload. If a directory
   cannot be removed, the profile stays registered, the operation fails with
   `recipe_delete_incomplete`, and the recipe returns to its previous state.
3. The draft file, once every profile is gone.

With **Also remove weights and image** (`{"remove_artifacts": true}`), the
delete is refused with `invalid_recipe` while the file of a recipe
(`<data dir>/recipes/`), of a generated profile (`<data dir>/profiles/`) or of
a reviewed profile (`<config dir>/profiles/`) cannot be read, because it may
need the same weights. A folder that is missing or cannot be listed counts as
unreadable too. The message names the file or the folder: repair or remove the
file, restore the folder, or delete the recipe without this option. The delete
reads these files from disk, so a profile that you added or edited since the
last reload counts too.

A deployment that is not stopped keeps what it was started with, even if its
profile file was edited or removed since. If its record does not name the
weights, the delete is refused as well: unload the deployment first.

Otherwise the delete also removes, on each node:

- The model directory `<model root>/<org>--<name>-<commit[:8]>` of the
  recipe's profiles and of the draft itself (a failed prepare may have
  downloaded part of it), unless another profile, another prepared or
  preparing recipe, or a deployment on that node references the same directory.
  The node refuses while any prepare unit or download container runs, while a
  running container's command names the directory, or while a path that one of
  them needs leads into it through a symlink (`in-use`).
- The pinned image `vllm/vllm-openai@sha256:<digest>`, unless another profile,
  prepared or preparing recipe or deployment on that node uses the same
  reference, or any container (running or stopped) was created from it.
- The `dgx-spark-controller-cache` Docker volume, when no generated profile is
  left on that node and no container uses the volume.

If such a file breaks or such a folder goes missing only while the delete runs,
the weights, the images and the cache volume are kept (`refused`), and an event
names the file or the folder. To remove them afterwards, create the recipe again
and delete it with the option.

A local image is never removed: for a local-image recipe the option removes
only the base image reference. Remove the built image with
`docker image rm dgx-spark-controller/vllm-local:<tag>` on each node once no
profile uses it.

The operation's `result.artifacts` lists each node's `weights`, `image` and
`cache-volume` outcome: `removed`, `absent`, `in-use`, `refused` or `failed`.
The exact boundaries of what a node may remove are in
[Security](SECURITY.md#deleting-recipes).

## Example: DeepSeek V4.1 Flash on six Sparks

DeepSeek V4.1 Flash has 384 routed experts and Engram layers, and its
checkpoint is 510 GB in 48 shards; every node needs the full checkpoint on its
own NVMe. One expert-parallel rank per node splits the experts 64 per node.
The Engram tables stay on disk, which official releases do not support, so
the recipe uses a local image built from a reviewed patch. Of the 510 GB,
296 GB are routed experts and 203 GB Engram tables, so each rank holds about
57 GiB of weights; with resident Engram tables it would need about 246 GiB.
Attention (sparse MLA with an FP8 KV cache) and the linear kernels need no
flags; vLLM picks them on GB10.

The operator adds the local image to `config/local-images.json`, with the
build context below the controller home and the real hashes from
`shasum -a 256`:

```json
{
  "schema_version": 1,
  "images": [
    {
      "id": "vllm-v0.35.0-engram-disk",
      "display_name": "vLLM v0.35.0 with Engram disk offload",
      "release_tag": "v0.35.0",
      "base_image": "vllm/vllm-openai@sha256:<arm64 digest of v0.35.0>",
      "context": "deploy/deepseek-v4.1-flash",
      "dockerfile": "runtime/Dockerfile.overlay",
      "files": {
        "runtime/Dockerfile.overlay": "<sha256>",
        "patches/0001-engram-disk-offload.patch": "<sha256>"
      },
      "features": ["engram-disk-offload"]
    }
  ]
}
```

Then this draft (`POST /api/v1/recipes`) names six configured nodes:

```json
{
  "model_link": "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash",
  "local_image": "vllm-v0.35.0-engram-disk",
  "node_ids": ["spark-1", "spark-2", "spark-3", "spark-4", "spark-5", "spark-6"],
  "head_node_id": "spark-1",
  "settings": {
    "parallelism": "expert",
    "tokenizer_mode": "deepseek_v41",
    "tool_call_parser": "deepseek_v41",
    "reasoning_parser": "deepseek_v41",
    "moe_backend": "marlin",
    "engram_disk_offload": true,
    "enable_prefix_caching": true
  }
}
```

Each rank runs `vllm serve /models/deepseek-ai--DeepSeek-V4.1-Flash-<commit[:8]>`
with `--tensor-parallel-size 1`, the saved limits, `--enable-prefix-caching`,
`--enable-auto-tool-choice --tool-call-parser deepseek_v41
--reasoning-parser deepseek_v41 --tokenizer-mode deepseek_v41
--moe-backend marlin --engram-config.disk_offload true
--enable-expert-parallel --data-parallel-size 6 --data-parallel-size-local 1
--data-parallel-address <head cluster address> --data-parallel-rpc-port 29501
--all2all-backend allgather_reducescatter`; rank 3, for example, adds
`--data-parallel-start-rank 3 --headless`.

## Limits

- **Release images or pinned local images.** Nightly and source-built images
  cannot be generated, and a patched image only as an operator-pinned
  [local image](#local-images); use a hand-reviewed profile otherwise
  (see [Model profiles](MODEL_PROFILES.md)).
- **Local images are built and copied before the prepare units start.** A
  controller restart in that phase fails the prepare
  with `prepare_interrupted`, and preparing again reuses what was built and
  copied.
- **Safetensors only.** GGUF and `pytorch_model*.bin` repositories are rejected
  with `unsupported_weight_format`. A `config.json` stored in Git LFS cannot be
  read (`host_not_allowed`), because the catalog reads JSON documents only
  from `huggingface.co`; it contacts the Hub's CDN only for the first bytes
  of each shard.
- **Not qualified on GB10.** Official vLLM images are built and tested upstream
  for other targets and have not been qualified on GB10 (`sm_121`). Generated
  profiles are therefore marked `origin: generated` and `qualified: false` and
  carry the `generated-recipe-unqualified` invariant. A successful load proves
  readiness and one completion for that load only.
- **Multi-node needs `--nnodes`.** Releases whose `vllm serve` lacks
  `--nnodes` fail during prepare for tensor-parallel placements with more than
  one node, and releases without `--all2all-backend` fail for expert-parallel
  placements. Images without `--moe-backend` or the Engram `disk_offload`
  option fail when the draft uses those settings. That check proves the
  option exists, not that the image accepts it for the model; that is what
  a local image's `engram-disk-offload` feature declares.
- **Expert parallelism uses `allgather_reducescatter` only.** GB10 has no
  GPUDirect RDMA, so the DeepEP and Mooncake all-to-all backends cannot run.
- **Same user and model root.** Multi-node placements need the same home
  directory and first model root on every node.
- **Cleanup is explicit.** A failed prepare removes only its own directory.
  Weights, images and generated profiles stay until you delete the recipe.
  Profiles whose draft was deleted before this flow existed have no recipe
  card; remove such a file from `<data dir>/profiles/` only when no
  deployment uses it.
