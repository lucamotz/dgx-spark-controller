# Troubleshooting

Start with read-only checks. The error code and operation ID are the starting
point; the Operations page shows each operation's redacted events and per-node
logs. Do not retry a destructive operation with a hand-written command.

Where to look:

- The service log, `controller-app.log` in the log directory (see
  [Configuration](CONFIGURATION.md#file-locations)) when started by the
  launcher, or `journalctl --user -u dgx-spark-controller.service` for the
  Linux user service.
- `GET /api/v1/setup` for `config_error` and `reload_pending`.
- On a node, as the SSH user: `systemctl --user list-units 'dgx-*'` and
  `journalctl --user -u <unit>`.

Paths are shown as `[redacted path]` in the UI. A text that looks like a shell
command is shown only as `Remote command detail redacted.`: it contains `;`,
`$(` or an option such as `--all`, or starts with `ssh`, `bash`, `sh`,
`systemctl`, `systemd-run`, `journalctl` or `curl`. The one exception is the
sentence `stop.sh` prints when it refuses to stop a container of another
deployment: it is shown with a comma in place of its semicolon. For a start or a
prepare, the detail is on the node, in the unit journal or the prepare status
file. `stop.sh` and the checks run directly over SSH, and the node keeps no copy
of what they print.

## Setup

| Symptom or code | Cause | Fix |
| --- | --- | --- |
| `409 setup_required` | no `nodes.json`, or it failed validation | run Setup; if `setup.config_error` is set, fix the file it names; the next request loads it |
| Setup is empty after an update | the launcher runs with a relative `DGX_CONTROLLER_HOME` | [use the old directory's absolute path](#setup-is-empty-after-an-update) |
| "Another controller uses the data folder" at the start | a service with the same data directory runs on another port, for example the Linux user service; or a controller that was force quit is still finishing an operation | after a force quit, wait and start again; otherwise use that one, stop it, or set another `DGX_CONTROLLER_HOME` |
| `reload_pending` stays true | an operation other than a recipe's is still running, or the configuration could not be loaded (`setup.config_error` says why) | wait; the reload happens when the operation finishes, and a failed one is tried again with every request |
| `scan_target_not_private`, `scan_target_too_large` | target outside the private ranges or larger than a /22 | enter the node's /24, or add the host by address |
| scan finds nothing | different subnet, SSH not listening, a firewall, or a VPN interface | add the host by address or name; check `ssh <user>@<host>` from a terminal |
| `host_key_scan_failed` | node off, SSH not on that port, or `ssh-keyscan` missing | check reachability and the OpenSSH client |
| `host_key_untrusted` | the host key has not been confirmed | fetch and trust the fingerprint in Setup |
| `host_key_changed`, `host_key_mismatch` | the node's host key changed (reinstall, or something in between) | see [Host key changed](#host-key-changed) |
| `auth_failed` | the key is not authorized on the node | run the shown `ssh-copy-id` command in your terminal |
| `ssh_key_permissions` | the private key is readable by others | `chmod 600 <key>` |
| identify hangs or fails with a passphrase key | `BatchMode=yes` cannot prompt | use a key without a passphrase or load it into `ssh-agent` |
| `node_not_identified` | identification is older than 30 minutes or the controller restarted | identify the node again, then save |

### Setup is empty after an update

This happens when you start the launcher with a relative
`DGX_CONTROLLER_HOME`, for example `DGX_CONTROLLER_HOME=home`. Older versions
kept only the log in the directory you started it in. The nodes, profiles and
the journal were in the same relative directory below the checkout, or below
`site-packages` for an installed package. The value now counts from the
directory you start the launcher in.

Your files are still there, and you need not move anything. Print the old
directory with the Python that runs the controller; replace `home` with your
value:

```bash
.venv/bin/python -c "import controller, pathlib; print(pathlib.Path(controller.__file__).parents[1] / 'home')"
```

Set `DGX_CONTROLLER_HOME` to that absolute path and start the launcher again.

### Identify warnings

- **Docker is not usable by this user.** Until it is, a node that a vLLM
  profile uses stays `offline`, because the controller cannot see its
  containers. The same holds while the Docker daemon is stopped. A node that
  only runs llama.cpp works in both cases. Add the user to the `docker` group,
  then start a new login session:

    ```bash
    sudo usermod -aG docker <user>
    ```

- **Neither the NVIDIA runtime nor an NVIDIA CDI device.** Install or repair
  the NVIDIA Container Toolkit so `docker info` lists the `nvidia` runtime or
  an `nvidia.com/gpu` device under **Discovered Devices** (CDI). Either one is
  enough for `--gpus all`.
- **systemd lingering is off.** Units the controller starts would stop when
  the SSH session ends:

    ```bash
    sudo loginctl enable-linger <user>
    ```

- **The systemd user manager is not available over SSH.** Usually fixed by
  enabling lingering; check with `systemctl --user is-system-running` in an
  SSH session.
- **Does not look like a DGX Spark.** The host lacks a GB10 GPU on aarch64.
  Continue only if you know it is compatible.

### Host key changed

A changed host key is expected after reinstalling a node and suspicious
otherwise. Setup flags a presented key that differs from your
`~/.ssh/known_hosts` in red. Confirm the new fingerprint on the node's
console:

```bash
ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
```

Then remove the stale entries and trust the key again in Setup. For a
non-default port use `'[host]:port'`:

```bash
ssh-keygen -R <host> -f "<config dir>/known_hosts"
ssh-keygen -R <host>        # only if ~/.ssh/known_hosts has the old key
```

## Recipes and prepare

| Symptom or code | Cause | Fix |
| --- | --- | --- |
| `model_gated` | the repository requires accepted terms | accept them on huggingface.co, set `HF_TOKEN` for the controller, run `hf auth login` on every node |
| `model_not_found` | wrong link, or a private repository without a token | check the link; set `HF_TOKEN` |
| `unsupported_weight_format` | GGUF or `.bin` only | choose a safetensors repository |
| `host_not_allowed` | `config.json` is stored in Git LFS | not supported; choose another repository |
| `upstream_rate_limited` | GitHub API limit | wait, or set `GITHUB_TOKEN` |
| `runtime_image_unavailable` | no `linux/arm64` image for that release or CUDA variant | choose another release or variant |
| `invalid_setting` with a b12x MoE backend | b12x and flashinfer_b12x reject expert parallelism | choose another `moe_backend`, such as `marlin` |
| `runtime_feature_missing` | Engram disk offload on an official release, or a local image without `engram-disk-offload` in its `features` | choose a local image that declares it |
| `local_image_unknown`, `local_images_invalid` | the id is not in `local-images.json`, or the file is malformed | fix `local-images.json` in the controller's config directory |
| `local_image_invalid` | a pinned file is missing, outside its context, or larger than 1 MiB; the context is outside the controller home; or the Dockerfile builds from another base | fix the entry or its build context |
| `local_image_changed` | a pinned file changed, or the entry changed after the draft was saved | review the change and pin the new hash; then select the local image again and save the draft |
| `port_not_allowed`, `model_root_mismatch` | the placement does not fit `nodes.json` | pick a port inside every node's range; use the same first model root |
| `home_directory_mismatch` | nodes use different users or home directories | use the same user name on every node |
| `recipe_busy` | the draft is being prepared | wait or cancel the prepare |
| `prepare_failed`: not enough free disk space | weights + 5% + 2 GiB do not fit | free space in the model root |
| `prepare_failed`: runtime image pull failed | no registry access, or Docker not usable | check `docker pull` on the node |
| `prepare_failed`: this vLLM release does not support multi-node serving | the release's `vllm serve` lacks `--nnodes` | choose a newer release, or one node |
| `prepare_failed`: this vLLM release does not support expert parallelism | the release's `vllm serve` lacks `--all2all-backend` | choose a newer release, or tensor parallelism |
| `prepare_failed`: this vLLM release has no moe-backend option | the image's `vllm serve` lacks `--moe-backend` | choose a newer release, or clear the setting |
| `prepare_failed`: this vLLM image has no Engram disk_offload option | the local image's vLLM lacks the Engram `disk_offload` option, so its `engram-disk-offload` feature is wrong | fix the image's patch, or remove the feature from its entry |
| `prepare_failed`: local runtime image is missing | the local image disappeared from a node after it was built or copied | prepare again; it is built or copied again |
| `image_build_failed` | the local image did not build on the head: base pull, a Dockerfile step, or Docker | copy the pinned build context to the head and run `docker build --file <dockerfile> .` there to see its output |
| `image_copy_failed` | `docker save` on the head or `docker load` on a worker failed, or SSH dropped | check disk space and Docker on both nodes, then prepare again |
| `prepare_failed`: weight download failed | gated model without a token on that node, or network | run `hf auth login` on that node; prepare again |
| `prepare_failed`: weight file size mismatch | incomplete or changed download | prepare again; it resumes |
| `linger_required` | lingering is off for the node user, so the prepare unit would stop with the SSH session | run the `sudo loginctl enable-linger <user>` command from the remediation on that node, then prepare again |
| `prepare_unobservable` | the prepare unit stopped reporting: SSH, lingering, or the unit died | check SSH and lingering, then prepare again |
| `prepare_timeout` | longer than 6 hours | prepare again; complete files are reused |
| `prepare_mismatch` | nodes pulled different images or hold different weights; for a local image, a worker's copy differs from the head's, or workers use different image stores or hold copies made from heads with different stores | prepare again; use one image store on every worker, and for copies from different heads remove the local image from the workers (`docker image rm <tag>`) first |
| `profile_not_found` when loading a just-prepared recipe | the controller reloads profiles only when no lifecycle operation runs (`reload_pending`) | wait for the running operation to finish, then load |
| `prepare_interrupted` (`needs-attention`) | after a restart the controller could not read a node's prepare state | fix SSH to that node, then prepare again; the old unit may still be running and downloads resume |
| `prepare_interrupted` (`failed`) | after a restart a node's prepare unit was gone without a result | prepare again; complete downloads are reused |
| `prepare_cleanup_incomplete` event | a failed or cancelled prepare's recipe directory could not be removed on a node | prepare again, or **Delete** the recipe: the delete removes directories earlier prepares left |
| `recipe_prepared` | `DELETE` on a recipe with generated profiles, or one an earlier prepare left node files for | use **Delete** on the recipe card, which runs the journaled delete |
| `profile_in_use` | a deployment of the recipe's profile is loaded, or a lifecycle operation for it is queued or running | unload it and wait for the operation, then delete again |
| `recipe_delete_incomplete` | a node refused or could not remove a profile's directory (see the `profile_kept` event) | fix the cause (unreachable node, running container, `systemctl --user` that does not answer), then delete again |
| `delete_interrupted` | the controller restarted during a delete | delete again; finished steps are skipped |

To inspect a prepare on a node (IDs are in the operation's events and the
profile ID):

```bash
systemctl --user status dgx-prepare-<prepare-id>.service
journalctl --user -u dgx-prepare-<prepare-id>.service
cat ~/.local/share/dgx-spark-controller/recipes/<profile-id>/prepare-<prepare-id>.status
systemctl --user stop dgx-prepare-<prepare-id>.service   # stop a leftover unit
```

## Loading and unloading

| Code | Likely cause | Safe checks | Recovery |
| --- | --- | --- | --- |
| `preflight_failed` (failed checks such as `script_hash`, `image_digest`, `manifest_hash`) | a pinned script, image or model file changed or is missing | compare the hash and files named in the events | restore the exact bytes, or prepare the recipe again |
| `preflight_failed` (failed check `port_free`) | a server that the controller did not start listens on the port of the vLLM profile | `ss -ltnp 'sport = :<port>'` on the head node | stop that server yourself, or give the profile another port, then load again |
| `cluster_start_failed`, `cluster_launcher_failed`, `cluster_container_exited` | a rank failed to start or exited | the operation's per-node logs (the rank container's log while it exists) and `journalctl --user -u dgx-cluster-<deployment-id>.service` on each node | fix the cause; rollback already removed the new ranks |
| `readiness_timeout` | still loading, crashed, or too slow | the per-node operation logs | raise `startup_timeout_s`, lower `max_model_len` or `gpu_memory_utilization`, or try eager mode, then prepare again |
| `readiness_timeout` with the endpoint healthy | another process serves the port under another alias | `curl http://<node>:<port>/v1/models` | stop that workload yourself; the controller will not |
| `completion_canary_failed` | the endpoint is healthy and serves the alias but could not complete one short request | the per-node operation logs and `result.completion_canary` (HTTP status, finish reason, token count, latency) | fix the runtime or raise `timeout_s` if the first request is slow; rollback already ran |
| `unmanaged_conflict`, `unmanaged_deployment` | a process the controller does not own uses the node, possibly a node outside the selection that the replaced deployment also uses | identify it on the node | stop it deliberately, then reconcile |
| `partial_cluster_conflict` | the replaced deployment also uses a node that another deployment now owns, or that is no longer configured | node observations and the journal's deployments | reconcile, then unload deliberately |
| `operation_locked` | another operation holds a lease on a requested node or on a node the switch must also stop | the operation list | wait for it to finish, then retry |
| `memory_release_unverified` | memory did not recover after stop | `free -g` on the node | wait and reconcile; do not start another large model |
| `operation_not_cancellable` | the operation already started | follow it to the end | reconcile afterwards if needed |
| `idempotency_conflict` | a key was reused for another request | none | use a new key |
| `rollback_incomplete`, `needs-attention` | the previous placement could not be restored or proven | node observations and events | reconcile, then recover or unload deliberately |

## Escalation rule

If a process is not a managed unit, if memory is ambiguous, or if a rollback
cannot be proven, stop mutating and investigate on the node. A healthy port or
a plausible log line is not enough evidence to continue.
