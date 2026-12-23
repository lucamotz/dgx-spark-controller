import {
  bindClicks,
  countLabel,
  emptyState,
  escapeHTML,
  formatBytes,
  isNodeOnline,
  selectOption,
  stateBadge,
  statusBadge,
  statusLabel,
  targetOption,
} from "./ui-core.js";

// "Qwen/Qwen3-8B @ b968826d on vLLM 0.31.0" for a recipe-generated profile.
export function profileProvenance(profile) {
  const { provenance } = profile;
  if (!provenance.hf_repo) return null;
  const revision = provenance.hf_revision ? ` @ ${provenance.hf_revision.slice(0, 8)}` : "";
  const runtime = provenance.vllm_version || provenance.vllm_release;
  return `${provenance.hf_repo}${revision}${runtime ? ` on vLLM ${runtime}` : ""}`;
}

export function profileDescription(profile) {
  return (profile.origin === "generated" && profileProvenance(profile)) || "An allowlisted launch recipe with an explicit readiness contract.";
}

// Several generated recipes can share one set of weights; what differs is the
// unified memory each one reserves (gpu_memory_utilization × smallest node).
export function profileMemoryFacts(profile) {
  const facts = [["Weights", formatBytes(profile.weightsBytes)]];
  if (profile.reservedMemoryBytes) {
    const share = profile.gpuMemoryUtilization ? ` · ${Math.round(profile.gpuMemoryUtilization * 100)}% of smallest node` : "";
    facts.push(["Reserved by recipe", `${formatBytes(profile.reservedMemoryBytes)}${share}`]);
  }
  return facts;
}

// Profiles that a ready deployment is currently serving.
export function loadedProfileIds(deployments) {
  return new Set(deployments.filter((deployment) => deployment.state === "ready").map((deployment) => deployment.profileId));
}

// Profiles that share weights share a model id, so each takes the model record
// listed for it, which holds the nodes it admits.
function profileModel(profile, models) {
  return models.find((item) => item.profile_id === profile.id);
}

function nodePresence(model, node) {
  return model.nodes.find((item) => item.id === node.id)?.state || (model.nodes.length ? "missing" : "unknown");
}

function hasReadyNode(model, nodes) {
  return nodes.some((node) => isNodeOnline(node) && nodePresence(model, node) !== "missing");
}

function modelCard(profile, model, nodes, loaded) {
  // A profile without node_ids may run on any node.
  const placed = profile.node_ids.length ? nodes.filter((node) => profile.node_ids.includes(node.id)) : nodes;
  const presence = placed.map((node) => {
    const state = nodePresence(model, node);
    return `<span class="presence-dot" data-state="${escapeHTML(state)}" title="${escapeHTML(node.name)}: ${escapeHTML(statusLabel(state))}">${escapeHTML(node.name)}</span>`;
  }).join("");
  const available = hasReadyNode(model, nodes);
  const facts = [
    ["Alias", profile.alias],
    ["Format", model.format],
    ["Quantization", model.quantization || "—"],
    ["Context", profile.context_length || "—"],
    ...profileMemoryFacts(profile),
    ["Mode", profile.mode],
  ];
  return `
    <article class="model-card">
      <div class="model-card-top">
        <div>
          <div class="model-type">${escapeHTML(profile.backend)} / ${escapeHTML(profile.mode)}</div>
          <h2>${escapeHTML(profile.name)}</h2>
        </div>
        <div class="model-card-badges">
          ${loaded ? statusBadge("Loaded", "success") : ""}
          ${stateBadge(profile.origin)}
        </div>
      </div>
      <p class="model-card-description">${escapeHTML(profileDescription(profile))}</p>
      <dl class="model-facts">
        ${facts.map(([label, value]) => `<div class="model-fact"><dt>${escapeHTML(label)}</dt><dd title="${escapeHTML(value)}">${escapeHTML(value)}</dd></div>`).join("")}
      </dl>
      <div class="presence-row">
        <span class="presence-label">Node presence</span>
        <span class="presence-dots">${presence || `<span class="presence-label">No nodes registered</span>`}</span>
      </div>
      <div class="model-card-footer">
        <button class="button button-primary" type="button" data-profile-load="${escapeHTML(profile.id)}" ${available ? "" : "disabled"} title="${available ? "Open the deployment review" : "No compatible node is currently observed"}">Load profile</button>
      </div>
    </article>`;
}

export function renderModelCatalog(root, state, filter, onLoad) {
  const { profiles, models, nodes } = state;
  const loaded = loadedProfileIds(state.deployments);
  const cards = profiles.map((profile) => ({ profile, model: profileModel(profile, models) })).filter(({ model }) => {
    if (filter === "ready") return hasReadyNode(model, nodes);
    if (filter === "needs-attention") return !hasReadyNode(model, nodes);
    return true;
  });
  const count = document.querySelector("#model-count");
  if (count) count.textContent = countLabel(cards.length, "profile");
  if (!cards.length) {
    root.innerHTML = emptyState("No matching profiles", "Profiles appear here when the controller has an allowlisted launch recipe to show.");
    return;
  }
  root.innerHTML = cards.map(({ profile, model }) => modelCard(profile, model, nodes, loaded.has(profile.id))).join("");
  bindClicks(root, "[data-profile-load]", ({ dataset }) => onLoad(dataset.profileLoad));
}

export function profileNodeCount(profile) {
  return profile ? profile.nodeCount : 1;
}

/* Online nodes the load dialog offers for a profile: its pinned placement,
 * else the nodes that hold its model. When neither yields an online node, every
 * online node is offered. */
export function compatibleTargetNodes(state, profileId) {
  const profile = state.profiles.find((item) => item.id === profileId);
  const online = state.nodes.filter(isNodeOnline);
  if (!profile) return online;
  const nodeIds = profile.node_ids.length
    ? profile.node_ids
    : profileModel(profile, state.models).nodes.map((node) => node.id);
  const compatible = online.filter((node) => nodeIds.includes(node.id));
  return compatible.length ? compatible : online;
}

export function conflictWarning(conflicts) {
  const names = conflicts.map(({ node }) => node.name);
  const outside = conflicts.filter((entry) => entry.outsideSelection).map(({ node }) => node.name);
  let extra = "";
  if (outside.length === 1) {
    extra = ` ${outside[0]} is not selected but runs part of the same deployment, which cannot keep running on only some of its nodes.`;
  } else if (outside.length) {
    extra = ` ${outside.join(", ")} are not selected but run part of the same deployment, which cannot keep running on only some of its nodes.`;
  }
  return `This will stop the active model on ${names.join(", ")}.${extra} I have reviewed the affected placement and want to continue.`;
}

export function deployFormMarkup({ profiles, profileId, profile, requiredCount, targets, targetNodeIds, conflicts, conflictConfirmed }) {
  const profileOptions = profiles.map((item) => selectOption(item.id, `${item.name} · ${item.mode}`, item.id === profileId)).join("");
  const targetOptions = targets.map((node) => targetOption(
    `<input type="checkbox" name="target-node" value="${escapeHTML(node.id)}" ${targetNodeIds.includes(node.id) ? "checked" : ""} />`,
    node.name,
    `${node.address} · ${statusLabel(node.state)}`,
  )).join("");
  return `
    <div class="field-group">
      <label class="field-label" for="deploy-profile-select">Model profile</label>
      <select class="select-input" id="deploy-profile-select" ${profiles.length ? "" : "disabled"}>
        ${profileOptions || "<option>No profiles available</option>"}
      </select>
      <p class="field-help">Only reviewed or recipe-generated profiles appear here. The browser cannot edit scripts, paths, flags, or SSH commands.</p>
    </div>
    <div class="field-group">
      <span class="field-label">Target placement</span>
      <p class="field-help">Select exactly ${countLabel(requiredCount, "compatible node")} for this profile.</p>
      <div class="target-list">
        ${targetOptions || emptyState("", "No compatible online nodes are currently observed.")}
      </div>
    </div>
    ${profile ? `<div class="impact-card"><h3>What will happen</h3><p>Preflight <strong>${escapeHTML(profile.name)}</strong>, verify files and runtime, stop conflicting managed deployments on every node they use after all gates pass, then wait for the expected endpoint alias before marking ready.</p></div>` : ""}
    ${conflicts.length ? `<label class="confirm-row"><input type="checkbox" id="confirm-conflict" ${conflictConfirmed ? "checked" : ""} /><span>${escapeHTML(conflictWarning(conflicts))}</span></label>` : ""}`;
}
