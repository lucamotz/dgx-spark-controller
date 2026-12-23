# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Which weights and images a recipe delete may remove, and what still needs them.

Weights and images are shared by every recipe of the same model revision and
release, so a delete removes them only once nothing else on the node refers to
them.
"""

from __future__ import annotations

import posixpath
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from controller.domain import ModelProfile, NodeConfig
from controller.operations import DeploymentRecord
from controller.recipes.generated import GeneratedProfile
from controller.recipes.removal_scripts import require_model_target
from controller.recipes.render import model_dir_for, model_dir_name, model_path_for
from controller.recipes.spec import IMAGE_REFERENCE_RE, RecipeDraft


@dataclass(frozen=True)
class ArtifactReference:
    """Weights and images that a remaining profile or draft needs."""

    node_ids: frozenset[str] | None  # None: any node
    paths: frozenset[str]
    images: frozenset[str]

    def needs_model(self, node_id: str, model_path: str) -> bool:
        """Whether a path names something in ``model_path``, however it is spelled.

        Only the node can tell whether a path leads there through a symlink.
        """
        return self.covers(node_id) and any(
            path == model_path or path.startswith(f"{model_path}/")
            for path in map(_normalized, self.paths)
        )

    def needs_image(self, node_id: str, image: str) -> bool:
        return self.covers(node_id) and image in self.images

    def covers(self, node_id: str) -> bool:
        return self.node_ids is None or node_id in self.node_ids


def _normalized(path: str) -> str:
    """An absolute path without empty, ``.`` and ``..`` parts."""
    return posixpath.normpath("/" + path.lstrip("/"))


@dataclass
class ArtifactCandidates:
    """Weights and images a delete may remove, per configured node."""

    models: dict[str, set[tuple[str, str]]] = field(default_factory=dict)
    images: dict[str, set[str]] = field(default_factory=dict)
    outside: set[str] = field(default_factory=set)

    def add(
        self,
        node_id: str,
        node: NodeConfig | None,
        model_root: str,
        model_dir: str,
        image: str,
    ) -> None:
        """Accept weights only below a model root configured for that node."""
        if node is None:
            return
        root = model_root.rstrip("/")
        try:
            require_model_target(root, model_dir)
        except ValueError:
            self.outside.add(node_id)
            return
        if root not in {item.rstrip("/") for item in node.model_roots}:
            self.outside.add(node_id)
            return
        self.models.setdefault(node_id, set()).add((root, model_dir))
        if IMAGE_REFERENCE_RE.fullmatch(image):
            self.images.setdefault(node_id, set()).add(image)


def artifact_candidates(
    nodes: Mapping[str, NodeConfig],
    draft: RecipeDraft,
    deleted: Iterable[GeneratedProfile],
) -> ArtifactCandidates:
    """Weights and images of the deleted profiles and of the draft itself.

    The draft counts because a failed prepare may have downloaded its weights.
    """
    candidates = ArtifactCandidates()
    for generated in deleted:
        profile = generated.profile
        try:
            model_dir = model_dir_name(
                profile.provenance.get("hf_repo", ""),
                profile.provenance.get("hf_revision", ""),
            )
        except ValueError:
            model_dir = ""
        config_path = profile.artifact.primary_path
        model_root = config_path.removesuffix(f"/{model_dir}/config.json")
        for node_id in generated.node_ids:
            if not model_dir or model_root == config_path:
                candidates.outside.add(node_id)
            else:
                candidates.add(
                    node_id,
                    nodes.get(node_id),
                    model_root,
                    model_dir,
                    profile.runner.image_digest or "",
                )
    for node_id in draft.placement.node_ids:
        node = nodes.get(node_id)
        if node is not None and node.model_roots:
            candidates.add(
                node_id,
                node,
                node.model_roots[0],
                model_dir_for(draft),
                draft.runtime.reference,
            )
    return candidates


def artifact_references(
    nodes: Mapping[str, NodeConfig],
    profiles: Iterable[ModelProfile],
    drafts: Iterable[RecipeDraft],
) -> list[ArtifactReference]:
    """What ``profiles`` and the prepared or preparing ``drafts`` need."""
    references = []
    for profile in profiles:
        artifact = profile.artifact
        image = profile.runner.image_digest
        references.append(
            ArtifactReference(
                node_ids=frozenset(profile.node_selector.allowed_node_ids) or None,
                paths=frozenset((artifact.primary_path, *artifact.required_files)),
                images=frozenset({image} if image else ()),
            )
        )
    for draft in drafts:
        if draft.status not in {"prepared", "preparing"}:
            continue
        node_ids = draft.placement.node_ids
        references.append(
            ArtifactReference(
                node_ids=frozenset(node_ids),
                paths=frozenset(
                    model_path_for(nodes[node_id].model_roots[0], draft)
                    for node_id in node_ids
                    if node_id in nodes and nodes[node_id].model_roots
                ),
                images=frozenset({draft.runtime.reference}),
            )
        )
    return references


def deployment_reference(deployment: DeploymentRecord) -> ArtifactReference | None:
    """What ``deployment`` was started with, or ``None`` if its record lacks it.

    Its profile file may name something else by now, or be gone.
    """
    try:
        profile = deployment.spec["profile"]
        paths = profile["artifact"]["required_files"]
        image = profile["runner"]["image_digest"]
    except (KeyError, TypeError):
        return None
    if not isinstance(paths, list) or not paths:
        return None
    return ArtifactReference(
        node_ids=frozenset(deployment.node_ids) or None,
        paths=frozenset(paths),
        images=frozenset({image} if image else ()),
    )
