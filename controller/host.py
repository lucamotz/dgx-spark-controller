# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Process-level owner of the controller services.

Without a valid ``nodes.json`` the host runs in setup mode and serves only setup,
catalog and recipes. It rebuilds the lifecycle application when onboarding saves
nodes or a recipe registers a profile, but only while no lifecycle operation is
queued or running, and never repeats the startup reconciliation, which would
take an operation of this process for interrupted work.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from controller.app import ControllerApplication
from controller.config import ConfigError, load_nodes, load_profiles, nodes_file_exists
from controller.discovery.hostkeys import ssh_known_hosts_options
from controller.discovery.setup import (
    FakeDiscoveryBackend,
    RealDiscoveryBackend,
    SetupService,
)
from controller.domain import (
    DeploymentMode,
    ModelProfile,
    NodeConfig,
    profile_matches_node,
)
from controller.paths import AppPaths
from controller.persistence import OperationJournal
from controller.projection import shared_deployment_id
from controller.recipes.catalog_client import CatalogClient
from controller.recipes.fake import FakeRecipeNodeOps
from controller.recipes.local_images import LocalImageCatalog
from controller.recipes.nodeops import (
    RecipeNodeOps,
    SSHRecipeNodeOps,
)
from controller.recipes.service import RecipeService
from controller.recipes.store import RecipeStore
from controller.runners.systemd_user import ScriptUnitRecipe, SystemdUserRunner
from controller.transport.base import NodeTransport
from controller.transport.fake import FakeNode, FakeNodeTransport
from controller.transport.managed_ssh import (
    ClusterScriptRecipe,
    ManagedSSHNode,
    ManagedSSHTransport,
)
from controller.transport.ssh import SSHExecutor, SSHNode
from controller.updates.nodeops import (
    FakeUpdateNodeOps,
    SSHUpdateNodeOps,
    UpdateNodeOps,
)
from controller.updates.relay import UpdateRelay
from controller.updates.service import UpdateService
from controller.updates.settings import SettingsStore
from controller.watchdog import DeploymentWatchdog

logger = logging.getLogger(__name__)


class ServiceHost:
    """Owns the long-lived services and the current application."""

    def __init__(
        self,
        *,
        paths: AppPaths,
        mode: str,
        nodes_path: Path | None = None,
        profile_dirs: tuple[Path, ...] | None = None,
        database_path: Path | None = None,
        start_reconciliation: bool = True,
        catalog: CatalogClient | None = None,
        recipe_poll_interval_seconds: float = 5.0,
    ) -> None:
        if mode not in {"live", "fake"}:
            raise ValueError("mode must be either 'live' or 'fake'")
        self.paths = paths
        self.mode = mode
        self.nodes_path = nodes_path or paths.nodes_file
        self.profile_dirs = profile_dirs or (
            paths.profiles_dir,
            paths.generated_profiles_dir,
        )
        self.journal = OperationJournal(str(database_path or paths.database_path))
        self._mutex = threading.RLock()
        self._app: ControllerApplication | None = None
        self._node_ops: RecipeNodeOps | None = None
        self._update_ops: UpdateNodeOps | None = None
        self._config_error: dict[str, str] | None = None
        self._reload_pending = False
        # Work of an earlier controller, until an application has settled it. A new
        # journal has none, and the first save in Setup need not wait for the nodes.
        self._unsettled = start_reconciliation and bool(self.journal.list_operations())
        self._closed = False
        self.setup = SetupService(
            paths=paths,
            backend=FakeDiscoveryBackend()
            if mode == "fake"
            else RealDiscoveryBackend(),
            on_nodes_saved=self.request_reload,
        )
        self.recipes = RecipeService(
            store=RecipeStore(paths.recipe_drafts_dir),
            journal=self.journal,
            catalog=catalog or CatalogClient(),
            nodes_provider=self.current_nodes,
            node_ops_provider=self.current_node_ops,
            generated_profiles_dir=paths.generated_profiles_dir,
            profile_dirs=self.profile_dirs,
            on_profile_generated=lambda _profile_id: self.request_reload(),
            on_profiles_removed=lambda _profile_ids: self.request_reload(),
            local_images=LocalImageCatalog(
                paths.local_images_file, paths.build_contexts_root
            ),
            poll_interval_seconds=recipe_poll_interval_seconds,
        )
        self.update_relay = UpdateRelay(paths.data_dir / "update-cache")
        self.updates = UpdateService(
            store=SettingsStore(paths.data_dir / "update-settings.json"),
            relay=self.update_relay,
            app=lambda: self.app,
            node_ops=self.current_update_ops,
        )
        self.watchdog = DeploymentWatchdog(
            app=lambda: self.app, state_path=paths.data_dir / "watchdog.json"
        )
        self._build(start_reconciliation=start_reconciliation)
        # The health route reads these without the mutex: the launcher takes a
        # service that does not answer in time for a dead one.
        self.setup_required = self._app is None
        self.loading = False
        self.recipes.recover_interrupted()
        self.updates.start()
        self.watchdog.start()

    @property
    def app(self) -> ControllerApplication | None:
        self.maybe_reload()
        with self._mutex:
            return self._app

    def current_nodes(self) -> Mapping[str, NodeConfig]:
        with self._mutex:
            return dict(self._app.nodes) if self._app is not None else {}

    def current_node_ops(self) -> RecipeNodeOps | None:
        with self._mutex:
            return self._node_ops

    def current_update_ops(self) -> UpdateNodeOps | None:
        with self._mutex:
            return self._update_ops

    def status(self) -> dict[str, Any]:
        with self._mutex:
            configured = self._app is not None
            return {
                "mode": self.mode,
                "configured": configured,
                "setup_required": not configured,
                "reload_pending": self._reload_pending
                or self._config_error is not None,
                "config_error": self._config_error,
                "nodes_path": str(self.nodes_path),
            }

    def request_reload(self) -> None:
        """Rebuild now if the lifecycle worker is idle, otherwise when it is."""
        with self._mutex:
            self._reload_pending = True
        self.maybe_reload()

    def maybe_reload(self) -> None:
        """Rebuild if a change waits for it, or as long as there is no application."""
        # Held for the whole rebuild, so a request waits for the new application
        # instead of finding none.
        with self._mutex:
            if self._closed or (self._app is not None and not self._reload_pending):
                return
            # The old worker must be done before a new one may touch the nodes.
            if self._app is not None and not self._app.close_if_idle():
                return
            self._app = self._node_ops = self._update_ops = None
            try:
                self._build(start_reconciliation=self._unsettled)
            except Exception as error:
                problem = {
                    "code": "internal_error",
                    "message": f"{type(error).__name__}: {error}",
                }
                if problem != self._config_error:
                    logger.exception("the reload failed and will be tried again")
                self._config_error = problem
            else:
                self._reload_pending = False
            self.setup_required = self._app is None
            self.loading = False

    def close(self) -> None:
        """Stop local workers; remote deployments are intentionally left running."""
        with self._mutex:
            if self._closed:
                return
            self._closed = True
            app, self._app = self._app, None
            # Without nodes, a recipe delete would take every node for a removed one.
            self._node_ops = None
        self.recipes.close(wait=False)
        # Before the threads, which take seconds: no queued work may start then.
        if app is not None:
            app.close()
        self.updates.close()
        self.watchdog.close()
        self.journal.close()

    def _build(self, *, start_reconciliation: bool) -> None:
        try:
            if not nodes_file_exists(self.nodes_path):
                with self._mutex:
                    self._config_error = None
                return
            nodes = load_nodes(self.nodes_path)
            profiles = load_profiles(*self.profile_dirs, allow_empty=True)
            transport, node_ops, update_ops = (
                build_fake_transport(nodes)
                if self.mode == "fake"
                else build_live_transport(nodes, profiles, self.paths)
            )
            # The startup reconciliation asks every node; a normal reload is short.
            self.loading = start_reconciliation
            app = ControllerApplication(
                nodes=nodes,
                profiles=profiles,
                journal=self.journal,
                transport=transport,
                start_reconciliation=start_reconciliation,
                live_operations=self.recipes.live_operation_ids,
                update_ops=update_ops,
                update_relay=self.update_relay,
                update_settings=self.updates.settings,
                crash_reports_dir=self.paths.log_dir / "crash-reports",
            )
        except ValueError as error:
            problem = {
                "code": error.code.value
                if isinstance(error, ConfigError)
                else "config_invalid",
                "message": str(error),
            }
            if problem != self._config_error:
                logger.warning("controller configuration is invalid: %s", error)
            with self._mutex:
                self._config_error = problem
            return
        with self._mutex:
            self._app, self._node_ops, self._config_error = app, node_ops, None
            self._update_ops = update_ops
            self._unsettled = False
        if not start_reconciliation:
            # A rebuild skips reconciliation; refresh the read-only view instead.
            threading.Thread(
                target=app.refresh_observations,
                name="dgx-controller-refresh",
                daemon=True,
            ).start()


def build_fake_transport(
    nodes: Sequence[NodeConfig],
) -> tuple[NodeTransport, RecipeNodeOps, UpdateNodeOps]:
    transport = FakeNodeTransport(
        {
            node.node_id: FakeNode(
                node.node_id, baseline_free_memory_bytes=128 * 1024**3
            )
            for node in nodes
        }
    )
    node_ids = [node.node_id for node in nodes]
    return transport, FakeRecipeNodeOps(node_ids), FakeUpdateNodeOps(node_ids)


def build_live_transport(
    nodes: Sequence[NodeConfig], profiles: Sequence[ModelProfile], paths: AppPaths
) -> tuple[NodeTransport, RecipeNodeOps, UpdateNodeOps]:
    """Build the SSH transport and node operations from configuration alone."""
    endpoints = {node.node_id: _observed_endpoint(node, profiles) for node in nodes}
    recipes = _script_unit_recipes(profiles)
    executor = SSHExecutor(
        {
            node.node_id: SSHNode(
                id=node.node_id,
                host=node.ssh.address,
                user=node.ssh.user,
                key_path=node.ssh.key_path,
                connect_timeout_seconds=node.ssh.connect_timeout_s,
                port=node.ssh.port,
            )
            for node in nodes
        },
        extra_options=ssh_known_hosts_options(paths.known_hosts_file),
    )
    runner = SystemdUserRunner(executor, recipes)
    managed_nodes = {
        node.node_id: ManagedSSHNode(
            id=node.node_id,
            management_address=node.management_address,
            endpoint_port=endpoints[node.node_id].port,
            health_path=endpoints[node.node_id].health_path,
            models_path=endpoints[node.node_id].models_path,
            probe_port_range=(node.endpoint_ports.start, node.endpoint_ports.end),
        )
        for node in nodes
    }
    cluster_recipes = [
        cluster
        for profile in profiles
        if (cluster := _cluster_recipe(profile, nodes)) is not None
    ]
    transport = ManagedSSHTransport(executor, runner, managed_nodes, cluster_recipes)
    update_ops = SSHUpdateNodeOps(
        executor, {node.node_id: node.cluster_addresses for node in nodes}
    )
    return transport, SSHRecipeNodeOps(executor), update_ops


class _ObservedEndpoint(NamedTuple):
    port: int
    health_path: str
    models_path: str


def _observed_endpoint(
    node: NodeConfig, profiles: Sequence[ModelProfile]
) -> _ObservedEndpoint:
    """The endpoint of the node's independent profile, or else a default one."""
    independent = {
        _ObservedEndpoint(
            profile.endpoint.port,
            profile.endpoint.health_path,
            profile.endpoint.models_path,
        )
        for profile in profiles
        if profile_matches_node(profile, node)
        and profile.deployment_mode is DeploymentMode.INDEPENDENT
    }
    if len(independent) > 1:
        raise ValueError(
            "a node may have only one independent observed endpoint contract; "
            f"{node.node_id!r} has multiple"
        )
    if independent:
        return next(iter(independent))
    ports = node.endpoint_ports
    port = 11434 if ports.start <= 11434 <= ports.end else ports.start
    return _ObservedEndpoint(port, "/health", "/v1/models")


def _script_unit_recipes(
    profiles: Sequence[ModelProfile],
) -> dict[str, ScriptUnitRecipe]:
    """The pinned scripts of the independent profiles, by script ID."""
    recipes: dict[str, ScriptUnitRecipe] = {}
    for profile in profiles:
        if profile.deployment_mode is not DeploymentMode.INDEPENDENT:
            continue
        sha256 = profile.runner.expected_sha256
        if not sha256:
            raise ValueError(
                "live systemd runner requires a pinned script SHA-256 for "
                f"{profile.profile_id!r}"
            )
        recipe = ScriptUnitRecipe(
            id=profile.runner.script_id,
            script_path=profile.runner.script_path,
            sha256=sha256,
            timeout_stop_seconds=profile.safety.recovery_timeout_s,
        )
        existing = recipes.get(recipe.id)
        if existing is not None and existing != recipe:
            raise ValueError(
                f"allowlisted script id {recipe.id!r} maps to conflicting recipes"
            )
        recipes[recipe.id] = recipe
    return recipes


def _cluster_recipe(
    profile: ModelProfile, nodes: Sequence[NodeConfig]
) -> ClusterScriptRecipe | None:
    if profile.deployment_mode is not DeploymentMode.SHARED_VLLM:
        return None
    selected_node_ids = tuple(
        node.node_id
        for node in nodes
        if node.node_id in profile.node_selector.allowed_node_ids
    )
    if len(selected_node_ids) != profile.node_count:
        return None
    runner = profile.runner
    return ClusterScriptRecipe(
        profile_id=profile.profile_id,
        deployment_id=shared_deployment_id(profile.profile_id),
        node_ids=selected_node_ids,
        control_node_id=runner.control_node_id or "",
        start_script_path=runner.script_path,
        stop_script_path=runner.stop_script_path or "",
        start_sha256=runner.expected_sha256 or "",
        stop_sha256=runner.expected_stop_sha256 or "",
        working_directory=runner.working_directory or "",
        environment_path=runner.environment_path or "",
        required_environment=runner.required_environment,
        expected_recipe_commit=runner.expected_recipe_commit or "",
        image_digest=runner.image_digest or "",
        container_name=runner.container_name or "",
        endpoint_port=profile.endpoint.port,
        health_path=profile.endpoint.health_path,
        models_path=profile.endpoint.models_path,
        expected_alias=profile.api_alias,
        required_command_fragments=profile.readiness.process.required_command_fragments,
        launch_mode=runner.launch_mode.value,
        node_environment=runner.node_environment,
    )
