############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# registry.py: Backend registry for discovery, health, and telemetry
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Backend registry - manages backend discovery, health, and telemetry."""

import asyncio
import json
from datetime import datetime, timedelta, timezone
from typing import Collection, Dict, List, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.telemetry.adapters.decision import DecisionAdapter
from backend.app.core.telemetry.adapters.dlp import DlpAdapter
from backend.app.core.telemetry.adapters.ollama import OllamaAdapter
from backend.app.core.telemetry.adapters.sidecar_client import SidecarClient
from backend.app.core.telemetry.adapters.vllm import VLLMAdapter
from backend.app.core.telemetry.latency_tracker import LatencyTracker
from backend.app.core.telemetry.models import (
    LOCAL_FAULT_KINDS,
    BackendCapabilities,
    BackendHealth,
    CircuitBreakerState,
    SidecarResponse,
    TelemetrySnapshot,
)
from backend.app.db import crud
from backend.app.db.models import Backend, BackendEngine, BackendStatus, Model, Modality, Node, NodeStatus
from backend.app.db.session import get_async_db_context
from backend.app.logging_config import get_logger
from backend.app.settings import get_settings

logger = get_logger(__name__)


# Statuses an admin set on purpose. Health polling, circuit breakers and
# live-request outcomes must never overwrite them: a DISABLED backend that
# went down and came back was being flipped UNHEALTHY → HEALTHY by the poller
# and quietly put back into rotation (found 2026-09-30 on backend 76).
ADMIN_SET_STATUSES = (BackendStatus.DISABLED, BackendStatus.DRAINING)


def health_status_transition(
    current: Optional[BackendStatus], is_healthy: bool, failures: int, threshold: int
) -> Optional[BackendStatus]:
    """The status a health-check outcome should write, or None to leave it.

    ``failures`` is the consecutive failure count INCLUDING this one.
    """
    if current in ADMIN_SET_STATUSES:
        return None
    if is_healthy:
        return BackendStatus.HEALTHY
    if failures >= threshold:
        return BackendStatus.UNHEALTHY
    return None


async def _monitored_state(servers, url: str, is_available) -> tuple[Optional[int], Optional[str]]:
    """Find ``url`` among ``servers`` ((id, url, status) rows of one model-less
    engine) and say whether it can take a request: ``(id, None)`` usable,
    ``(id, reason)`` not, ``(None, None)`` not registered."""
    wanted = normalize_server_url(url)
    for backend_id, backend_url, backend_status in servers:
        if normalize_server_url(backend_url or "") != wanted:
            continue
        if backend_status in (BackendStatus.UNHEALTHY, BackendStatus.DISABLED, BackendStatus.DRAINING):
            return backend_id, backend_status.value
        if not await is_available(backend_id):
            return backend_id, "circuit open"
        return backend_id, None
    return None, None


def normalize_server_url(url: str) -> str:
    """A server root in one spelling: lower-case scheme and host, no default
    port, no trailing slash. Unparseable input comes back stripped, unchanged."""
    from urllib.parse import urlsplit

    raw = (url or "").strip()
    try:
        parts = urlsplit(raw)
        host = (parts.hostname or "").lower()
        if not parts.scheme or not host:
            return raw.rstrip("/")
        scheme = parts.scheme.lower()
        port = parts.port
        if port is None or port == {"https": 443, "http": 80}.get(scheme):
            netloc = host
        else:
            netloc = f"{host}:{port}"
        if ":" in host:                       # IPv6 literal
            netloc = netloc.replace(host, f"[{host}]", 1)
        return f"{scheme}://{netloc}{parts.path.rstrip('/')}"
    except ValueError:
        return raw.rstrip("/")


class BackendRegistry:
    """
    Central registry for backend management.

    Responsibilities:
    - Maintain list of registered backends
    - Periodically poll backends for health and capabilities
    - Store telemetry snapshots
    - Provide backend/model lookup for scheduler
    """

    def __init__(self):
        self._settings = get_settings()
        self._adapters: Dict[int, OllamaAdapter | VLLMAdapter] = {}
        self._capabilities: Dict[int, BackendCapabilities] = {}
        self._first_discoveries: set[int] = set()  # backend ids, while running
        self._unhealthy_logged: Dict[int, str] = {}  # the last reason, until healthy again
        self._telemetry: Dict[int, TelemetrySnapshot] = {}
        self._lock = asyncio.Lock()
        # Bound concurrent capability discovery: a fresh worker otherwise fires
        # one model-enumeration + FOR-UPDATE upsert per backend at once, which
        # deadlocks on model rows and exhausts the DB pool at startup.
        self._discover_sem = asyncio.Semaphore(
            max(1, getattr(self._settings, "backend_poll_concurrency", 8))
        )
        self._poll_task: Optional[asyncio.Task] = None
        self._persist_task: Optional[asyncio.Task] = None
        self._api_key_maint_task: Optional[asyncio.Task] = None
        self._enrich_task: Optional[asyncio.Task] = None
        self._force_offline: bool = False

        # Sidecar clients keyed by node_id (one per physical server)
        self._sidecar_clients: Dict[int, SidecarClient] = {}

        # Node-backend mappings
        self._node_backends: Dict[int, set] = {}           # node_id → {backend_ids}
        self._backend_gpu_indices: Dict[int, Optional[list]] = {}  # backend_id → [0,1] or None

        # Latest per-node sidecar data (cached for backend telemetry phase)
        self._node_sidecar_data: Dict[int, Optional[SidecarResponse]] = {}

        # Circuit breaker state per backend
        self._circuit_breakers: Dict[int, CircuitBreakerState] = {}

        # Fast-poll set: backend_id -> fast_poll_until timestamp
        self._fast_poll_backends: Dict[int, datetime] = {}

        # Consecutive failed sidecar polls per node. A node is only marked
        # OFFLINE after node_unhealthy_threshold of them; a single failure used
        # to flip every node at once, which on 2026-09-18 reported a 14-node
        # fleet failure while every node was healthy and serving.
        self._node_failures: Dict[int, int] = {}

        # Backends whose most recent health check failed for a LOCAL reason
        # (DNS/network on this host). Collected per sweep so _poll_all_backends
        # can report ONE fleet-level event instead of N identical per-backend
        # ones: 59 simultaneous failures with the same local cause are one
        # fault, not 59.
        self._sweep_local_faults: set = set()

        # Cross-worker registry version (for detecting mutations by other workers)
        self._registry_version: int = 0

        # Latency tracker
        self._latency_tracker = LatencyTracker(
            alpha=self._settings.latency_ema_alpha
        )

        # Model alias cache: alias_name -> target_model
        self._alias_cache: Dict[str, str] = {}

    @property
    def latency_tracker(self) -> LatencyTracker:
        """Access the latency tracker."""
        return self._latency_tracker

    async def start(self) -> None:
        """Start the registry and begin polling."""
        # Load existing backends from database
        await self._load_backends_from_db()

        # Capture current registry version for cross-worker sync
        async with get_async_db_context() as db:
            self._registry_version = await crud.get_registry_version(db)

        # Load persisted latency EMAs and reset stale failure counters.
        # On a fresh restart every backend gets a clean slate — the first
        # poll will determine actual health.  Without this reset, backends
        # that had consecutive_failures > 0 when the app stopped would need
        # extra successful polls to clear the counter and become HEALTHY.
        async with get_async_db_context() as db:
            all_backends = await crud.get_all_backends(db=db)
            for b in all_backends:
                if b.consecutive_failures > 0 and b.status not in (
                    BackendStatus.DISABLED,
                    BackendStatus.DRAINING,
                ):
                    b.consecutive_failures = 0
                    b.status = BackendStatus.UNKNOWN
            await db.commit()
        await self._latency_tracker.load_from_db(all_backends)

        # Load persisted circuit breaker state
        for b in all_backends:
            cb = CircuitBreakerState(
                live_failure_count=getattr(b, "live_failure_count", 0) or 0,
                circuit_open_until=getattr(b, "circuit_open_until", None),
            )
            self._circuit_breakers[b.id] = cb

        # Load model alias cache
        await self.load_alias_cache()

        # Start background tasks
        self._poll_task = asyncio.create_task(self._poll_loop())
        self._persist_task = asyncio.create_task(self._persist_latency_loop())
        # Raw telemetry is pruned only by the retention cycle (services/
        # retention.py, Admin -> Retention); a second deleter here once kept
        # its own 30-day setting and silently overrode Tier 1.
        self._api_key_maint_task = asyncio.create_task(self._api_key_maintenance_loop())
        self._enrich_task = asyncio.create_task(self._enrich_loop())
        logger.info("Backend registry started")

    async def stop(self) -> None:
        """Stop the registry."""
        if self._poll_task:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass

        if self._persist_task:
            self._persist_task.cancel()
            try:
                await self._persist_task
            except asyncio.CancelledError:
                pass

        if self._api_key_maint_task:
            self._api_key_maint_task.cancel()
            try:
                await self._api_key_maint_task
            except asyncio.CancelledError:
                pass

        if self._enrich_task:
            self._enrich_task.cancel()
            try:
                await self._enrich_task
            except asyncio.CancelledError:
                pass

        # Final persist of latency data before shutdown
        try:
            await self._persist_latency_data()
        except Exception as e:
            logger.warning("shutdown_persist_error", error=str(e))

        # Close all adapters and sidecar clients
        for adapter in self._adapters.values():
            await adapter.close()
        for client in self._sidecar_clients.values():
            await client.close()

        logger.info("Backend registry stopped")

    @property
    def is_force_offline(self) -> bool:
        """Whether the system is forced offline by admin."""
        return self._force_offline

    async def force_offline(self) -> None:
        """Force the system offline - stop polling and mark all backends unhealthy."""
        self._force_offline = True

        # Stop the poll loop
        if self._poll_task:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
            self._poll_task = None

        # Mark all backends as unhealthy in DB
        async with get_async_db_context() as db:
            backends = await crud.get_all_backends(db=db)
            for b in backends:
                await crud.update_backend_status(db, b.id, BackendStatus.UNHEALTHY)
            await db.commit()

        await self._bump_registry_version()
        logger.info("system_forced_offline")

    async def force_online(self) -> None:
        """Force the system back online - reload backends and restart polling."""
        await self._reload_registry()
        self._force_offline = False

        # Restart poll loop
        if self._poll_task is None or self._poll_task.done():
            self._poll_task = asyncio.create_task(self._poll_loop())

        # Immediate full poll
        await self._poll_all_backends()

        await self._bump_registry_version()
        logger.info("system_forced_online")

    async def register_backend(
        self,
        name: str,
        url: str,
        engine: BackendEngine,
        max_concurrent: int = 4,
        gpu_memory_gb: Optional[float] = None,
        gpu_type: Optional[str] = None,
        node_id: Optional[int] = None,
        gpu_indices: Optional[list] = None,
        db: Optional[AsyncSession] = None,
    ) -> Backend:
        """
        Register a new backend.

        Args:
            name: Unique backend name
            url: Backend URL
            engine: Backend engine type
            max_concurrent: Max concurrent requests
            gpu_memory_gb: GPU memory in GB
            gpu_type: GPU type description
            node_id: Optional node this backend runs on
            gpu_indices: Optional list of GPU indices assigned to this backend
            db: Optional database session

        Returns:
            Created Backend record
        """
        async with self._lock:
            # Create database record
            if db:
                backend = await crud.create_backend(
                    db=db,
                    name=name,
                    url=url,
                    engine=engine,
                    max_concurrent=max_concurrent,
                    gpu_memory_gb=gpu_memory_gb,
                    gpu_type=gpu_type,
                    node_id=node_id,
                    gpu_indices=gpu_indices,
                )
            else:
                async with get_async_db_context() as db_session:
                    backend = await crud.create_backend(
                        db=db_session,
                        name=name,
                        url=url,
                        engine=engine,
                        max_concurrent=max_concurrent,
                        gpu_memory_gb=gpu_memory_gb,
                        gpu_type=gpu_type,
                        node_id=node_id,
                        gpu_indices=gpu_indices,
                    )

            # Create adapter
            adapter = self._create_adapter(backend)
            self._adapters[backend.id] = adapter

            # Track node-backend mappings
            if node_id:
                self._node_backends.setdefault(node_id, set()).add(backend.id)
                self._backend_gpu_indices[backend.id] = gpu_indices

                # Create sidecar client for node if not already created
                if node_id not in self._sidecar_clients:
                    async with get_async_db_context() as db_session:
                        node = await crud.get_node_by_id(db_session, node_id)
                    if node and node.sidecar_url:
                        self._sidecar_clients[node_id] = SidecarClient(
                            node.sidecar_url,
                            timeout=self._settings.sidecar_timeout,
                            sidecar_key=node.sidecar_key,
                        )

        await self._bump_registry_version()

        # Run discovery outside the lock to avoid blocking telemetry reads
        await self._discover_backend(backend.id)

        logger.info(
            "backend_registered",
            backend_id=backend.id,
            name=name,
            engine=engine.value,
            node_id=node_id,
        )

        return backend

    async def refresh_backend(self, backend_id: int) -> bool:
        """
        Force refresh capabilities for a backend.

        Args:
            backend_id: Backend ID to refresh

        Returns:
            True if refresh succeeded
        """
        if backend_id not in self._adapters:
            return False

        await self._discover_backend(backend_id)
        return True

    async def disable_backend(self, backend_id: int) -> bool:
        """Disable a backend."""
        async with get_async_db_context() as db:
            backend = await crud.update_backend_status(
                db=db,
                backend_id=backend_id,
                status=BackendStatus.DISABLED,
            )
        await self._bump_registry_version()
        return backend is not None

    async def drain_backend(self, backend_id: int) -> bool:
        """Start draining a backend — stops new requests while in-flight finish.

        If no requests are in-flight, immediately transitions to DISABLED.
        """
        async with get_async_db_context() as db:
            backend = await crud.update_backend_status(
                db=db,
                backend_id=backend_id,
                status=BackendStatus.DRAINING,
            )
        if not backend:
            return False

        await self._bump_registry_version()
        logger.info("backend_drain_started", backend_id=backend_id)

        # If queue depth is already 0, complete drain immediately
        try:
            from backend.app.core.scheduler.policy import get_scheduler
            scheduler = get_scheduler()
            async with scheduler.router._lock:
                depth = scheduler.router._backend_queue_depths.get(backend_id, 0)
            if depth == 0:
                await self.complete_drain(backend_id)
        except Exception as e:
            logger.debug("drain_immediate_check_error", backend_id=backend_id, error=str(e))

        return True

    async def complete_drain(self, backend_id: int) -> bool:
        """Auto-transition a draining backend to DISABLED when queue depth hits 0."""
        async with get_async_db_context() as db:
            backend = await crud.get_backend_by_id(db, backend_id)
            if not backend or backend.status != BackendStatus.DRAINING:
                return False
            await crud.update_backend_status(
                db=db,
                backend_id=backend_id,
                status=BackendStatus.DISABLED,
            )
        await self._bump_registry_version()
        logger.info("backend_drain_complete", backend_id=backend_id)
        return True

    async def remove_backend(self, backend_id: int) -> bool:
        """Remove a backend entirely (unregister)."""
        async with self._lock:
            # Close and remove adapter
            adapter = self._adapters.pop(backend_id, None)
            if adapter:
                await adapter.close()

            # Remove from node-backend mappings
            self._backend_gpu_indices.pop(backend_id, None)
            for node_id, backend_ids in list(self._node_backends.items()):
                backend_ids.discard(backend_id)
                # If no more backends on this node, remove the sidecar client
                if not backend_ids:
                    del self._node_backends[node_id]
                    sidecar = self._sidecar_clients.pop(node_id, None)
                    if sidecar:
                        await sidecar.close()

            # Remove cached capabilities and telemetry
            self._capabilities.pop(backend_id, None)
            self._telemetry.pop(backend_id, None)

        # Delete from database
        async with get_async_db_context() as db:
            deleted = await crud.delete_backend(db=db, backend_id=backend_id)

        if deleted:
            await self._bump_registry_version()
            logger.info("backend_removed", backend_id=backend_id)
        return deleted

    async def enable_backend(self, backend_id: int) -> bool:
        """Enable a previously disabled backend."""
        async with get_async_db_context() as db:
            backend = await crud.update_backend_status(
                db=db,
                backend_id=backend_id,
                status=BackendStatus.UNKNOWN,
            )

        await self._bump_registry_version()

        # Trigger immediate health check
        if backend_id in self._adapters:
            await self._check_backend_health(backend_id)

        return True

    async def get_healthy_backends(
        self,
        engine: Optional[BackendEngine] = None,
    ) -> List[Backend]:
        """Get all healthy backends. Returns empty list if system is forced offline."""
        if self._force_offline:
            return []
        async with get_async_db_context() as db:
            return await crud.get_healthy_backends(db=db, engine=engine)

    async def get_all_backends(self) -> List[Backend]:
        """Get all backends."""
        async with get_async_db_context() as db:
            return await crud.get_all_backends(db=db)

    async def get_backend_models(self, backend_id: int) -> List[Model]:
        """Get models for a backend."""
        async with get_async_db_context() as db:
            return await crud.get_models_for_backend(db=db, backend_id=backend_id)

    async def get_backends_with_model(
        self,
        model_name: str,
        modality: Optional[Modality] = None,
    ) -> List[Backend]:
        """Get backends that have a specific model."""
        async with get_async_db_context() as db:
            return await crud.get_backends_with_model(
                db=db,
                model_name=model_name,
                modality=modality,
            )

    async def pick_available_backend(
        self,
        model_name: str,
        *,
        engine: Optional[BackendEngine] = None,
        multimodal: bool = False,
        exclude: Collection[int] = (),
    ) -> Optional[Backend]:
        """A random healthy, circuit-closed backend serving ``model_name``.

        For callers that dispatch straight to a backend without a scheduler
        slot (DLP's LLM scanner, /v1/decisions). ``get_backends_with_model``
        already filters on HEALTHY in SQL; this adds the circuit breaker and
        an optional engine filter, then spreads load uniformly. ``multimodal``
        restricts to backends whose copy of the model takes images: the model
        row's ``supports_multimodal``, the same flag the scheduler routes on
        and the one an admin override sets (``Model.modality`` is only a
        discovery-time name guess). ``exclude`` holds backend ids not to pick
        (a caller retrying after one replica failed). Returns None when
        nothing qualifies, so each caller keeps its own error wording.
        """
        import random

        available: List[Backend] = []
        for b in await self.get_backends_with_model(model_name):
            if b.id in exclude:
                continue
            if engine is not None and b.engine != engine:
                continue
            if multimodal and not any(
                m.name == model_name and m.supports_multimodal for m in (b.models or [])
            ):
                continue
            try:
                if await self.is_backend_available(b.id):
                    available.append(b)
            except Exception:
                continue
        return random.choice(available) if available else None

    async def decision_server_state(
        self, url: str, db: Optional[AsyncSession] = None
    ) -> tuple[Optional[int], Optional[str]]:
        """Is the decision server at ``url`` registered as a backend, and can
        it take a request now?

        Returns ``(backend id, None)`` when it is usable, ``(backend id,
        reason)`` when it is not (down, disabled or draining by an admin, or
        its circuit is open), and ``(None, None)`` when no backend with engine
        ``decision`` has that URL: an unmonitored upstream, dialed as before.
        A just-registered backend (status unknown) is usable.

        URLs are compared by scheme, host (case-insensitively), port (the
        scheme's default counts as given) and path, so ``https://Host/`` and
        ``https://host:443`` are the same server. Pass the request's own
        ``db`` session to avoid taking a second pooled connection.
        """
        if db is not None:
            servers = await crud.get_decision_servers(db)
        else:
            async with get_async_db_context() as own:
                servers = await crud.get_decision_servers(own)
        return await _monitored_state(servers, url, self.is_backend_available)

    async def matting_server_state(
        self, url: str, db: Optional[AsyncSession] = None
    ) -> tuple[Optional[int], Optional[str]]:
        """The same question as ``decision_server_state``, for the matting
        server at ``url`` (a backend with engine ``matting``)."""
        if db is not None:
            servers = await crud.get_matting_servers(db)
        else:
            async with get_async_db_context() as own:
                servers = await crud.get_matting_servers(own)
        return await _monitored_state(servers, url, self.is_backend_available)

    async def extract_server_state(
        self, url: str, db: Optional[AsyncSession] = None
    ) -> tuple[Optional[int], Optional[str]]:
        """The same question as ``decision_server_state``, for the extraction
        server at ``url`` (a backend with engine ``extract``)."""
        if db is not None:
            servers = await crud.get_extract_servers(db)
        else:
            async with get_async_db_context() as own:
                servers = await crud.get_extract_servers(own)
        return await _monitored_state(servers, url, self.is_backend_available)

    async def upstream_plan(self, engine: str, servers, db: Optional[AsyncSession] = None):
        """How a request reaches one ``/v1/systemone`` or extraction model:
        its copies (``servers``: (url, api_key) pairs) sorted into scheduled
        replicas, a server to dial directly, or a reason none can answer
        (core/scheduler/upstream_dispatch.py, ``ServerPlan``). ``engine`` is
        ``"decision"`` or ``"extract"``; a copy is registered when a backend
        of that engine has the same URL (compared as in
        ``decision_server_state``). Pass the request's own session."""
        from backend.app.core.scheduler.upstream_dispatch import plan_servers

        lookup = crud.get_extract_servers if engine == "extract" else crud.get_decision_servers
        if db is not None:
            rows = await lookup(db)
        else:
            async with get_async_db_context() as own:
                rows = await lookup(own)
        return await plan_servers(servers, rows, self.is_backend_available)

    async def model_exists(self, model_name: str, modality: Optional[Modality] = None) -> bool:
        """Check if a model is available on any healthy backend."""
        backends = await self.get_backends_with_model(model_name, modality)
        return len(backends) > 0

    async def model_kind(self, model_name: str) -> Optional[Modality]:
        """What kind of model this is, to tell a caller who used the wrong
        endpoint for it. None when the fleet does not have it."""
        from backend.app.services.configured_models import get_configured_models

        async with get_async_db_context() as db:
            kind = await crud.get_model_kind(db, model_name)
            if kind is None:
                for name, model in (await get_configured_models(db, [])).items():
                    if name.casefold() == model_name.casefold():
                        return Modality(model.engine)
            return kind

    async def model_is_configured(self, model_name: str, modality: Optional[Modality] = None) -> bool:
        """Is the model known at all, even if no backend is currently healthy?

        Used to tell "this model does not exist" (404) apart from "every
        replica of this model is down right now" (503).
        """
        async with get_async_db_context() as db:
            return await crud.model_is_configured(db, model_name, modality)

    async def get_model_backend_statuses(
        self, model_name: str, modality: Optional[Modality] = None
    ) -> set:
        """Statuses of the backends carrying the model, whatever their health
        (see crud.get_model_backend_statuses)."""
        async with get_async_db_context() as db:
            return await crud.get_model_backend_statuses(db, model_name, modality)

    # --- Model alias cache ---------------------------------------------------

    async def load_alias_cache(self) -> None:
        """Load alias mappings from DB into memory."""
        async with get_async_db_context() as db:
            self._alias_cache = await crud.get_model_alias_map(db)
        logger.info("alias_cache_loaded", count=len(self._alias_cache))

    def resolve_alias(self, model_name: str) -> tuple:
        """Resolve a model alias. Returns (resolved_name, original_alias | None)."""
        target = self._alias_cache.get(model_name)
        if target:
            return target, model_name
        return model_name, None

    def get_alias_cache(self) -> Dict[str, str]:
        """Return the current alias_name -> target_model mapping."""
        return dict(self._alias_cache)

    async def invalidate_alias_cache(self) -> None:
        """Reload alias cache from DB (call after admin changes)."""
        await self.load_alias_cache()

    async def get_gpu_utilizations(self) -> Dict[int, Optional[float]]:
        """Get current GPU utilization for all backends."""
        async with self._lock:
            return {
                bid: t.gpu_utilization
                for bid, t in self._telemetry.items()
            }

    async def get_telemetry(self, backend_id: int) -> Optional[TelemetrySnapshot]:
        """Get latest telemetry for a backend."""
        async with self._lock:
            return self._telemetry.get(backend_id)

    async def get_capabilities(self, backend_id: int) -> Optional[BackendCapabilities]:
        """Get discovered capabilities for a backend."""
        async with self._lock:
            return self._capabilities.get(backend_id)

    # ------------------------------------------------------------------
    # Node management
    # ------------------------------------------------------------------

    async def register_node(
        self,
        name: str,
        hostname: Optional[str] = None,
        sidecar_url: Optional[str] = None,
        sidecar_key: Optional[str] = None,
    ) -> Node:
        """Register a new physical node."""
        async with get_async_db_context() as db:
            node = await crud.create_node(
                db=db,
                name=name,
                hostname=hostname,
                sidecar_url=sidecar_url,
                sidecar_key=sidecar_key,
            )

        async with self._lock:
            if sidecar_url:
                self._sidecar_clients[node.id] = SidecarClient(
                    sidecar_url,
                    timeout=self._settings.sidecar_timeout,
                    sidecar_key=sidecar_key,
                )

        await self._bump_registry_version()
        logger.info("node_registered", node_id=node.id, name=name)

        # Immediately poll the sidecar to discover GPUs
        if sidecar_url and node.id in self._sidecar_clients:
            try:
                await self._collect_node_telemetry(node.id)
            except Exception as e:
                logger.warning("initial_sidecar_poll_failed", node_id=node.id, error=str(e))

        return node

    async def remove_node(self, node_id: int) -> bool:
        """Remove a node (fails if backends still reference it)."""
        async with self._lock:
            # Check if any backends reference this node
            if self._node_backends.get(node_id):
                return False

            sidecar = self._sidecar_clients.pop(node_id, None)
            if sidecar:
                await sidecar.close()
            self._node_sidecar_data.pop(node_id, None)

        async with get_async_db_context() as db:
            deleted = await crud.delete_node(db=db, node_id=node_id)

        if deleted:
            await self._bump_registry_version()
            logger.info("node_removed", node_id=node_id)
        return deleted

    async def get_all_nodes(self) -> List[Node]:
        """Get all nodes."""
        async with get_async_db_context() as db:
            return await crud.get_all_nodes(db=db)

    async def update_backend(self, backend_id: int, **kwargs) -> "Backend":
        """Update a backend's editable fields and reconcile in-memory state.

        Supported kwargs: name, url, engine, max_concurrent, gpu_memory_gb,
        gpu_type, priority, node_id, gpu_indices, _clear_fields.
        """
        async with self._lock:
            # Capture old state for in-memory reconciliation
            async with get_async_db_context() as db:
                old_backend = await crud.get_backend_by_id(db, backend_id)
                if not old_backend:
                    raise ValueError(f"Backend {backend_id} not found")
                old_url = old_backend.url
                old_engine = old_backend.engine
                old_node_id = old_backend.node_id
                old_gpu_indices = old_backend.gpu_indices

            # Persist to DB
            async with get_async_db_context() as db:
                backend = await crud.update_backend(db, backend_id, **kwargs)
                if not backend:
                    raise ValueError(f"Backend {backend_id} not found")
                # Capture updated values while session is open
                new_url = backend.url
                new_engine = backend.engine
                new_node_id = backend.node_id
                new_gpu_indices = backend.gpu_indices

            # Reconcile adapter if url or engine changed
            new_engine_val = kwargs.get("engine")
            new_url_val = kwargs.get("url")
            if new_url_val or new_engine_val:
                old_adapter = self._adapters.pop(backend_id, None)
                if old_adapter:
                    await old_adapter.close()
                # Need a lightweight object to pass to _create_adapter
                class _Stub:
                    pass
                stub = _Stub()
                stub.url = new_url
                stub.engine = new_engine
                self._adapters[backend_id] = self._create_adapter(stub)
                if new_engine != old_engine or new_url != old_url:
                    # Its models were deleted, or may be others: ask the server
                    # again at its next health check.
                    self._capabilities.pop(backend_id, None)

            # Reconcile node-backend mapping if node_id changed
            clear_fields = set(kwargs.get("_clear_fields", []))
            node_changed = "node_id" in kwargs or "node_id" in clear_fields
            if node_changed:
                # Remove from old node
                if old_node_id and old_node_id in self._node_backends:
                    self._node_backends[old_node_id].discard(backend_id)
                    if not self._node_backends[old_node_id]:
                        del self._node_backends[old_node_id]
                        sidecar = self._sidecar_clients.pop(old_node_id, None)
                        if sidecar:
                            await sidecar.close()
                # Add to new node
                if new_node_id:
                    self._node_backends.setdefault(new_node_id, set()).add(backend_id)
                    if new_node_id not in self._sidecar_clients:
                        async with get_async_db_context() as db:
                            node = await crud.get_node_by_id(db, new_node_id)
                        if node and node.sidecar_url:
                            self._sidecar_clients[new_node_id] = SidecarClient(
                                node.sidecar_url,
                                timeout=self._settings.sidecar_timeout,
                                sidecar_key=node.sidecar_key,
                            )

            # Reconcile gpu_indices if changed
            if "gpu_indices" in kwargs or "gpu_indices" in clear_fields:
                self._backend_gpu_indices[backend_id] = new_gpu_indices

        await self._bump_registry_version()

        # Re-read the final object outside the lock for the return value
        async with get_async_db_context() as db:
            backend = await crud.get_backend_by_id(db, backend_id)

        logger.info("backend_updated", backend_id=backend_id, fields=list(kwargs.keys()))
        return backend

    async def update_node(self, node_id: int, **kwargs) -> "Node":
        """Update a node's editable fields and reconcile in-memory state.

        Supported kwargs: name, hostname, sidecar_url, sidecar_key, _clear_fields.
        """
        async with self._lock:
            # Persist to DB
            async with get_async_db_context() as db:
                node = await crud.update_node(db, node_id, **kwargs)
                if not node:
                    raise ValueError(f"Node {node_id} not found")
                new_sidecar_url = node.sidecar_url
                new_sidecar_key = node.sidecar_key

            # Reconcile sidecar client if url or key changed
            clear_fields = set(kwargs.get("_clear_fields", []))
            sidecar_changed = (
                "sidecar_url" in kwargs or "sidecar_key" in kwargs
                or "sidecar_url" in clear_fields or "sidecar_key" in clear_fields
            )
            if sidecar_changed:
                old_client = self._sidecar_clients.pop(node_id, None)
                if old_client:
                    await old_client.close()
                if new_sidecar_url:
                    self._sidecar_clients[node_id] = SidecarClient(
                        new_sidecar_url,
                        timeout=self._settings.sidecar_timeout,
                        sidecar_key=new_sidecar_key,
                    )
                self._node_sidecar_data.pop(node_id, None)

        await self._bump_registry_version()

        # Re-read the final object for the return value
        async with get_async_db_context() as db:
            node = await crud.get_node_by_id(db, node_id)

        logger.info("node_updated", node_id=node_id, fields=list(kwargs.keys()))

        # Trigger immediate sidecar poll if URL/key changed
        if sidecar_changed and node_id in self._sidecar_clients:
            try:
                await self._collect_node_telemetry(node_id)
            except Exception as e:
                logger.warning("sidecar_poll_after_update_failed", node_id=node_id, error=str(e))

        return node

    async def refresh_node(self, node_id: int) -> bool:
        """Force refresh sidecar data for a node."""
        if node_id not in self._sidecar_clients:
            return False
        await self._collect_node_telemetry(node_id)
        return True

    # ------------------------------------------------------------------
    # Circuit breaker & reactive health
    # ------------------------------------------------------------------

    async def report_live_failure(self, backend_id: int) -> None:
        """Called when a live request to a backend fails.

        Increments failure count. If threshold reached, opens circuit and
        marks backend UNHEALTHY immediately. Activates fast-polling.
        """
        cb = self._circuit_breakers.setdefault(backend_id, CircuitBreakerState())
        cb.live_failure_count += 1
        cb.last_failure_time = datetime.now(timezone.utc)

        threshold = self._settings.backend_circuit_breaker_threshold
        if cb.live_failure_count >= threshold and not cb.is_open:
            recovery = self._settings.backend_circuit_breaker_recovery_seconds
            cb.circuit_open_until = datetime.now(timezone.utc) + timedelta(seconds=recovery)

            # Mark UNHEALTHY in DB immediately (never over an admin-set status)
            try:
                async with get_async_db_context() as db:
                    current = await crud.get_backend_by_id(db, backend_id)
                    if current is None or current.status not in ADMIN_SET_STATUSES:
                        await crud.update_backend_status(
                            db=db,
                            backend_id=backend_id,
                            status=BackendStatus.UNHEALTHY,
                        )
                    await crud.update_backend_circuit_breaker(
                        db=db,
                        backend_id=backend_id,
                        live_failure_count=cb.live_failure_count,
                        circuit_open_until=cb.circuit_open_until,
                    )
            except Exception as e:
                logger.warning("circuit_breaker_db_error", backend_id=backend_id, error=str(e))

            # Activate fast polling
            fast_duration = self._settings.backend_adaptive_poll_fast_duration
            self._fast_poll_backends[backend_id] = (
                datetime.now(timezone.utc) + timedelta(seconds=fast_duration)
            )

            logger.warning(
                "circuit_breaker_opened",
                backend_id=backend_id,
                failures=cb.live_failure_count,
                recovery_seconds=recovery,
            )

    async def report_live_success(self, backend_id: int) -> None:
        """Called when a live request to a backend succeeds.

        Resets failure count. If circuit was half-open, closes it and
        marks backend HEALTHY.
        """
        cb = self._circuit_breakers.get(backend_id)
        if cb is None:
            return

        was_half_open = cb.is_half_open
        cb.live_failure_count = 0
        cb.circuit_open_until = None
        cb.last_failure_time = None

        if was_half_open:
            # Circuit recovered — mark healthy, unless an admin has since
            # disabled or drained it.
            try:
                async with get_async_db_context() as db:
                    current = await crud.get_backend_by_id(db, backend_id)
                    if current is None or current.status not in ADMIN_SET_STATUSES:
                        await crud.update_backend_status(
                            db=db,
                            backend_id=backend_id,
                            status=BackendStatus.HEALTHY,
                        )
                    await crud.update_backend_circuit_breaker(
                        db=db,
                        backend_id=backend_id,
                        live_failure_count=0,
                        circuit_open_until=None,
                    )
            except Exception as e:
                logger.warning("circuit_close_db_error", backend_id=backend_id, error=str(e))

            # Remove from fast-poll set
            self._fast_poll_backends.pop(backend_id, None)

            logger.info("circuit_breaker_closed", backend_id=backend_id)

    async def is_backend_available(self, backend_id: int) -> bool:
        """Check if backend is available (circuit not open).

        Half-open circuits ARE available (they allow a single probe request).
        """
        cb = self._circuit_breakers.get(backend_id)
        if cb is None:
            return True
        return not cb.is_open

    # ------------------------------------------------------------------
    # Latency persistence
    # ------------------------------------------------------------------

    async def _persist_latency_loop(self) -> None:
        """Periodically persist latency EMA values to DB."""
        while True:
            try:
                await asyncio.sleep(self._settings.latency_ema_persist_interval)
                await self._persist_latency_data()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("persist_latency_error", error=str(e))

    async def _persist_latency_data(self) -> None:
        """Write current latency EMA and throughput scores to DB."""
        all_latencies = await self._latency_tracker.get_all_latencies()
        if not all_latencies:
            return

        async with get_async_db_context() as db:
            for backend_id, latency_ema in all_latencies.items():
                ttft_ema = await self._latency_tracker.get_ttft_ema(backend_id)
                throughput = self._latency_tracker.compute_throughput_score(backend_id)
                await crud.update_backend_latency_ema(
                    db=db,
                    backend_id=backend_id,
                    latency_ema_ms=latency_ema,
                    ttft_ema_ms=ttft_ema,
                    throughput_score=throughput,
                )

    def _create_adapter(self, backend: Backend) -> OllamaAdapter | VLLMAdapter | DlpAdapter | DecisionAdapter:
        """Create the appropriate adapter for a backend."""
        timeout = self._settings.backend_health_timeout

        if backend.engine == BackendEngine.OLLAMA:
            return OllamaAdapter(backend.url, timeout=timeout)
        elif backend.engine == BackendEngine.DLP:
            # The DLP (GLiNER) scan service probes /healthz (not /health) and
            # deliberately discovers ZERO models, so it stays out of routing
            # and the model catalog while remaining a fleet member for status.
            return DlpAdapter(backend.url, timeout=timeout)
        elif backend.engine in (BackendEngine.DECISION, BackendEngine.MATTING, BackendEngine.EXTRACT):
            # A System One decision server (Clef, Laya), the matting server or
            # an extraction server (Clairic): the same contract, GET /health
            # with a status word, zero models.
            return DecisionAdapter(backend.url, timeout=timeout)
        else:
            # Both vLLM and diffusion backends expose OpenAI-compatible
            # /v1/models and /health endpoints, so VLLMAdapter works for both.
            return VLLMAdapter(backend.url, timeout=timeout)

    async def _load_backends_from_db(self) -> None:
        """Load the backends and nodes from the database, in place of those in
        memory. When that fails, the ones in memory stay as they are."""
        async with get_async_db_context() as db:
            backends = await crud.get_all_backends(db=db)
            nodes = await crud.get_all_nodes(db=db)

        # Create sidecar clients per node
        sidecar_clients = {
            node.id: SidecarClient(
                node.sidecar_url,
                timeout=self._settings.sidecar_timeout,
                sidecar_key=node.sidecar_key,
            )
            for node in nodes
            if node.sidecar_url
        }

        # Create adapters and build node-backend mappings
        adapters = {b.id: self._create_adapter(b) for b in backends}
        node_backends: Dict[int, set] = {}
        gpu_indices: Dict[int, Optional[list]] = {}
        for backend in backends:
            if backend.node_id:
                node_backends.setdefault(backend.node_id, set()).add(backend.id)
                gpu_indices[backend.id] = backend.gpu_indices

        self._adapters = adapters
        self._sidecar_clients = sidecar_clients
        self._node_backends = node_backends
        self._backend_gpu_indices = gpu_indices
        self._node_sidecar_data = {}

        logger.info(
            "loaded_backends",
            count=len(backends),
            nodes=len(nodes),
            sidecar_count=len(self._sidecar_clients),
        )

    async def _reload_registry(self) -> None:
        """Reload all backends/nodes from DB when another worker has mutated the registry."""
        async with self._lock:
            old = [*self._adapters.values(), *self._sidecar_clients.values()]
            await self._load_backends_from_db()
        for client in old:
            await client.close()

    async def _bump_registry_version(self) -> None:
        """Bump the registry version so other workers know to reload."""
        async with get_async_db_context() as db:
            await crud.bump_registry_version(db)
            await db.commit()
        self._registry_version += 1

    async def _poll_loop(self) -> None:
        """Background polling loop with adaptive intervals for troubled backends."""
        # Fast startup polls — run 2 immediate full polls so backends/nodes
        # are marked healthy within seconds of a restart instead of waiting
        # for the normal 30-second cycle.
        for i in range(2):
            try:
                logger.info("startup_fast_poll", attempt=i + 1, total=2)
                await self._poll_all_backends()
            except Exception as e:
                logger.warning("startup_fast_poll_error", attempt=i + 1, error=str(e))
            if i == 0:
                await asyncio.sleep(5)

        import time as _time
        last_full_poll = _time.monotonic()
        while True:
            try:
                # Check if another worker mutated the registry
                try:
                    async with get_async_db_context() as db:
                        db_version = await crud.get_registry_version(db)
                    if db_version != self._registry_version:
                        logger.info(
                            "registry_version_changed",
                            old=self._registry_version,
                            new=db_version,
                        )
                        await self._reload_registry()
                        # Only now: after a failure the next round tries again.
                        self._registry_version = db_version
                except Exception as e:
                    logger.warning("registry_reload_failed", error=str(e))

                # Refresh model alias cache periodically
                try:
                    await self.load_alias_cache()
                except Exception as e:
                    logger.debug("alias_cache_refresh_error", error=str(e))

                now = datetime.now(timezone.utc)

                # Clean up expired fast-poll entries
                self._fast_poll_backends = {
                    bid: until
                    for bid, until in self._fast_poll_backends.items()
                    if now < until
                }

                # Fast-poll troubled backends at the fast interval
                if self._fast_poll_backends:
                    fast_tasks = [
                        self._check_backend_health(bid)
                        for bid in self._fast_poll_backends
                    ]
                    await self._gather_bounded(fast_tasks)

                # Determine sleep interval
                if self._fast_poll_backends:
                    interval = self._settings.backend_adaptive_poll_fast_interval
                else:
                    interval = self._settings.backend_poll_interval

                await asyncio.sleep(interval)

                # Full poll on normal interval
                import time as _time
                elapsed = _time.monotonic() - last_full_poll
                if elapsed >= self._settings.backend_poll_interval:
                    await self._poll_all_backends()
                    last_full_poll = _time.monotonic()

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("poll_loop_error", error=str(e))

    async def _gather_bounded(self, coros) -> None:
        """Run poll coroutines with bounded concurrency.

        Each backend health check opens a DB session; an unbounded gather over
        every backend opens a connection per backend at once, which — across N
        uvicorn workers each polling — can exhaust MariaDB's max_connections.
        Bounding it keeps peak connections proportional to the concurrency
        limit, not the backend count, while still checking every backend.
        """
        limit = max(1, getattr(self._settings, "backend_poll_concurrency", 8))
        sem = asyncio.Semaphore(limit)

        async def _run(coro):
            async with sem:
                return await coro

        await asyncio.gather(*(_run(c) for c in coros), return_exceptions=True)

    async def _poll_all_backends(self) -> None:
        """Poll all nodes' sidecars and all backends concurrently."""
        async with self._lock:
            node_ids = list(self._sidecar_clients.keys())
            backend_ids = list(self._adapters.keys())

        # Run sidecar collection and backend health checks concurrently.
        # Backend health checks hit the backend directly (GET /api/tags or
        # /health) and don't depend on sidecar data, so there's no need
        # to wait for Phase A before starting Phase B.
        all_tasks = []

        # Phase A: sidecar telemetry per node
        for nid in node_ids:
            all_tasks.append(self._collect_node_telemetry(nid))

        # Phase B: backend health checks
        for bid in backend_ids:
            all_tasks.append(self._check_backend_health(bid))

        await self._gather_bounded(all_tasks)

        # Most of the fleet failing for the same LOCAL reason in one sweep is a
        # single fault on this host, not N independent backend failures. Report
        # it once, with the detail an operator needs to look in the right place
        # — during the 2026-09-18 DNS outage the logs said 59 backends and 14
        # nodes were down, which sent the investigation to the cluster instead
        # of to the gateway's own resolver.
        if backend_ids and self._sweep_local_faults:
            affected = len(self._sweep_local_faults)
            if affected / len(backend_ids) >= 0.5:
                logger.error(
                    "fleet_local_fault",
                    affected=affected,
                    total=len(backend_ids),
                    detail=(
                        "health checks failed for a local reason (DNS or "
                        "network) across most of the fleet — suspect this "
                        "host's connectivity, not the backends"
                    ),
                )

    async def _check_backend_health(self, backend_id: int) -> None:
        """Check health of a single backend."""
        adapter = self._adapters.get(backend_id)
        if not adapter:
            return

        try:
            health = await adapter.health_check()

            # A failure this host caused — name resolution, local network — is
            # not the backend's fault and must not be charged as a strike.
            # On 2026-09-18 a campus DNS outage made every health check fail;
            # each backend took three strikes (burned in ~30s, because live
            # request failures arm adaptive fast-poll) and all 59 were marked
            # UNHEALTHY, so every request got model_unavailable while every GPU
            # node was healthy and serving the whole time. Leave status alone
            # and let the live circuit breaker catch genuinely sick backends.
            if (
                not health.is_healthy
                and health.error_kind in LOCAL_FAULT_KINDS
                and not self._settings.backend_local_fault_trips_health
            ):
                self._sweep_local_faults.add(backend_id)
                logger.warning(
                    "backend_health_local_fault",
                    backend_id=backend_id,
                    error_kind=health.error_kind,
                    error=health.error_message,
                )
                return

            self._sweep_local_faults.discard(backend_id)
            if health.is_healthy:
                self._unhealthy_logged.pop(backend_id, None)

            # Update database
            async with get_async_db_context() as db:
                if health.is_healthy:
                    # Don't overwrite admin-set statuses (DISABLED, DRAINING)
                    current = await crud.get_backend_by_id(db, backend_id)
                    next_status = health_status_transition(
                        current.status if current else None, True, 0,
                        self._settings.backend_unhealthy_threshold,
                    )
                    if next_status is not None:
                        await crud.update_backend_status(
                            db=db,
                            backend_id=backend_id,
                            status=next_status,
                        )

                    # If circuit was open/half-open, close it on successful health check
                    cb = self._circuit_breakers.get(backend_id)
                    if cb and (cb.is_open or cb.is_half_open):
                        cb.live_failure_count = 0
                        cb.circuit_open_until = None
                        cb.last_failure_time = None
                        await crud.update_backend_circuit_breaker(
                            db=db,
                            backend_id=backend_id,
                            live_failure_count=0,
                            circuit_open_until=None,
                        )
                        self._fast_poll_backends.pop(backend_id, None)
                        logger.info("circuit_breaker_closed_by_health_check", backend_id=backend_id)
                else:
                    # Check consecutive failures
                    backend = await crud.get_backend_by_id(db, backend_id)
                    if backend:
                        failures = backend.consecutive_failures + 1
                        next_status = health_status_transition(
                            backend.status, False, failures,
                            self._settings.backend_unhealthy_threshold,
                        )
                        if next_status is not None:
                            # Failed requests or a discovery may have set the status
                            # already, without a reason in the log.
                            reason = health.error_message or f"HTTP {health.status_code}"
                            if self._unhealthy_logged.get(backend_id) != reason:
                                self._unhealthy_logged[backend_id] = reason
                                logger.warning(
                                    "backend_unhealthy",
                                    backend_id=backend_id,
                                    name=backend.name,
                                    error=reason,
                                )
                            await crud.update_backend_status(
                                db=db,
                                backend_id=backend_id,
                                status=next_status,
                            )
                        elif backend.status not in ADMIN_SET_STATUSES:
                            # Increment failure count but don't mark unhealthy yet
                            backend.consecutive_failures = failures
                            await db.flush()

            # Get telemetry if healthy
            if health.is_healthy:
                # Auto-discover if no capabilities stored yet — run in
                # background so the health status update is not delayed by
                # model enumeration (which can be slow for Ollama backends
                # with many models).
                # A slow one is still running at the next poll: one is enough.
                if backend_id not in self._capabilities and backend_id not in self._first_discoveries:
                    self._first_discoveries.add(backend_id)
                    asyncio.create_task(self._first_discovery(backend_id))
                await self._collect_telemetry(backend_id)

        except Exception as e:
            logger.warning(
                "health_check_error",
                backend_id=backend_id,
                error=str(e),
            )

    async def _first_discovery(self, backend_id: int) -> None:
        try:
            await self._discover_backend(backend_id)
        finally:
            self._first_discoveries.discard(backend_id)

    async def _discover_backend(self, backend_id: int) -> None:
        """Discover a backend's capabilities, concurrency-bounded.

        Thin wrapper so the (many, fire-and-forget) discovery tasks a fresh
        worker spawns can't all hit the DB at once — see _discover_sem.
        """
        if backend_id not in self._adapters:
            return
        async with self._discover_sem:
            await self._discover_backend_impl(backend_id)

    async def _discover_backend_impl(self, backend_id: int) -> None:
        """Discover capabilities for a backend."""
        adapter = self._adapters.get(backend_id)
        if not adapter:
            return

        try:
            caps = await adapter.discover_capabilities()

            async with self._lock:
                if self._adapters.get(backend_id) is not adapter:
                    # Replaced meanwhile, by a new address or a reload, and its client
                    # closed: the answers may be another server's, or incomplete. The
                    # next health check asks again.
                    self._capabilities.pop(backend_id, None)
                    return
                self._capabilities[backend_id] = caps

            # Update database with discovered info.  Retry on deadlock —
            # concurrent discovery tasks all upsert/delete models and can
            # collide on MariaDB row locks.
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    async with get_async_db_context() as db:
                        backend = await crud.get_backend_by_id(db, backend_id)
                        if backend:
                            # Update backend version
                            backend.version = caps.engine_version

                            # Don't overwrite admin-set statuses (DISABLED, DRAINING)
                            if backend.status not in (
                                BackendStatus.DISABLED,
                                BackendStatus.DRAINING,
                            ):
                                if caps.is_healthy:
                                    backend.status = BackendStatus.HEALTHY
                                else:
                                    backend.status = BackendStatus.UNHEALTHY

                            await db.flush()

                            # Update models
                            discovered_names = []
                            for model_info in caps.models:
                                if backend.engine == BackendEngine.DIFFUSION:
                                    modality = Modality.IMAGE_GENERATION
                                elif backend.engine == BackendEngine.VIDEO:
                                    modality = Modality.VIDEO_GENERATION
                                elif backend.engine == BackendEngine.MESH:
                                    modality = Modality.MESH_GENERATION
                                elif backend.engine == BackendEngine.TTS:
                                    # Kokoro advertises tts-1 / tts-1-hd / kokoro
                                    modality = Modality.TTS
                                elif backend.engine == BackendEngine.STT:
                                    # speaches advertises the whisper CT2 model
                                    # and silero_vad_v5
                                    modality = Modality.STT
                                elif model_info.supports_multimodal:
                                    modality = Modality.MULTIMODAL
                                elif "rerank" in model_info.name.lower():
                                    modality = Modality.RERANKING
                                elif "embed" in model_info.name.lower():
                                    modality = Modality.EMBEDDING
                                else:
                                    modality = Modality.CHAT

                                # Serialize capabilities list to JSON string for DB
                                caps_json = None
                                if model_info.capabilities:
                                    caps_json = json.dumps(model_info.capabilities)

                                await crud.upsert_model(
                                    db=db,
                                    backend_id=backend_id,
                                    name=model_info.name,
                                    modality=modality,
                                    context_length=model_info.context_length,
                                    fallback_context_length=model_info.fallback_context_length,
                                    supports_multimodal=model_info.supports_multimodal,
                                    supports_thinking=model_info.supports_thinking,
                                    supports_tools=model_info.supports_tools,
                                    supports_structured_output=model_info.supports_structured_output,
                                    is_loaded=model_info.is_loaded,
                                    quantization=model_info.quantization,
                                    model_format=model_info.model_format,
                                    capabilities_json=caps_json,
                                    embedding_length=model_info.embedding_length,
                                    head_count=model_info.head_count,
                                    layer_count=model_info.layer_count,
                                    feed_forward_length=model_info.feed_forward_length,
                                    parent_model=model_info.parent_model,
                                    model_max_context=model_info.model_max_context,
                                )
                                discovered_names.append(model_info.name)

                            # Remove models no longer present on this backend
                            if discovered_names:
                                removed = await crud.remove_stale_models(
                                    db, backend_id, discovered_names
                                )
                                if removed:
                                    logger.info(
                                        "stale_models_removed",
                                        backend_id=backend_id,
                                        count=removed,
                                    )
                    break  # success
                except Exception as db_err:
                    if "Deadlock" in str(db_err) and attempt < max_retries - 1:
                        logger.debug(
                            "discovery_deadlock_retry",
                            backend_id=backend_id,
                            attempt=attempt + 1,
                        )
                        await asyncio.sleep(0.5 * (attempt + 1))
                        continue
                    raise

            logger.info(
                "backend_discovered",
                backend_id=backend_id,
                models=len(caps.models),
                version=caps.engine_version,
            )

        except Exception as e:
            logger.warning(
                "discovery_error",
                backend_id=backend_id,
                error=str(e),
            )

    async def _record_node_poll_failure(self, node_id: int, reason: str) -> None:
        """Count a failed sidecar poll; mark the node OFFLINE only at threshold.

        A single failed poll used to flip a node OFFLINE immediately, so one
        blip marked all 14 nodes down at once (2026-09-18). Node status does
        not affect routing — get_healthy_backends filters on backend status
        alone — but it drives the admin UI and alerting, and reporting a
        fleet-wide hardware failure that is not happening sends an operator to
        the wrong place during an incident.
        """
        failures = self._node_failures.get(node_id, 0) + 1
        self._node_failures[node_id] = failures
        threshold = max(1, getattr(self._settings, "node_unhealthy_threshold", 3))

        if failures < threshold:
            logger.debug(
                "node_poll_failed",
                node_id=node_id,
                reason=reason,
                failures=failures,
                threshold=threshold,
            )
            return

        logger.warning(
            "node_marked_offline",
            node_id=node_id,
            reason=reason,
            failures=failures,
        )
        try:
            async with get_async_db_context() as db:
                await crud.update_node_status(db, node_id, NodeStatus.OFFLINE)
        except Exception:
            pass

    async def _collect_node_telemetry(self, node_id: int) -> None:
        """Phase A: Poll sidecar once per node, upsert GPU devices, store telemetry."""
        sidecar_client = self._sidecar_clients.get(node_id)
        if not sidecar_client:
            return

        sidecar_data: Optional[SidecarResponse] = None
        try:
            sidecar_data = await sidecar_client.get_gpu_info()
        except Exception as e:
            logger.debug("sidecar_collect_error", node_id=node_id, error=str(e))
            await self._record_node_poll_failure(node_id, "exception")
            self._node_sidecar_data[node_id] = None
            return

        # Cache for backend telemetry phase
        self._node_sidecar_data[node_id] = sidecar_data

        if not sidecar_data:
            logger.warning("sidecar_no_response", node_id=node_id)
            await self._record_node_poll_failure(node_id, "no_response")
            return

        # A successful poll clears the streak.
        self._node_failures.pop(node_id, None)

        if not sidecar_data.gpus:
            logger.warning("sidecar_no_gpus", node_id=node_id, gpu_count=sidecar_data.gpu_count)
            return

        try:
            async with get_async_db_context() as db:
                # Update node hardware info and status
                server_power = None
                if sidecar_data.server_power and sidecar_data.server_power.instantaneous_watts:
                    server_power = sidecar_data.server_power.instantaneous_watts

                # Fallback: if IPMI DCMI is unavailable or returns 0, use GPU power sum
                if not server_power:
                    gpu_fallback = sum(
                        g.power_draw_watts for g in sidecar_data.gpus
                        if g.power_draw_watts is not None
                    )
                    if gpu_fallback > 0:
                        server_power = int(gpu_fallback)

                await crud.update_node_hardware(
                    db, node_id,
                    gpu_count=sidecar_data.gpu_count,
                    driver_version=sidecar_data.driver_version,
                    cuda_version=sidecar_data.cuda_version,
                    sidecar_version=sidecar_data.sidecar_version,
                    server_power_watts=server_power,
                )
                await crud.update_node_status(db, node_id, NodeStatus.ONLINE)

                # Upsert GPU devices and store per-GPU telemetry
                for gpu in sidecar_data.gpus:
                    device = await crud.upsert_gpu_device(
                        db=db,
                        node_id=node_id,
                        gpu_index=gpu.index,
                        uuid=gpu.uuid,
                        name=gpu.name,
                        pci_bus_id=gpu.pci_bus_id,
                        compute_capability=gpu.compute_capability,
                        memory_total_gb=gpu.memory_total_gb,
                        power_limit_watts=gpu.power_limit_watts,
                    )

                    await crud.create_gpu_device_telemetry(
                        db=db,
                        gpu_device_id=device.id,
                        utilization_gpu=gpu.utilization_gpu,
                        utilization_memory=gpu.utilization_memory,
                        memory_used_gb=gpu.memory_used_gb,
                        memory_free_gb=gpu.memory_free_gb,
                        temperature_gpu=gpu.temperature_gpu,
                        temperature_memory=gpu.temperature_memory,
                        power_draw_watts=gpu.power_draw_watts,
                        fan_speed_percent=gpu.fan_speed_percent,
                        clock_sm_mhz=gpu.clock_sm_mhz,
                        clock_memory_mhz=gpu.clock_memory_mhz,
                    )

                # Store node-level power telemetry (time-series)
                gpu_power_total = sum(
                    g.power_draw_watts for g in sidecar_data.gpus
                    if g.power_draw_watts is not None
                ) or None
                await crud.create_node_telemetry(
                    db=db,
                    node_id=node_id,
                    server_power_watts=server_power,
                    gpu_power_watts=gpu_power_total,
                )

        except Exception as e:
            logger.debug("node_telemetry_store_error", node_id=node_id, error=str(e))

    async def _collect_telemetry(self, backend_id: int) -> None:
        """Phase B: Collect per-backend telemetry, enriched with assigned GPU data."""
        adapter = self._adapters.get(backend_id)
        if not adapter:
            return

        try:
            snapshot = await adapter.get_telemetry(backend_id)

            # Look up node sidecar data for GPU enrichment
            gpu_indices = self._backend_gpu_indices.get(backend_id)
            node_id = None
            for nid, bids in self._node_backends.items():
                if backend_id in bids:
                    node_id = nid
                    break

            sidecar_data = self._node_sidecar_data.get(node_id) if node_id else None

            # Enrich snapshot with this backend's assigned GPU subset
            if sidecar_data and sidecar_data.gpus:
                # Filter to assigned GPUs only
                if gpu_indices is not None:
                    gpus = [g for g in sidecar_data.gpus if g.index in gpu_indices]
                else:
                    gpus = sidecar_data.gpus

                # Average utilization across assigned GPUs
                utils = [g.utilization_gpu for g in gpus if g.utilization_gpu is not None]
                if utils:
                    snapshot.gpu_utilization = sum(utils) / len(utils)
                # Sum memory across assigned GPUs
                mem_used = [g.memory_used_gb for g in gpus if g.memory_used_gb is not None]
                mem_total = [g.memory_total_gb for g in gpus if g.memory_total_gb is not None]
                if mem_used:
                    snapshot.gpu_memory_used_gb = sum(mem_used)
                if mem_total:
                    snapshot.gpu_memory_total_gb = sum(mem_total)
                # Average temperature
                temps = [g.temperature_gpu for g in gpus if g.temperature_gpu is not None]
                if temps:
                    snapshot.gpu_temperature = sum(temps) / len(temps)

            async with self._lock:
                self._telemetry[backend_id] = snapshot

            # Store backend telemetry snapshot
            async with get_async_db_context() as db:
                # Compute aggregate power/fan from assigned GPUs
                total_power = None
                avg_fan = None
                avg_temp = None
                if sidecar_data and sidecar_data.gpus:
                    if gpu_indices is not None:
                        gpus = [g for g in sidecar_data.gpus if g.index in gpu_indices]
                    else:
                        gpus = sidecar_data.gpus
                    powers = [g.power_draw_watts for g in gpus if g.power_draw_watts is not None]
                    fans = [g.fan_speed_percent for g in gpus if g.fan_speed_percent is not None]
                    temps = [g.temperature_gpu for g in gpus if g.temperature_gpu is not None]
                    if powers:
                        total_power = sum(powers)
                    if fans:
                        avg_fan = sum(fans) / len(fans)
                    if temps:
                        avg_temp = sum(temps) / len(temps)

                await crud.create_telemetry_snapshot(
                    db=db,
                    backend_id=backend_id,
                    gpu_utilization=snapshot.gpu_utilization,
                    gpu_memory_used_gb=snapshot.gpu_memory_used_gb,
                    gpu_memory_total_gb=snapshot.gpu_memory_total_gb,
                    gpu_temperature=avg_temp,
                    gpu_power_draw_watts=total_power,
                    gpu_fan_speed_percent=avg_fan,
                    active_requests=snapshot.active_requests,
                    queued_requests=snapshot.queued_requests,
                    loaded_models=snapshot.loaded_models[:100],  # a row at every poll
                )

        except Exception as e:
            logger.debug(
                "telemetry_error",
                backend_id=backend_id,
                error=str(e),
            )

    # ------------------------------------------------------------------
    # Telemetry data retention cleanup
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # API key expiry maintenance (admin-configurable — Admin -> API Keys)
    # ------------------------------------------------------------------

    # Bounds on the admin-set interval so a typo can't spin the loop or park
    # it for a year.  5 min floor, 24 h ceiling.
    API_KEY_MAINT_MIN_INTERVAL = 300
    API_KEY_MAINT_MAX_INTERVAL = 86400
    API_KEY_MAINT_DEFAULT_INTERVAL = 3600
    API_KEY_MAINT_DEFAULT_GRACE_DAYS = 15

    async def _api_key_maintenance_loop(self) -> None:
        """Periodically mark overdue keys expired and prune unreferenced ones.

        Interval and grace come from app_config (apikey.maintenance.* ), read
        fresh each cycle so an admin change takes effect on the next tick.
        """
        logger.info("api_key_maintenance_loop_started")
        while True:
            interval = self.API_KEY_MAINT_DEFAULT_INTERVAL
            try:
                interval = await self._api_key_maintenance_interval()
                await asyncio.sleep(interval)
                await self.run_api_key_maintenance()
            except asyncio.CancelledError:
                logger.info("api_key_maintenance_loop_cancelled")
                break
            except Exception as e:
                logger.error("api_key_maintenance_loop_error", error=str(e))
                await asyncio.sleep(interval)

    async def _api_key_maintenance_interval(self) -> int:
        async with get_async_db_context() as db:
            raw = await crud.get_config_json(
                db, "apikey.maintenance.interval_seconds",
                self.API_KEY_MAINT_DEFAULT_INTERVAL,
            )
        try:
            val = int(raw)
        except (TypeError, ValueError):
            return self.API_KEY_MAINT_DEFAULT_INTERVAL
        return max(self.API_KEY_MAINT_MIN_INTERVAL,
                   min(self.API_KEY_MAINT_MAX_INTERVAL, val))

    async def run_api_key_maintenance(self) -> dict:
        """One maintenance pass: flip overdue keys to expired, then prune
        unreferenced expired keys past the grace period.  Grace 0 = never
        prune (status flip still runs).  Returns a small summary; also used by
        the admin "Run now" button.
        """
        async with get_async_db_context() as db:
            grace = await crud.get_config_json(
                db, "apikey.maintenance.prune_grace_days",
                self.API_KEY_MAINT_DEFAULT_GRACE_DAYS,
            )
            try:
                grace = int(grace)
            except (TypeError, ValueError):
                grace = self.API_KEY_MAINT_DEFAULT_GRACE_DAYS

            expired = await crud.expire_overdue_api_keys(db)
            # grace <= 0 means "never hard-delete" — keep every row, just flip.
            deleted = (
                await crud.delete_expired_api_keys(db, grace_days=grace)
                if grace > 0 else 0
            )
        if expired or deleted:
            logger.info(
                "api_key_expiry_maintenance",
                marked_expired=expired,
                deleted_unreferenced=deleted,
                grace_days=grace,
            )

        # Expiry reminder emails (opt-in; no-op unless enabled + SMTP set).
        # Own session so an SMTP hiccup can't roll back the status/prune above.
        reminders = {}
        try:
            from backend.app.services.api_key_reminders import send_expiry_reminders
            async with get_async_db_context() as rdb:
                reminders = await send_expiry_reminders(rdb)
        except Exception as e:
            logger.error("api_key_reminder_error", error=str(e))

        return {
            "marked_expired": expired,
            "deleted_unreferenced": deleted,
            "grace_days": grace,
            "reminders": reminders,
        }

    # ------------------------------------------------------------------
    # Model auto-enrichment
    # ------------------------------------------------------------------

    async def _enrich_loop(self) -> None:
        """Periodically enrich models that have no description."""
        # Wait for backends to be discovered first
        await asyncio.sleep(90)
        while True:
            try:
                await self._enrich_models()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("enrich_loop_error", error=str(e))
            try:
                await asyncio.sleep(120)
            except asyncio.CancelledError:
                break

    async def _enrich_models(self) -> None:
        """Find models with no description and auto-generate one."""
        # Lazy import to avoid circular imports through telemetry package init
        from backend.app.services.model_enrichment import enrich_model_description

        async with get_async_db_context() as db:
            # Check if auto-enrichment is enabled
            auto_enrich = await crud.get_config_json(db, "catalog.auto_enrich", False)
            if not auto_enrich:
                return

            # Cross-worker lock: only one uvicorn worker runs enrichment per cycle.
            # Uses an atomic conditional UPDATE so exactly one worker wins the race.
            from sqlalchemy import update as sa_update, text
            import json as _json
            now = datetime.now(timezone.utc)
            now_iso = now.isoformat()
            lock_ts = await crud.get_config_json(db, "catalog.enrich_lock", None)
            if lock_ts:
                try:
                    last_run = datetime.fromisoformat(lock_ts)
                    if (now - last_run).total_seconds() < 90:
                        return  # Another worker is handling this cycle
                except (ValueError, TypeError):
                    pass  # Stale/corrupt lock — proceed and overwrite

            # Atomic claim: UPDATE ... WHERE value = <old_value>
            # Only one worker's UPDATE will match the old value; the rest get rowcount=0.
            old_json = _json.dumps(lock_ts) if lock_ts else _json.dumps(None)
            new_json = _json.dumps(now_iso)
            from backend.app.db.models import AppConfig
            result = await db.execute(
                sa_update(AppConfig)
                .where(AppConfig.key == "catalog.enrich_lock", AppConfig.value == old_json)
                .values(value=new_json)
            )
            if result.rowcount == 0:
                # Either another worker claimed it, or the row doesn't exist yet — try insert
                try:
                    await crud.set_config(db, "catalog.enrich_lock", now_iso)
                except Exception:
                    return  # Another worker beat us to the insert
            await db.commit()

            enrich_model = await crud.get_config_json(db, "catalog.enrich_model", "")
            enrich_api_key = await crud.get_config_json(db, "catalog.enrich_api_key", "")
            brave_api_key = await crud.get_config_json(db, "catalog.brave_api_key", "")

            if not enrich_model or not enrich_api_key:
                return

            models = await crud.get_models_needing_enrichment(db, limit=3)
            if not models:
                return

            logger.info("enriching_models", count=len(models),
                        names=[m.name for m in models])

        for model in models:
            try:
                # Check the description cache first
                cached = None
                async with get_async_db_context() as db:
                    cached = await crud.get_cached_description(db, model.name)

                if cached:
                    async with get_async_db_context() as db:
                        count = await crud.set_model_description_by_name(
                            db, model.name, cached
                        )
                        await db.commit()
                    logger.info("model_enriched_from_cache", model=model.name,
                                rows_updated=count)
                    continue

                metadata = {
                    "family": model.family,
                    "parameter_count": model.parameter_count,
                    "quantization": model.quantization,
                    "context_length": model.context_length,
                    "capabilities": model.capabilities,
                    "supports_thinking": model.supports_thinking,
                    "supports_multimodal": model.supports_multimodal,
                }
                enrichment = await enrich_model_description(
                    model_name=model.name,
                    model_metadata=metadata,
                    enrich_model=enrich_model,
                    api_key=enrich_api_key,
                    brave_api_key=brave_api_key or None,
                )
                description = enrichment.get("description")
                hf_url = enrichment.get("huggingface_url")
                if description:
                    async with get_async_db_context() as db:
                        count = await crud.set_model_description_by_name(
                            db, model.name, description
                        )
                        await crud.set_cached_description(db, model.name, description)
                        # Persist HuggingFace URL if discovered and not already set
                        if hf_url and not model.huggingface_url:
                            await crud.update_model_overrides_by_name(
                                db, model.name, {"huggingface_url": hf_url}
                            )
                        await db.commit()
                    logger.info("model_enriched", model=model.name,
                                rows_updated=count, huggingface_url=hf_url)
                else:
                    logger.warning("model_enrichment_failed", model=model.name,
                                   reason="empty_response")
            except Exception as e:
                logger.error("model_enrichment_error", model=model.name, error=str(e))

            # Rate-limit between models
            await asyncio.sleep(5)


# Global registry instance
_registry: Optional[BackendRegistry] = None


def get_registry() -> BackendRegistry:
    """Get the global registry instance."""
    global _registry
    if _registry is None:
        _registry = BackendRegistry()
    return _registry


async def init_registry() -> BackendRegistry:
    """Initialize and start the global registry."""
    registry = get_registry()
    await registry.start()
    return registry


async def shutdown_registry() -> None:
    """Shutdown the global registry."""
    global _registry
    if _registry:
        await _registry.stop()
        _registry = None
