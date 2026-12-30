"""Authoritative model catalog, runtime reconciliation, and supervisor sync."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from asr_contracts.supervisor import CatalogSyncResponse
from asr_gateway.audit import AuditService
from asr_gateway.capabilities import tasks_for_capabilities
from asr_gateway.control_store import ControlStore, StoredModel
from asr_gateway.job_manager import JobManager
from asr_gateway.job_store import JobStatus, JobStore
from asr_gateway.manifest import (
    ADAPTERS,
    Manifest,
    ManifestError,
    ModelEntry,
    ModelRegistry,
    validate_manifest,
)
from asr_gateway.model_discovery import (
    DiscoveryScan,
    SnapshotScan,
    default_gpu_utilization,
    scan_models_directory,
)
from asr_gateway.scheduler import SchedulerRegistry
from asr_gateway.supervisor_client import (
    SupervisorCatalogRejected,
    SupervisorUnavailable,
)
from asr_gateway.worker_router import WorkerRouter

logger = logging.getLogger("asr_gateway.catalog")


class CatalogError(Exception):
    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        code: str = "catalog_error",
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.code = code
        self.details = details


@dataclass
class CatalogSyncState:
    generation: int = 0
    synchronized: bool = True
    last_error: str | None = None
    last_attempt_at: float | None = None
    last_success_at: float | None = None

    def public_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "synchronized": self.synchronized,
            "last_error": self.last_error,
            "last_attempt_at": self.last_attempt_at,
            "last_success_at": self.last_success_at,
        }


@dataclass
class ImportPreview:
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    updated: list[dict[str, Any]] = field(default_factory=list)
    removed_from_toml: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    models: list[dict[str, Any]] = field(default_factory=list)
    allow_gpu_oversubscription: bool = False
    candidate_models: list[StoredModel] = field(default_factory=list, repr=False)

    def public_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": self.errors,
            "warnings": self.warnings,
            "changes": {
                "added": self.added,
                "updated": self.updated,
                "removed_from_toml": self.removed_from_toml,
                "unchanged": self.unchanged,
            },
            "models": self.models,
            "allow_gpu_oversubscription": self.allow_gpu_oversubscription,
        }


def model_entry_to_definition(entry: ModelEntry) -> dict[str, Any]:
    """Serialize a validated ModelEntry to a JSON/TOML-compatible table."""

    return {
        "id": entry.id,
        "aliases": list(entry.aliases),
        "adapter": entry.adapter,
        "path": str(entry.path) if entry.path is not None else None,
        "worker_url": entry.worker_url,
        "gpu_ids": list(entry.gpu_ids),
        "gpu_memory_utilization": entry.gpu_memory_utilization,
        "tensor_parallel_size": entry.tensor_parallel_size,
        "preload": entry.preload,
        "idle_ttl_seconds": entry.idle_ttl_seconds,
        "chunk_max_seconds": entry.chunk_max_seconds,
        "languages": list(entry.languages),
        "capabilities": dict(entry.capabilities),
        "worker_concurrency": entry.worker_concurrency,
        "adapter_options": dict(entry.adapter_options),
    }


def manifest_to_payload(manifest: Manifest) -> dict[str, Any]:
    return {
        "allow_gpu_oversubscription": manifest.allow_gpu_oversubscription,
        "models": [
            {
                **model_entry_to_definition(entry),
                "enabled": entry.enabled,
            }
            for entry in manifest.models
        ],
    }


def stored_models_to_manifest(
    models: list[StoredModel], *, allow_gpu_oversubscription: bool
) -> Manifest:
    raw_models: list[dict[str, Any]] = []
    for model in models:
        definition = dict(model.definition)
        definition["id"] = model.id
        definition["enabled"] = model.enabled
        raw_models.append(definition)
    try:
        return Manifest.model_validate(
            {
                "allow_gpu_oversubscription": allow_gpu_oversubscription,
                "models": raw_models,
            }
        )
    except ManifestError as exc:  # pragma: no cover - stored data is validated
        raise CatalogError(
            500,
            f"stored model catalog is invalid: {exc}",
            code="catalog_corrupt",
        ) from None


def load_initial_manifest(store: ControlStore, settings_manifest: Manifest) -> Manifest:
    """Seed an empty control database from models.toml and return active models."""

    definitions = [
        {**model_entry_to_definition(entry), "enabled": entry.enabled}
        for entry in settings_manifest.models
    ]
    seeded = store.seed_models(definitions)
    if seeded:
        store.set_meta(
            "allow_gpu_oversubscription",
            "true" if settings_manifest.allow_gpu_oversubscription else "false",
        )
    return stored_models_to_manifest(
        store.list_models(),
        allow_gpu_oversubscription=store.allow_gpu_oversubscription(),
    )


def parse_import_toml(text: str) -> Manifest:
    import tomllib

    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise CatalogError(
            422,
            f"The uploaded model manifest is not valid TOML: {exc}",
            code="invalid_manifest",
        ) from None
    try:
        return Manifest.model_validate(raw)
    except ManifestError as exc:
        raise CatalogError(422, str(exc), code="invalid_manifest") from None


DISCOVERY_META_KEY = "model_discovery_state"
DISCOVERY_STATE_VERSION = 1
DISCOVERY_MIN_UTILIZATION_BP = 100


def _basis_points(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return max(0, min(10000, int(round(float(value) * 10000))))


def _gpu_usage(
    models: list[StoredModel], *, exclude_id: str | None = None
) -> dict[int, int]:
    usage: dict[int, int] = {}
    for model in models:
        if not model.enabled or model.id == exclude_id:
            continue
        definition = model.definition
        raw_ids = definition.get("gpu_ids") or []
        utilization = _basis_points(definition.get("gpu_memory_utilization", 0.0))
        if not isinstance(raw_ids, list):
            continue
        for gpu_id in raw_ids:
            if isinstance(gpu_id, bool) or not isinstance(gpu_id, int) or gpu_id < 0:
                continue
            usage[gpu_id] = usage.get(gpu_id, 0) + utilization
    return usage


def _allocate_gpu(
    models: list[StoredModel],
    desired_utilization: float,
    *,
    exclude_id: str | None = None,
    preferred_gpu_ids: list[int] | None = None,
) -> tuple[list[int], float]:
    desired_bp = max(1, _basis_points(desired_utilization))
    usage = _gpu_usage(models, exclude_id=exclude_id)
    preferred = [gpu for gpu in (preferred_gpu_ids or [0]) if gpu >= 0]
    if not preferred:
        preferred = [0]
    candidates = sorted(set(preferred) | {0})
    for gpu_id in candidates:
        if 10000 - usage.get(gpu_id, 0) >= desired_bp:
            return [gpu_id], desired_bp / 10000.0
    available = sorted(
        (
            (gpu_id, 10000 - used)
            for gpu_id, used in usage.items()
            if 10000 - used >= DISCOVERY_MIN_UTILIZATION_BP
        ),
        key=lambda item: (-item[1], item[0]),
    )
    if available:
        gpu_id, remaining = available[0]
        return [gpu_id], min(desired_bp, remaining) / 10000.0
    next_gpu = max(set(usage) | set(candidates)) + 1
    return [next_gpu], desired_bp / 10000.0


def _discovered_definition(
    snapshot: SnapshotScan,
    *,
    gpu_ids: list[int],
    gpu_memory_utilization: float,
) -> dict[str, Any]:
    assert snapshot.model_id is not None
    adapter = snapshot.adapter
    assert adapter is not None
    return {
        "id": snapshot.model_id,
        "aliases": [],
        "adapter": adapter,
        "path": str(snapshot.path.resolve()),
        "worker_url": None,
        "gpu_ids": list(gpu_ids),
        "gpu_memory_utilization": gpu_memory_utilization,
        "tensor_parallel_size": 1,
        "preload": False,
        "idle_ttl_seconds": 900,
        "chunk_max_seconds": 30.0,
        "languages": list(snapshot.languages),
        "capabilities": dict(snapshot.capabilities),
        "worker_concurrency": 1,
        "adapter_options": dict(snapshot.adapter_options),
    }


def _decoded_discovery_state(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {
            "version": DISCOVERY_STATE_VERSION,
            "models_dir": None,
            "scanned_at": None,
            "directory_error": None,
            "snapshots": [],
            "tombstones": [],
        }
    try:
        decoded = json.loads(raw)
    except (TypeError, ValueError):
        decoded = None
    if not isinstance(decoded, dict):
        decoded = {}
    snapshots = decoded.get("snapshots")
    tombstones = decoded.get("tombstones")
    return {
        "version": DISCOVERY_STATE_VERSION,
        "models_dir": (
            decoded.get("models_dir")
            if isinstance(decoded.get("models_dir"), str)
            else None
        ),
        "scanned_at": decoded.get("scanned_at"),
        "directory_error": (
            decoded.get("directory_error")
            if isinstance(decoded.get("directory_error"), dict)
            else None
        ),
        "snapshots": (
            [entry for entry in snapshots if isinstance(entry, dict)]
            if isinstance(snapshots, list)
            else []
        ),
        "tombstones": (
            [entry for entry in tombstones if isinstance(entry, str)]
            if isinstance(tombstones, list)
            else []
        ),
    }


class CatalogService:
    def __init__(
        self,
        *,
        settings_manifest_path: Path,
        store: ControlStore,
        registry: ModelRegistry,
        schedulers: SchedulerRegistry,
        job_store: JobStore,
        job_manager: JobManager,
        worker_router: WorkerRouter,
        audit: AuditService,
        clock: Callable[[], float],
        supervisor_configured: bool,
        sync_interval_seconds: float = 1.0,
        max_queued_jobs_per_model: int = 100,
        retention_seconds: float = 7 * 24 * 60 * 60,
        models_dir: Path | None = None,
    ) -> None:
        self._manifest_path = settings_manifest_path
        self._store = store
        self._registry = registry
        self._schedulers = schedulers
        self._job_store = job_store
        self._job_manager = job_manager
        self._worker_router = worker_router
        self._audit = audit
        self._clock = clock
        self._supervisor_configured = supervisor_configured
        self._sync_interval = sync_interval_seconds
        self._max_queued_jobs_per_model = max_queued_jobs_per_model
        self._retention_seconds = retention_seconds
        self._models_dir = models_dir
        self._audit_expired_callback: Callable[[], Any] | None = None
        self._lock = asyncio.Lock()
        self._transitioning: set[str] = set()
        self._monitor_task: asyncio.Task[None] | None = None
        self._stopping = False
        self.sync_state = CatalogSyncState(
            generation=store.catalog_generation(),
            synchronized=not supervisor_configured,
        )

    @property
    def store(self) -> ControlStore:
        return self._store

    @property
    def models_dir(self) -> Path | None:
        return self._models_dir

    @property
    def transitioning(self) -> set[str]:
        return set(self._transitioning)

    def current_manifest(self) -> Manifest:
        return stored_models_to_manifest(
            self._store.list_models(),
            allow_gpu_oversubscription=self._store.allow_gpu_oversubscription(),
        )

    def current_payload(self) -> dict[str, Any]:
        return manifest_to_payload(self.current_manifest())

    def canonicalize_models(self, references: list[str] | None) -> list[str] | None:
        if references is None:
            return None
        mapping: dict[str, str] = {}
        for model in self._store.list_models():
            mapping[model.id] = model.id
            aliases = model.definition.get("aliases") or []
            for alias in aliases:
                if isinstance(alias, str):
                    mapping[alias] = model.id
        canonical: list[str] = []
        unknown: list[str] = []
        for raw in references:
            reference = raw.strip()
            if not reference:
                continue
            canonical_id = mapping.get(reference)
            if canonical_id is None:
                unknown.append(reference)
            elif canonical_id not in canonical:
                canonical.append(canonical_id)
        if unknown:
            raise ValueError(
                "unknown model reference(s): "
                + ", ".join(repr(item) for item in unknown)
            )
        return canonical

    # -- lifecycle --------------------------------------------------------

    async def start(self) -> None:
        if self._stopping:
            self._stopping = False
        await self.audit_expired_keys()
        if self._models_dir is not None:
            try:
                await self.rescan_models(
                    actor_label="system",
                    session_id=None,
                    reason="startup",
                    audit=True,
                )
            except CatalogError as exc:
                logger.warning(
                    "catalog.discovery.failed",
                    extra={
                        "event": "catalog.discovery.failed",
                        "error": exc.message,
                    },
                )
            except Exception:
                logger.exception(
                    "catalog.discovery.failed",
                    extra={"event": "catalog.discovery.failed"},
                )
        if self._supervisor_configured:
            await self._attempt_sync(reason="startup")
        if self._monitor_task is None:
            self._monitor_task = asyncio.create_task(
                self._monitor_loop(), name="asr-gateway-catalog-sync"
            )

    async def stop(self) -> None:
        self._stopping = True
        if self._monitor_task is not None:
            self._monitor_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._monitor_task
            self._monitor_task = None

    async def audit_expired_keys(self) -> None:
        if self._audit_expired_callback is not None:
            await asyncio.to_thread(self._audit_expired_callback)

    def set_audit_expired_callback(self, callback: Callable[[], Any]) -> None:
        self._audit_expired_callback = callback

    async def _monitor_loop(self) -> None:
        while not self._stopping:
            await asyncio.sleep(self._sync_interval)
            try:
                await self._monitor_tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "catalog.monitor.failed",
                    extra={"event": "catalog.monitor.failed"},
                )

    async def _monitor_tick(self) -> None:
        await self.audit_expired_keys()
        if not self._supervisor_configured:
            return
        try:
            readiness = await self._worker_router.control_plane_readiness()
            ready = readiness.ready
        except Exception:
            ready = False
        if not ready:
            self.sync_state.synchronized = False
            return
        current_generation = self._store.catalog_generation()
        if (
            not self.sync_state.synchronized
            or self.sync_state.generation != current_generation
        ):
            await self._attempt_sync(reason="recovery")

    async def _attempt_sync(self, *, reason: str) -> bool:
        manifest = self.current_manifest()
        generation = self._store.catalog_generation()
        try:
            await self._push_sync(manifest, generation, reason=reason)
        except CatalogError as exc:
            logger.warning(
                "catalog.sync.failed",
                extra={
                    "event": "catalog.sync.failed",
                    "reason": reason,
                    "error": exc.message,
                },
            )
            return False
        return True

    async def _push_sync(
        self, manifest: Manifest, generation: int, *, reason: str
    ) -> CatalogSyncResponse:
        self.sync_state.last_attempt_at = self._clock()
        if not self._supervisor_configured:
            self.sync_state.generation = generation
            self.sync_state.synchronized = True
            self.sync_state.last_error = None
            self.sync_state.last_success_at = self._clock()
            return CatalogSyncResponse(
                generation=generation,
                accepted=True,
                enabled_models=[m.id for m in manifest.models if m.enabled],
            )
        try:
            response = await self._worker_router.sync_catalog(
                generation,
                manifest_to_payload(manifest),
                reason=reason,
            )
        except SupervisorCatalogRejected as exc:
            self.sync_state.last_error = exc.message
            raise CatalogError(
                422,
                f"The supervisor rejected the model catalog: {exc.message}",
                code="catalog_rejected",
            ) from None
        except SupervisorUnavailable as exc:
            self.sync_state.synchronized = False
            self.sync_state.last_error = str(exc)
            raise CatalogError(
                503,
                "The worker supervisor is unavailable. No model changes were applied.",
                code="worker_unavailable",
            ) from None
        self.sync_state.generation = response.generation
        self.sync_state.synchronized = True
        self.sync_state.last_error = None
        self.sync_state.last_success_at = self._clock()
        return response

    # -- runtime state helpers -------------------------------------------

    def _set_registry_manifest(self, manifest: Manifest) -> None:
        self._registry.replace_models(manifest.models)

    async def _apply_runtime(self, manifest: Manifest) -> None:
        self._set_registry_manifest(manifest)
        self._schedulers.reconcile(manifest.models)
        enabled_ids = {entry.id for entry in manifest.models if entry.enabled}
        for model_id in list(self._schedulers.ids()):
            if model_id not in enabled_ids:
                await self._schedulers.retire(model_id)

    async def _commit_candidate(
        self,
        candidate_models: list[StoredModel],
        *,
        allow_gpu_oversubscription: bool,
        generation: int,
        reason: str,
    ) -> Manifest:
        candidate_manifest = stored_models_to_manifest(
            candidate_models,
            allow_gpu_oversubscription=allow_gpu_oversubscription,
        )
        await self._push_sync(candidate_manifest, generation, reason=reason)
        self._store.replace_models(
            candidate_models,
            allow_gpu_oversubscription=allow_gpu_oversubscription,
        )
        committed_generation = self._store.bump_catalog_generation()
        self.sync_state.generation = committed_generation
        committed = self.current_manifest()
        await self._apply_runtime(committed)
        return committed

    def _candidate_models(
        self, manifest: Manifest, existing: list[StoredModel] | None = None
    ) -> list[StoredModel]:
        current = {model.id: model for model in (existing or self._store.list_models())}
        timestamp = self._clock()
        result: list[StoredModel] = []
        for position, entry in enumerate(manifest.models):
            previous = current.get(entry.id)
            result.append(
                StoredModel(
                    id=entry.id,
                    position=position,
                    definition=model_entry_to_definition(entry),
                    enabled=entry.enabled,
                    in_toml=previous.in_toml if previous is not None else True,
                    source_enabled=(
                        previous.source_enabled
                        if previous is not None
                        else entry.enabled
                    ),
                    updated_at=(
                        previous.updated_at
                        if previous is not None
                        and previous.definition == model_entry_to_definition(entry)
                        and previous.enabled == entry.enabled
                        else timestamp
                    ),
                )
            )
        return result

    def _validate_candidate(
        self, models: list[StoredModel], allow_gpu: bool
    ) -> tuple[Manifest, list[str]]:
        manifest = stored_models_to_manifest(
            models, allow_gpu_oversubscription=allow_gpu
        )
        warnings = validate_manifest(manifest)
        return manifest, warnings

    async def _wait_for_model_drain(self, model_id: str) -> None:
        while True:
            active: list[Any] = []
            if self._job_store.exists():
                active = self._job_store.active_jobs(model=model_id)
            if not active and self._schedulers.is_idle(model_id):
                return
            await asyncio.sleep(0.02)

    async def _prepare_transition(
        self, candidate_models: list[StoredModel], candidate_manifest: Manifest
    ) -> list[ModelEntry] | None:
        """Temporarily reject new public requests while draining changed models."""

        old_manifest = self.current_manifest()
        old_by_id = {entry.id: entry for entry in old_manifest.models}
        changed_ids: list[str] = []
        for entry in candidate_manifest.models:
            old = old_by_id.get(entry.id)
            if old is None:
                continue
            if old.enabled and (not entry.enabled or old != entry):
                changed_ids.append(entry.id)
        for old in old_manifest.models:
            if old.enabled and old.id not in {e.id for e in candidate_manifest.models}:
                changed_ids.append(old.id)
        if not changed_ids:
            return None
        # Mark changed entries as non-enabled in the live registry while keeping
        # their definitions so accepted jobs can still drain to completion.
        transition_entries = [
            replace(entry, enabled=False) if entry.id in changed_ids else entry
            for entry in old_manifest.models
        ]
        self._registry.replace_models(transition_entries)
        self._transitioning.update(changed_ids)
        for model_id in changed_ids:
            await self._wait_for_model_drain(model_id)
        return transition_entries

    def _restore_registry(
        self, entries: list[ModelEntry] | None, ids: set[str]
    ) -> None:
        self._transitioning.difference_update(ids)
        if entries is not None:
            self._registry.replace_models(entries)

    async def _require_supervisor_available(self) -> None:
        if not self._supervisor_configured:
            return
        try:
            readiness = await self._worker_router.control_plane_readiness()
            ready = readiness.ready
            detail = readiness.detail
        except Exception as exc:  # pragma: no cover - defensive boundary
            ready = False
            detail = f"supervisor unavailable: {exc.__class__.__name__}"
        if ready:
            return
        self.sync_state.synchronized = False
        self.sync_state.last_error = detail
        raise CatalogError(
            503,
            "The worker supervisor is unavailable. No model changes were applied.",
            code="worker_unavailable",
        )

    # -- model operations -------------------------------------------------

    async def enable_model(
        self,
        model_id: str,
        *,
        actor_label: str | None,
        session_id: str | None,
    ) -> dict[str, Any]:
        async with self._lock:
            stored = self._store.list_models()
            target = next((m for m in stored if m.id == model_id), None)
            if target is None:
                raise CatalogError(
                    404, f"Model {model_id!r} was not found.", code="model_not_found"
                )
            record = self._discovery_record_for(model_id)
            if record is not None and record.get("status") == "invalid":
                raise CatalogError(
                    422,
                    f"Model {model_id!r} failed snapshot validation and cannot be enabled.",
                    code="invalid_model",
                    details=record.get("errors") or [],
                )
            if target.enabled:
                return self.model_view(target)
            candidate_models = [
                StoredModel(
                    id=m.id,
                    position=m.position,
                    definition=m.definition,
                    enabled=True if m.id == model_id else m.enabled,
                    in_toml=m.in_toml,
                    source_enabled=m.source_enabled,
                    updated_at=m.updated_at,
                )
                for m in stored
            ]
            allow = self._store.allow_gpu_oversubscription()
            try:
                candidate_manifest, warnings = self._validate_candidate(
                    candidate_models, allow
                )
            except ManifestError as exc:
                self._audit.record(
                    actor_label=actor_label,
                    session_id=session_id,
                    action="models.enable",
                    target=model_id,
                    outcome="failure",
                    detail={"error": str(exc)},
                )
                raise CatalogError(422, str(exc), code="invalid_model") from None
            generation = self._store.catalog_generation() + 1
            try:
                await self._commit_candidate(
                    candidate_models,
                    allow_gpu_oversubscription=allow,
                    generation=generation,
                    reason="enable",
                )
            except CatalogError as exc:
                self._audit.record(
                    actor_label=actor_label,
                    session_id=session_id,
                    action="models.enable",
                    target=model_id,
                    outcome="failure",
                    detail={"error": exc.message},
                )
                raise
            self._audit.record(
                actor_label=actor_label,
                session_id=session_id,
                action="models.enable",
                target=model_id,
                outcome="success",
                detail={"warnings": warnings},
            )
            updated = self._store.get_model(model_id)
            assert updated is not None
            return self.model_view(updated)

    async def disable_model(
        self,
        model_id: str,
        *,
        force: bool = False,
        actor_label: str | None,
        session_id: str | None,
    ) -> dict[str, Any]:
        async with self._lock:
            stored = self._store.list_models()
            target = next((m for m in stored if m.id == model_id), None)
            if target is None:
                raise CatalogError(
                    404, f"Model {model_id!r} was not found.", code="model_not_found"
                )
            action = "models.force_stop" if force else "models.disable"
            try:
                await self._require_supervisor_available()
            except CatalogError as exc:
                self._audit.record(
                    actor_label=actor_label,
                    session_id=session_id,
                    action=action,
                    target=model_id,
                    outcome="failure",
                    detail={"error": exc.message},
                )
                raise
            cancelled = 0
            if force:
                cancelled = await self.cancel_jobs_for_model(model_id)
            if not target.enabled:
                # Still run cancellation/stop when an explicit force-stop is requested
                # for an already disabled model.
                if force and self._supervisor_configured:
                    generation = self._store.catalog_generation() + 1
                    candidate_models = stored
                    allow = self._store.allow_gpu_oversubscription()
                    try:
                        await self._commit_candidate(
                            candidate_models,
                            allow_gpu_oversubscription=allow,
                            generation=generation,
                            reason="force_stop",
                        )
                    except CatalogError as exc:
                        self._audit.record(
                            actor_label=actor_label,
                            session_id=session_id,
                            action="models.force_stop",
                            target=model_id,
                            outcome="failure",
                            detail={"error": exc.message},
                        )
                        raise
                self._audit.record(
                    actor_label=actor_label,
                    session_id=session_id,
                    action=action,
                    target=model_id,
                    outcome="success",
                    detail={"cancelled_jobs": cancelled, "already_disabled": True},
                )
                view = self.model_view(target)
                view["cancelled_jobs"] = cancelled
                return view
            candidate_models = [
                StoredModel(
                    id=m.id,
                    position=m.position,
                    definition=m.definition,
                    enabled=False if m.id == model_id else m.enabled,
                    in_toml=m.in_toml,
                    source_enabled=m.source_enabled,
                    updated_at=self._clock(),
                )
                for m in stored
            ]
            allow = self._store.allow_gpu_oversubscription()
            candidate_manifest, warnings = self._validate_candidate(
                candidate_models, allow
            )
            transition_entries = await self._prepare_transition(
                candidate_models, candidate_manifest
            )
            generation = self._store.catalog_generation() + 1
            try:
                await self._commit_candidate(
                    candidate_models,
                    allow_gpu_oversubscription=allow,
                    generation=generation,
                    reason="force_stop" if force else "disable",
                )
            except CatalogError as exc:
                self._restore_registry(transition_entries, {model_id})
                self._audit.record(
                    actor_label=actor_label,
                    session_id=session_id,
                    action="models.force_stop" if force else "models.disable",
                    target=model_id,
                    outcome="failure",
                    detail={"error": exc.message},
                )
                raise
            self._transitioning.discard(model_id)
            self._audit.record(
                actor_label=actor_label,
                session_id=session_id,
                action=action,
                target=model_id,
                outcome="success",
                detail={"cancelled_jobs": cancelled, "warnings": warnings},
            )
            updated = self._store.get_model(model_id)
            assert updated is not None
            view = self.model_view(updated)
            view["cancelled_jobs"] = cancelled
            return view

    # -- discovery --------------------------------------------------------

    def _raw_discovery_state(self) -> dict[str, Any]:
        return _decoded_discovery_state(self._store.get_meta(DISCOVERY_META_KEY))

    def _discovery_state_public(self) -> dict[str, Any]:
        state = self._raw_discovery_state()
        tombstones = set(state["tombstones"])
        snapshots = [
            snapshot
            for snapshot in state["snapshots"]
            if str(snapshot.get("name")) not in tombstones
        ]
        valid = sum(1 for item in snapshots if item.get("status") == "valid")
        invalid = sum(1 for item in snapshots if item.get("status") == "invalid")
        models_dir = (
            str(self._models_dir)
            if self._models_dir is not None
            else state.get("models_dir")
        )
        return {
            "object": "model.discovery",
            "models_dir": models_dir,
            "configured": self._models_dir is not None,
            "scanned_at": state.get("scanned_at"),
            "directory_error": state.get("directory_error"),
            "snapshots": snapshots,
            "discovered": snapshots,
            "summary": {
                "total": len(snapshots),
                "valid": valid,
                "invalid": invalid,
            },
            "tombstones": sorted(tombstones),
        }

    def discovery_state(self) -> dict[str, Any]:
        return self._discovery_state_public()

    def _discovery_record_for(self, model_id: str) -> dict[str, Any] | None:
        state = self._raw_discovery_state()
        if model_id in set(state["tombstones"]):
            return None
        for snapshot in state["snapshots"]:
            if not isinstance(snapshot, dict):
                continue
            if snapshot.get("name") == model_id or snapshot.get("model_id") == model_id:
                return snapshot
        return None

    def _persist_discovery_state(
        self,
        *,
        scan: DiscoveryScan,
        tombstones: set[str],
    ) -> None:
        payload = {
            "version": DISCOVERY_STATE_VERSION,
            "models_dir": str(scan.models_dir),
            "scanned_at": scan.scanned_at,
            "directory_error": (
                scan.directory_error.to_dict()
                if scan.directory_error is not None
                else None
            ),
            "snapshots": [entry.to_dict() for entry in scan.snapshots],
            "tombstones": sorted(tombstones),
        }
        self._store.set_meta(
            DISCOVERY_META_KEY,
            json.dumps(payload, separators=(",", ":"), sort_keys=True),
        )

    def _invalid_discovery_model_view(self, record: dict[str, Any]) -> dict[str, Any]:
        name = str(record.get("name") or "")
        model_id = record.get("model_id")
        reference = model_id if isinstance(model_id, str) and model_id else name
        adapter = record.get("adapter")
        runtime = record.get("runtime")
        if runtime is None and isinstance(adapter, str):
            spec = ADAPTERS.get(adapter)
            runtime = spec.runtime if spec is not None else None
        capabilities = dict(record.get("capabilities") or {})
        errors = list(record.get("errors") or [])
        return {
            "id": reference,
            "object": "model.catalog",
            "model_id": reference,
            "model": reference,
            "enabled": False,
            "in_toml": False,
            "source_enabled": False,
            "transitioning": False,
            "status": "invalid",
            "definition": None,
            "aliases": [],
            "adapter": adapter,
            "runtime": runtime,
            "path": record.get("path"),
            "worker_url": None,
            "gpu_ids": [],
            "gpu_memory_utilization": None,
            "tensor_parallel_size": None,
            "preload": False,
            "idle_ttl_seconds": None,
            "chunk_max_seconds": None,
            "languages": list(record.get("languages") or []),
            "capabilities": capabilities,
            "tasks": (
                list(record.get("tasks") or [])
                if record.get("tasks")
                else tasks_for_capabilities(capabilities)
            ),
            "worker_concurrency": None,
            "adapter_options": dict(record.get("adapter_options") or {}),
            "updated_at": None,
            "not_in_toml": True,
            "readiness": "invalid",
            "validation_status": "invalid",
            "validation_errors": errors,
            "errors": errors,
            "discovered": True,
            "dtype": record.get("dtype"),
            "weight_files": list(record.get("weight_files") or []),
        }

    def invalid_discovery_entry(self, reference: str) -> dict[str, Any] | None:
        for record in self._discovery_state_public()["snapshots"]:
            if record.get("status") != "invalid":
                continue
            candidates = {record.get("name"), record.get("model_id")}
            if reference in candidates:
                return self._invalid_discovery_model_view(record)
        return None

    async def rescan_models(
        self,
        *,
        actor_label: str | None,
        session_id: str | None,
        reason: str = "rescan",
        audit: bool = True,
    ) -> dict[str, Any]:
        async with self._lock:
            if self._models_dir is None:
                message = "No canonical models directory is configured."
                if audit:
                    self._audit.record(
                        actor_label=actor_label,
                        session_id=session_id,
                        action="models.rescan",
                        target="models_dir",
                        outcome="failure",
                        detail={"reason": reason, "error": message},
                    )
                raise CatalogError(
                    409, message, code="models_dir_not_configured"
                )
            timestamp = self._clock()
            scan = scan_models_directory(self._models_dir, now=timestamp)
            previous_state = self._raw_discovery_state()
            tombstones = set(previous_state["tombstones"])
            previous_by_name = {
                str(item.get("name")): item
                for item in previous_state["snapshots"]
                if isinstance(item.get("name"), str)
            }
            stored = self._store.list_models()
            candidate_map: dict[str, StoredModel] = {
                model.id: StoredModel(
                    id=model.id,
                    position=model.position,
                    definition=dict(model.definition),
                    enabled=model.enabled,
                    in_toml=model.in_toml,
                    source_enabled=model.source_enabled,
                    updated_at=model.updated_at,
                )
                for model in stored
            }
            order = [model.id for model in stored]
            valid_ids: set[str] = set()
            directory_error = scan.directory_error is not None

            for snapshot in scan.snapshots:
                name = snapshot.name
                reference = snapshot.model_id or name
                if name in tombstones or reference in tombstones:
                    continue
                if snapshot.status == "valid" and snapshot.model_id is not None:
                    model_id = snapshot.model_id
                    valid_ids.add(model_id)
                    existing = candidate_map.get(model_id)
                    if existing is None:
                        base_models = [
                            candidate_map[item] for item in order if item in candidate_map
                        ]
                        adapter = snapshot.adapter or "hf-generic"
                        gpu_ids, utilization = _allocate_gpu(
                            base_models,
                            default_gpu_utilization(adapter),
                        )
                        definition = _discovered_definition(
                            snapshot,
                            gpu_ids=gpu_ids,
                            gpu_memory_utilization=utilization,
                        )
                        candidate_map[model_id] = StoredModel(
                            id=model_id,
                            position=len(order),
                            definition=definition,
                            enabled=True,
                            in_toml=False,
                            source_enabled=True,
                            updated_at=timestamp,
                        )
                        order.append(model_id)
                        continue

                    previous_record = previous_by_name.get(name)
                    previous_valid = (
                        isinstance(previous_record, dict)
                        and previous_record.get("status") == "valid"
                    )
                    was_newly_valid = (
                        previous_record is not None and not previous_valid
                    )
                    should_auto_enable = False
                    if not existing.enabled:
                        if not existing.in_toml:
                            should_auto_enable = not previous_valid
                        elif not existing.source_enabled or was_newly_valid:
                            should_auto_enable = True
                    definition = dict(existing.definition)
                    scan_path = str(snapshot.path.resolve())
                    if definition.get("path") != scan_path:
                        definition["path"] = scan_path
                    if snapshot.adapter is not None and definition.get(
                        "adapter"
                    ) != snapshot.adapter:
                        definition["adapter"] = snapshot.adapter
                    if not definition.get("languages") and snapshot.languages:
                        definition["languages"] = list(snapshot.languages)
                    if not definition.get("capabilities") and snapshot.capabilities:
                        definition["capabilities"] = dict(snapshot.capabilities)
                    new_enabled = existing.enabled
                    new_source = existing.source_enabled
                    if should_auto_enable:
                        other_models = [
                            item
                            for key, item in candidate_map.items()
                            if key != model_id
                        ]
                        desired = float(
                            definition.get(
                                "gpu_memory_utilization",
                                default_gpu_utilization(
                                    snapshot.adapter or "hf-generic"
                                ),
                            )
                        )
                        preferred_raw = definition.get("gpu_ids")
                        preferred = (
                            [
                                value
                                for value in preferred_raw
                                if isinstance(value, int)
                                and not isinstance(value, bool)
                                and value >= 0
                            ]
                            if isinstance(preferred_raw, list)
                            else None
                        )
                        gpu_ids, utilization = _allocate_gpu(
                            other_models,
                            desired,
                            exclude_id=model_id,
                            preferred_gpu_ids=preferred,
                        )
                        definition["gpu_ids"] = gpu_ids
                        definition["gpu_memory_utilization"] = utilization
                        definition["tensor_parallel_size"] = 1
                        new_enabled = True
                        new_source = True
                    if (
                        definition != existing.definition
                        or new_enabled != existing.enabled
                        or new_source != existing.source_enabled
                    ):
                        candidate_map[model_id] = StoredModel(
                            id=model_id,
                            position=existing.position,
                            definition=definition,
                            enabled=new_enabled,
                            in_toml=existing.in_toml,
                            source_enabled=new_source,
                            updated_at=timestamp,
                        )
                elif snapshot.status == "invalid":
                    if snapshot.model_id is None:
                        continue
                    model_id = snapshot.model_id
                    existing = candidate_map.get(model_id)
                    if existing is None:
                        continue
                    if not existing.in_toml:
                        candidate_map.pop(model_id, None)
                        if model_id in order:
                            order.remove(model_id)
                    elif existing.enabled:
                        candidate_map[model_id] = StoredModel(
                            id=model_id,
                            position=existing.position,
                            definition=existing.definition,
                            enabled=False,
                            in_toml=existing.in_toml,
                            source_enabled=existing.source_enabled,
                            updated_at=timestamp,
                        )
                else:
                    continue

            if not directory_error:
                for model_id in list(order):
                    model = candidate_map.get(model_id)
                    if model is None or model.in_toml:
                        continue
                    if model_id not in valid_ids:
                        candidate_map.pop(model_id, None)
                        order.remove(model_id)

            final_models: list[StoredModel] = []
            for position, model_id in enumerate(order):
                model = candidate_map.get(model_id)
                if model is None:
                    continue
                if model.position != position:
                    model = StoredModel(
                        id=model.id,
                        position=position,
                        definition=model.definition,
                        enabled=model.enabled,
                        in_toml=model.in_toml,
                        source_enabled=model.source_enabled,
                        updated_at=model.updated_at,
                    )
                final_models.append(model)

            stored_by_id = {model.id: model for model in stored}
            final_by_id = {model.id: model for model in final_models}
            added = [model.id for model in final_models if model.id not in stored_by_id]
            removed = [model.id for model in stored if model.id not in final_by_id]
            updated = []
            for model in final_models:
                previous = stored_by_id.get(model.id)
                if previous is None:
                    continue
                if (
                    previous.definition != model.definition
                    or previous.enabled != model.enabled
                    or previous.in_toml != model.in_toml
                    or previous.source_enabled != model.source_enabled
                ):
                    updated.append(model.id)
            changes = {"added": added, "updated": updated, "removed": removed}
            warnings: list[str] = []
            allow = self._store.allow_gpu_oversubscription()
            if final_models != stored:
                try:
                    candidate_manifest, warnings = self._validate_candidate(
                        final_models, allow
                    )
                except ManifestError as exc:
                    if audit:
                        self._audit.record(
                            actor_label=actor_label,
                            session_id=session_id,
                            action="models.rescan",
                            target=str(self._models_dir),
                            outcome="failure",
                            detail={"reason": reason, "error": str(exc)},
                        )
                    raise CatalogError(
                        422, str(exc), code="invalid_discovery"
                    ) from None
                transition_entries = await self._prepare_transition(
                    final_models, candidate_manifest
                )
                generation = self._store.catalog_generation() + 1
                try:
                    await self._commit_candidate(
                        final_models,
                        allow_gpu_oversubscription=allow,
                        generation=generation,
                        reason=reason,
                    )
                except CatalogError as exc:
                    self._restore_registry(
                        transition_entries,
                        {entry.id for entry in candidate_manifest.models},
                    )
                    self._persist_discovery_state(scan=scan, tombstones=tombstones)
                    if audit:
                        self._audit.record(
                            actor_label=actor_label,
                            session_id=session_id,
                            action="models.rescan",
                            target=str(self._models_dir),
                            outcome="failure",
                            detail={"reason": reason, "error": exc.message},
                        )
                    raise
                self._transitioning.clear()
            self._persist_discovery_state(scan=scan, tombstones=tombstones)
            if audit:
                self._audit.record(
                    actor_label=actor_label,
                    session_id=session_id,
                    action="models.rescan",
                    target=str(self._models_dir),
                    outcome="success",
                    detail={"reason": reason, **changes, "warnings": warnings},
                )
            state = self._discovery_state_public()
            return {
                **state,
                "changes": changes,
                "warnings": warnings,
                "catalog": {
                    "generation": self._store.catalog_generation(),
                    "sync": self.sync_state.public_dict(),
                },
            }

    async def remove_model(
        self,
        model_id: str,
        *,
        actor_label: str | None,
        session_id: str | None,
    ) -> dict[str, Any]:
        async with self._lock:
            stored = self._store.list_models()
            target = next((model for model in stored if model.id == model_id), None)
            if target is None:
                record = self.invalid_discovery_entry(model_id)
                if record is None:
                    raise CatalogError(
                        404,
                        f"Model {model_id!r} was not found in the catalogue.",
                        code="model_not_found",
                    )
                state = self._raw_discovery_state()
                tombstones = set(state["tombstones"])
                tombstones.add(model_id)
                record_name = record.get("model_id") or record.get("id")
                if isinstance(record_name, str):
                    tombstones.add(record_name)
                self._store.set_meta(
                    DISCOVERY_META_KEY,
                    json.dumps(
                        {**state, "tombstones": sorted(tombstones)},
                        separators=(",", ":"),
                        sort_keys=True,
                    ),
                )
                self._audit.record(
                    actor_label=actor_label,
                    session_id=session_id,
                    action="models.remove",
                    target=model_id,
                    outcome="success",
                    detail={"invalid_snapshot": True},
                )
                return {
                    "object": "model.removed",
                    "id": model_id,
                    "removed": True,
                    "catalog": {
                        "generation": self._store.catalog_generation(),
                        "sync": self.sync_state.public_dict(),
                    },
                }
            allow = self._store.allow_gpu_oversubscription()
            candidate_models = [model for model in stored if model.id != model_id]
            try:
                candidate_manifest, warnings = self._validate_candidate(
                    candidate_models, allow
                )
            except ManifestError as exc:
                self._audit.record(
                    actor_label=actor_label,
                    session_id=session_id,
                    action="models.remove",
                    target=model_id,
                    outcome="failure",
                    detail={"error": str(exc)},
                )
                raise CatalogError(422, str(exc), code="invalid_catalog") from None
            transition_entries = await self._prepare_transition(
                candidate_models, candidate_manifest
            )
            generation = self._store.catalog_generation() + 1
            try:
                await self._commit_candidate(
                    candidate_models,
                    allow_gpu_oversubscription=allow,
                    generation=generation,
                    reason="remove",
                )
            except CatalogError as exc:
                self._restore_registry(transition_entries, {model_id})
                self._audit.record(
                    actor_label=actor_label,
                    session_id=session_id,
                    action="models.remove",
                    target=model_id,
                    outcome="failure",
                    detail={"error": exc.message},
                )
                raise
            self._transitioning.discard(model_id)
            state = self._raw_discovery_state()
            tombstones = set(state["tombstones"])
            tombstones.add(model_id)
            definition = target.definition
            aliases = definition.get("aliases") or []
            for alias in aliases:
                if isinstance(alias, str):
                    tombstones.add(alias)
            self._store.set_meta(
                DISCOVERY_META_KEY,
                json.dumps(
                    {**state, "tombstones": sorted(tombstones)},
                    separators=(",", ":"),
                    sort_keys=True,
                ),
            )
            self._audit.record(
                actor_label=actor_label,
                session_id=session_id,
                action="models.remove",
                target=model_id,
                outcome="success",
                detail={"warnings": warnings},
            )
            return {
                "object": "model.removed",
                "id": model_id,
                "removed": True,
                "catalog": {
                    "generation": self._store.catalog_generation(),
                    "sync": self.sync_state.public_dict(),
                },
            }

    def model_view(self, model: StoredModel) -> dict[str, Any]:
        definition = model.definition
        record = self._discovery_record_for(model.id)
        validation_status = (
            str(record.get("status")) if record is not None else "valid"
        )
        validation_errors = (
            list(record.get("errors") or []) if record is not None else []
        )
        adapter = definition.get("adapter")
        adapter_spec = ADAPTERS.get(adapter) if isinstance(adapter, str) else None
        runtime = adapter_spec.runtime if adapter_spec is not None else None
        if validation_status == "invalid":
            readiness = "invalid"
        elif not model.enabled:
            readiness = "disabled"
        else:
            readiness = "ready"
        status = (
            "invalid"
            if validation_status == "invalid"
            else (
                "disabled"
                if not model.enabled
                else ("transitioning" if model.id in self._transitioning else "enabled")
            )
        )
        return {
            "id": model.id,
            "object": "model.catalog",
            "model_id": model.id,
            "enabled": model.enabled,
            "in_toml": model.in_toml,
            "source_enabled": model.source_enabled,
            "transitioning": model.id in self._transitioning,
            "status": status,
            "definition": definition,
            "aliases": list(definition.get("aliases") or []),
            "adapter": adapter,
            "runtime": runtime,
            "path": definition.get("path"),
            "worker_url": definition.get("worker_url"),
            "gpu_ids": list(definition.get("gpu_ids") or []),
            "gpu_memory_utilization": definition.get("gpu_memory_utilization"),
            "tensor_parallel_size": definition.get("tensor_parallel_size"),
            "preload": bool(definition.get("preload", False)),
            "idle_ttl_seconds": definition.get("idle_ttl_seconds"),
            "chunk_max_seconds": definition.get("chunk_max_seconds"),
            "languages": list(definition.get("languages") or []),
            "capabilities": dict(definition.get("capabilities") or {}),
            "tasks": tasks_for_capabilities(definition.get("capabilities") or {}),
            "worker_concurrency": definition.get("worker_concurrency"),
            "adapter_options": dict(definition.get("adapter_options") or {}),
            "updated_at": model.updated_at,
            "not_in_toml": not model.in_toml,
            "readiness": readiness,
            "validation_status": validation_status,
            "validation_errors": validation_errors,
            "errors": validation_errors,
            "discovered": record is not None,
            "dtype": record.get("dtype") if record is not None else None,
            "weight_files": (
                list(record.get("weight_files") or [])
                if record is not None
                else []
            ),
        }

    def all_model_views(self) -> list[dict[str, Any]]:
        stored_models = self._store.list_models()
        views = [self.model_view(model) for model in stored_models]
        stored_ids = {model.id for model in stored_models}
        state = self._raw_discovery_state()
        tombstones = set(state["tombstones"])
        for record in state["snapshots"]:
            if record.get("status") == "valid":
                continue
            name = str(record.get("name") or "")
            if not name or name in tombstones:
                continue
            record_id = record.get("model_id")
            if isinstance(record_id, str) and record_id in stored_ids:
                continue
            if record_id in tombstones:
                continue
            synthetic = self._invalid_discovery_model_view(record)
            if synthetic["id"] in stored_ids:
                continue
            views.append(synthetic)
        return views

    def get_model_record(self, model_id: str) -> StoredModel | None:
        return self._store.get_model(model_id)

    # -- import -----------------------------------------------------------

    def preview_import(
        self, incoming: Manifest, *, apply_toggles: bool = False
    ) -> ImportPreview:
        stored = self._store.list_models()
        existing = {model.id: model for model in stored}
        errors: list[str] = []
        warnings: list[str] = []
        added: list[str] = []
        updated: list[dict[str, Any]] = []
        unchanged: list[str] = []
        candidate_by_id: dict[str, StoredModel] = {}
        timestamp = self._clock()
        position = 0
        for entry in incoming.models:
            previous = existing.get(entry.id)
            definition = model_entry_to_definition(entry)
            if previous is None:
                enabled = entry.enabled
                candidate = StoredModel(
                    id=entry.id,
                    position=position,
                    definition=definition,
                    enabled=enabled,
                    in_toml=True,
                    source_enabled=entry.enabled,
                    updated_at=timestamp,
                )
                added.append(entry.id)
            else:
                changed_fields = _changed_definition_fields(
                    previous.definition, definition
                )
                enabled = entry.enabled if apply_toggles else previous.enabled
                toggle_changed = enabled != previous.enabled
                if changed_fields or toggle_changed or not previous.in_toml:
                    updated.append(
                        {
                            "id": entry.id,
                            "fields": changed_fields,
                            "enabled": {
                                "from": previous.enabled,
                                "to": enabled,
                            }
                            if toggle_changed or apply_toggles
                            else None,
                        }
                    )
                else:
                    unchanged.append(entry.id)
                candidate = StoredModel(
                    id=entry.id,
                    position=position,
                    definition=definition,
                    enabled=enabled,
                    in_toml=True,
                    source_enabled=entry.enabled,
                    updated_at=timestamp,
                )
            candidate_by_id[entry.id] = candidate
            position += 1
        removed_from_toml: list[str] = []
        for previous in stored:
            if previous.id in candidate_by_id:
                continue
            removed_from_toml.append(previous.id)
            candidate_by_id[previous.id] = StoredModel(
                id=previous.id,
                position=position,
                definition=previous.definition,
                enabled=previous.enabled,
                in_toml=False,
                source_enabled=previous.source_enabled,
                updated_at=previous.updated_at,
            )
            position += 1
        candidate_models = list(candidate_by_id.values())
        allow = incoming.allow_gpu_oversubscription
        try:
            _candidate_manifest, warnings = self._validate_candidate(
                candidate_models, allow
            )
        except ManifestError as exc:
            errors.append(str(exc))
        return ImportPreview(
            valid=not errors,
            errors=errors,
            warnings=warnings,
            added=added,
            updated=updated,
            removed_from_toml=removed_from_toml,
            unchanged=unchanged,
            models=[self._view_candidate(model) for model in candidate_models],
            allow_gpu_oversubscription=allow,
            candidate_models=candidate_models,
        )

    def _view_candidate(self, model: StoredModel) -> dict[str, Any]:
        view = self.model_view(model)
        view["status"] = "enabled" if model.enabled else "disabled"
        view["transitioning"] = False
        return view

    async def apply_import(
        self,
        incoming: Manifest,
        *,
        apply_toggles: bool = False,
        actor_label: str | None,
        session_id: str | None,
    ) -> dict[str, Any]:
        async with self._lock:
            preview = self.preview_import(incoming, apply_toggles=apply_toggles)
            if not preview.valid:
                self._audit.record(
                    actor_label=actor_label,
                    session_id=session_id,
                    action="models.import",
                    target="models.toml",
                    outcome="failure",
                    detail={"errors": preview.errors},
                )
                raise CatalogError(
                    422,
                    "The imported model manifest failed validation: "
                    + "; ".join(preview.errors),
                    code="invalid_manifest",
                    details=preview.errors,
                )
            candidate_manifest = stored_models_to_manifest(
                preview.candidate_models,
                allow_gpu_oversubscription=preview.allow_gpu_oversubscription,
            )
            transition_entries = await self._prepare_transition(
                preview.candidate_models, candidate_manifest
            )
            generation = self._store.catalog_generation() + 1
            try:
                await self._commit_candidate(
                    preview.candidate_models,
                    allow_gpu_oversubscription=preview.allow_gpu_oversubscription,
                    generation=generation,
                    reason="import",
                )
            except CatalogError as exc:
                self._restore_registry(
                    transition_entries,
                    {entry.id for entry in candidate_manifest.models},
                )
                self._audit.record(
                    actor_label=actor_label,
                    session_id=session_id,
                    action="models.import",
                    target="models.toml",
                    outcome="failure",
                    detail={"error": exc.message},
                )
                raise
            self._transitioning.clear()
            self._audit.record(
                actor_label=actor_label,
                session_id=session_id,
                action="models.import",
                target="models.toml",
                outcome="success",
                detail={
                    "added": preview.added,
                    "updated": [item["id"] for item in preview.updated],
                    "removed_from_toml": preview.removed_from_toml,
                    "apply_toggles": apply_toggles,
                },
            )
            result = preview.public_dict()
            result["models"] = self.all_model_views()
            result["generation"] = self._store.catalog_generation()
            result["warnings"] = preview.warnings
            return result

    # -- jobs -------------------------------------------------------------

    async def cancel_jobs_for_model(self, model_id: str) -> int:
        if not self._job_store.exists():
            return 0
        cancelled = 0
        for job in self._job_store.active_jobs(model=model_id):
            outcome = self._job_store.cancel_job(
                job.id,
                now=self._clock(),
                retention_seconds=self._retention_seconds,
            )
            if outcome is None:
                continue
            if outcome.action == "queued_cancelled":
                self._job_manager.on_job_cancelled(job.id, queued=True)
                self._job_manager.discard_job_directory(job.id)
                cancelled += 1
            elif outcome.action == "cancel_requested":
                self._job_manager.on_job_cancelled(job.id, queued=False)
                await self._job_manager.abort_job(job.id)
                current = self._job_store.get_job(job.id)
                if current is not None and current.status not in {
                    JobStatus.CANCELLED,
                    JobStatus.SUCCEEDED,
                    JobStatus.FAILED,
                }:
                    with contextlib.suppress(Exception):
                        self._job_store.transition(
                            job.id,
                            JobStatus.CANCELLED,
                            now=self._clock(),
                            expires_at=self._clock() + self._retention_seconds,
                        )
                self._job_manager.discard_job_directory(job.id)
                cancelled += 1
        return cancelled

    async def cancel_jobs_for_key(self, key_id: str) -> int:
        if not self._job_store.exists():
            return 0
        cancelled = 0
        for job in self._job_store.active_jobs(owner_key_id=key_id):
            outcome = self._job_store.cancel_job(
                job.id,
                now=self._clock(),
                retention_seconds=self._retention_seconds,
            )
            if outcome is None:
                continue
            if outcome.action == "queued_cancelled":
                self._job_manager.on_job_cancelled(job.id, queued=True)
                self._job_manager.discard_job_directory(job.id)
                cancelled += 1
            elif outcome.action == "cancel_requested":
                self._job_manager.on_job_cancelled(job.id, queued=False)
                await self._job_manager.abort_job(job.id)
                current = self._job_store.get_job(job.id)
                if current is not None and current.status not in {
                    JobStatus.CANCELLED,
                    JobStatus.SUCCEEDED,
                    JobStatus.FAILED,
                }:
                    with contextlib.suppress(Exception):
                        self._job_store.transition(
                            job.id,
                            JobStatus.CANCELLED,
                            now=self._clock(),
                            expires_at=self._clock() + self._retention_seconds,
                        )
                self._job_manager.discard_job_directory(job.id)
                cancelled += 1
        return cancelled

    # -- introspection ----------------------------------------------------

    def overview(self) -> dict[str, Any]:
        models = self._store.list_models()
        return {
            "models": {
                "total": len(models),
                "enabled": sum(1 for model in models if model.enabled),
                "disabled": sum(1 for model in models if not model.enabled),
                "not_in_toml": sum(1 for model in models if not model.in_toml),
            },
            "catalog": {
                "generation": self._store.catalog_generation(),
                "allow_gpu_oversubscription": self._store.allow_gpu_oversubscription(),
                "manifest_path": str(self._manifest_path),
                "sync": self.sync_state.public_dict(),
            },
        }


def _changed_definition_fields(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    fields: list[str] = []
    for key in sorted(set(old) | set(new)):
        if key == "enabled":
            continue
        if old.get(key) != new.get(key):
            fields.append(key)
    return fields


__all__ = [
    "CatalogError",
    "CatalogService",
    "CatalogSyncState",
    "ImportPreview",
    "load_initial_manifest",
    "manifest_to_payload",
    "model_entry_to_definition",
    "parse_import_toml",
    "stored_models_to_manifest",
]
