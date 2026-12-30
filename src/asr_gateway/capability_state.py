"""Resolve live, aggregated model capabilities without starting workers."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from asr_contracts import WorkerCapabilities
from asr_contracts.supervisor import SupervisorWorkerStatus
from asr_gateway.capabilities import aggregate_capabilities, aggregate_languages
from asr_gateway.manifest import ModelEntry
from asr_gateway.worker_client import WorkerClient, WorkerError
from asr_gateway.worker_router import WorkerRouter

logger = logging.getLogger("asr_gateway.capabilities")

CAPABILITY_FETCH_TIMEOUT_SECONDS = 2.0


@dataclass(frozen=True)
class EffectiveModelCapabilities:
    capabilities: dict[str, object]
    languages: list[str]
    worker_reported: bool = False
    languages_restricted: bool = False


class CapabilityResolver:
    """Combine manifest declarations with reachable worker reports."""

    def __init__(
        self,
        *,
        worker_client: WorkerClient,
        worker_router: WorkerRouter,
        timeout_seconds: float = CAPABILITY_FETCH_TIMEOUT_SECONDS,
    ) -> None:
        self._worker_client = worker_client
        self._worker_router = worker_router
        self._timeout_seconds = timeout_seconds

    async def _worker_statuses(self) -> dict[str, SupervisorWorkerStatus]:
        try:
            statuses = await self._worker_router.list_workers()
        except Exception:
            return {}
        return {status.model_id: status for status in statuses}

    async def _fetch_report(self, base_url: str) -> WorkerCapabilities | None:
        try:
            report = await self._worker_client.capabilities(
                base_url=base_url,
                timeout_seconds=self._timeout_seconds,
            )
        except WorkerError as exc:
            logger.debug(
                "capabilities.worker_unavailable",
                extra={
                    "event": "capabilities.worker_unavailable",
                    "base_url": base_url,
                    "error": exc.message,
                },
            )
            return None
        return report

    def _effective(
        self,
        model: ModelEntry,
        report: WorkerCapabilities | None,
    ) -> EffectiveModelCapabilities:
        if report is None:
            return EffectiveModelCapabilities(
                capabilities=aggregate_capabilities(model.capabilities, None),
                languages=list(model.languages),
                worker_reported=False,
                languages_restricted=bool(model.languages),
            )
        worker_capabilities = dict(report.capabilities)
        if not report.supports_segments or not worker_capabilities.get(
            "segments", True
        ):
            worker_capabilities["segments"] = False
            worker_capabilities["word_timestamps"] = False
            worker_capabilities["diarization"] = False
        capabilities = aggregate_capabilities(model.capabilities, worker_capabilities)
        languages = aggregate_languages(model.languages, report.languages)
        return EffectiveModelCapabilities(
            capabilities=capabilities,
            languages=languages,
            worker_reported=True,
            languages_restricted=bool(model.languages or report.languages),
        )

    async def resolve(
        self,
        model: ModelEntry,
        *,
        statuses: dict[str, SupervisorWorkerStatus] | None = None,
    ) -> EffectiveModelCapabilities:
        base_url: str | None = None
        if model.worker_url is not None:
            base_url = model.worker_base_url
        else:
            status_lookup = (
                await self._worker_statuses() if statuses is None else statuses
            )
            status = status_lookup.get(model.id)
            if status is not None and status.address:
                base_url = status.address.rstrip("/")
        report = await self._fetch_report(base_url) if base_url else None
        return self._effective(model, report)

    async def resolve_many(
        self, models: list[ModelEntry]
    ) -> dict[str, EffectiveModelCapabilities]:
        needs_statuses = any(model.worker_url is None for model in models)
        statuses = await self._worker_statuses() if needs_statuses else {}

        async def _one(model: ModelEntry) -> tuple[str, EffectiveModelCapabilities]:
            effective = await self.resolve(model, statuses=statuses)
            return model.id, effective

        pairs = await asyncio.gather(*(_one(model) for model in models))
        return dict(pairs)


__all__ = [
    "CAPABILITY_FETCH_TIMEOUT_SECONDS",
    "CapabilityResolver",
    "EffectiveModelCapabilities",
]
