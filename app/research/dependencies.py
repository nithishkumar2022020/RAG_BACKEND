from __future__ import annotations

import logging
from collections import OrderedDict
from functools import lru_cache
from threading import Lock
from typing import Annotated, Any

from fastapi import Depends
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

from app.core.auth import (
    get_request_byok,
    require_authenticated_client,
    resolve_owner_sub,
)
from app.core.config import Settings, get_settings
from app.research.discovery import ResearchDiscoveryService
from app.research.store import ResearchRepository
from app.research.worker import ResearchWorker
from app.services.job_trigger import WorkerJobDispatcher
from app.services.llm_orchestrator import BYOKContext, LLMOrchestrator
from app.services.rag import RagService

logger = logging.getLogger(__name__)

_SCHEMA_INIT_LOCK = Lock()
_INITIALIZED_LOCAL_URLS: set[str] = set()

_ORCHESTRATOR_LOCK = Lock()
_ORCHESTRATOR_CACHE: OrderedDict[tuple[Any, ...], LLMOrchestrator] = OrderedDict()

_DISPATCHER_LOCK = Lock()
_DISPATCHER_CACHE: OrderedDict[tuple[Any, ...], WorkerJobDispatcher] = OrderedDict()


def _is_auto_schema_url(database_url: str) -> bool:
    try:
        url = make_url(database_url)
    except ArgumentError:
        return False
    backend = url.get_backend_name()
    if backend == "sqlite":
        return True
    hostname = (url.host or "").lower()
    return hostname in {"localhost", "127.0.0.1", "::1"}


@lru_cache(maxsize=8)
def _repository_for_database(database_url: str) -> ResearchRepository:
    return ResearchRepository(database_url)


def _ensure_local_schema(repository: ResearchRepository, database_url: str) -> None:
    if not _is_auto_schema_url(database_url):
        return
    with _SCHEMA_INIT_LOCK:
        if database_url in _INITIALIZED_LOCAL_URLS:
            return
        repository.create_schema()
        _INITIALIZED_LOCAL_URLS.add(database_url)


def get_research_repository(
    settings: Annotated[Settings, Depends(get_settings)],
) -> ResearchRepository:
    repository = _repository_for_database(settings.research_database_url)
    _ensure_local_schema(repository, settings.research_database_url)
    return repository


def _orchestrator_cache_key(settings: Settings) -> tuple[Any, ...]:
    return (
        settings.gemini_api_key,
        tuple(settings.gemini_api_keys),
        settings.gemini_generation_model,
        settings.gemini_fast_model,
        settings.gemini_embedding_model,
        settings.gemini_timeout_ms,
        tuple(settings.groq_api_keys),
        settings.groq_base_url,
        settings.groq_generation_model,
        settings.groq_fast_model,
        tuple(settings.cerebras_api_keys),
        settings.cerebras_base_url,
        settings.cerebras_generation_model,
        tuple(settings.openrouter_api_keys),
        settings.openrouter_base_url,
        settings.openrouter_generation_model,
        settings.extra_llm_slots_json,
        settings.llm_slot_headroom_threshold,
        settings.llm_default_rpm_limit,
        settings.llm_default_tpm_limit,
        settings.llm_default_rpd_limit,
        settings.embedding_batch_size,
        settings.embedding_requests_per_minute,
        settings.embedding_retry_attempts,
        settings.embedding_dimension,
    )


def get_llm_orchestrator(
    settings: Annotated[Settings, Depends(get_settings)],
) -> LLMOrchestrator:
    key = _orchestrator_cache_key(settings)
    with _ORCHESTRATOR_LOCK:
        cached = _ORCHESTRATOR_CACHE.get(key)
        if cached is not None:
            _ORCHESTRATOR_CACHE.move_to_end(key)
            return cached
        created = LLMOrchestrator(settings)
        _ORCHESTRATOR_CACHE[key] = created
        while len(_ORCHESTRATOR_CACHE) > 8:
            _ORCHESTRATOR_CACHE.popitem(last=False)
        return created


def get_rag_service(
    settings: Annotated[Settings, Depends(get_settings)],
    repository: Annotated[ResearchRepository, Depends(get_research_repository)],
    orchestrator: Annotated[LLMOrchestrator, Depends(get_llm_orchestrator)],
) -> RagService:
    return RagService(settings, repository, orchestrator)


def get_research_rag_service(settings: Settings) -> RagService:
    repository = _repository_for_database(settings.research_database_url)
    _ensure_local_schema(repository, settings.research_database_url)
    orchestrator = get_llm_orchestrator(settings)
    return RagService(settings, repository, orchestrator)


def get_research_discovery_service(
    settings: Annotated[Settings, Depends(get_settings)],
    repository: Annotated[ResearchRepository, Depends(get_research_repository)],
) -> ResearchDiscoveryService:
    return ResearchDiscoveryService(settings, repository)


def get_worker_dispatcher(
    settings: Annotated[Settings, Depends(get_settings)],
    repository: Annotated[ResearchRepository, Depends(get_research_repository)],
    orchestrator: Annotated[LLMOrchestrator, Depends(get_llm_orchestrator)],
) -> WorkerJobDispatcher:
    cache_key = (
        id(repository),
        id(orchestrator),
        settings.worker_dispatch_mode,
        settings.azure_subscription_id,
        settings.azure_resource_group,
        settings.azure_worker_job_name,
        str(settings.data_dir),
        settings.document_storage_backend,
    )
    with _DISPATCHER_LOCK:
        cached = _DISPATCHER_CACHE.get(cache_key)
        if cached is not None:
            _DISPATCHER_CACHE.move_to_end(cache_key)
            return cached

        def _local_drain() -> None:
            worker = ResearchWorker(
                settings,
                repository=repository,
                orchestrator=orchestrator,
            )
            worker.drain_until_empty()

        dispatcher = WorkerJobDispatcher(settings, local_drain_fn=_local_drain)
        _DISPATCHER_CACHE[cache_key] = dispatcher
        while len(_DISPATCHER_CACHE) > 8:
            _DISPATCHER_CACHE.popitem(last=False)
        return dispatcher


def notify_if_configured(
    settings: Settings,
    byok_ctx: BYOKContext | None,
    dispatcher: WorkerJobDispatcher,
) -> None:
    """Trigger background worker drain only when ACA Job mode or an active LLM key is present."""
    if settings.worker_dispatch_mode == "manual_only":
        return
    has_byok_keys = bool(byok_ctx and byok_ctx.normalized_keys())
    if (
        settings.worker_dispatch_mode == "aca_job"
        or settings.has_any_platform_llm_key
        or has_byok_keys
    ):
        dispatcher.notify_work_queued()


def require_research_owner(
    principal: Annotated[dict[str, Any] | None, Depends(require_authenticated_client)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> str:
    return resolve_owner_sub(principal, settings)


def _coerce_byok_context(value: Any) -> BYOKContext | None:
    if value is None:
        return None
    if isinstance(value, BYOKContext):
        return value if (value.normalized_keys() or value.strict_byok) else None
    if isinstance(value, dict):
        raw_keys = value.get("keys")
        strict = bool(value.get("strict_byok", False))
        if isinstance(raw_keys, dict):
            ctx = BYOKContext(keys=raw_keys, strict_byok=strict)
            return ctx if (ctx.normalized_keys() or ctx.strict_byok) else None
    return None


def get_effective_byok(
    owner_sub: Annotated[str, Depends(require_research_owner)],
    settings: Annotated[Settings, Depends(get_settings)],
    repository: Annotated[ResearchRepository, Depends(get_research_repository)],
    request_byok: Annotated[dict[str, Any], Depends(get_request_byok)],
) -> BYOKContext | None:
    resolve_fn = getattr(repository, "resolve_byok_context", None)
    if callable(resolve_fn):
        resolved = resolve_fn(
            owner_sub,
            settings.byok_master_key,
            header_byok=request_byok,
        )
        return _coerce_byok_context(resolved)
    return _coerce_byok_context(request_byok)
