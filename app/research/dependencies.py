from functools import lru_cache
from typing import Annotated, Any

from fastapi import Depends, HTTPException

from app.core.auth import require_authenticated_client
from app.core.config import Settings, get_settings
from app.research.discovery import ResearchDiscoveryService
from app.research.store import ResearchRepository
from app.services.rag import RagService
from app.stores.milvus import MilvusStore


@lru_cache(maxsize=4)
def _repository_for_database(database_url: str) -> ResearchRepository:
    return ResearchRepository(database_url)


def get_research_repository(
    settings: Annotated[Settings, Depends(get_settings)],
) -> ResearchRepository:
    return _repository_for_database(settings.research_database_url)


def get_research_discovery_service(
    settings: Annotated[Settings, Depends(get_settings)],
    repository: Annotated[ResearchRepository, Depends(get_research_repository)],
) -> ResearchDiscoveryService:
    return ResearchDiscoveryService(settings, repository)


def get_research_rag_service(settings: Settings) -> RagService:
    if not settings.gemini_api_key:
        raise HTTPException(
            503,
            "Set GEMINI_API_KEY before requesting visual PDF analysis",
        )
    return RagService(settings, MilvusStore(settings))


def require_research_owner(
    principal: Annotated[dict[str, Any] | None, Depends(require_authenticated_client)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> str:
    if principal is not None:
        subject = principal.get("sub")
        if isinstance(subject, str) and subject.strip():
            return subject
        raise HTTPException(401, "Authenticated identity is missing a subject")
    if settings.app_environment == "production":
        raise HTTPException(401, "Authentication is required")
    return "local-development"
