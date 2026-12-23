from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.research.models import (
    ResearchRunStatus,
    ResearchSource,
    SourceCandidate,
)

DiscoveryProvider = Literal["openalex", "crossref", "arxiv", "searxng"]


class ResearchApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class DiscoverRequest(ResearchApiModel):
    query: str = Field(min_length=2, max_length=2000)
    providers: list[DiscoveryProvider] = Field(
        default_factory=lambda: ["openalex", "crossref", "arxiv"],
        min_length=1,
        max_length=4,
    )
    limit_per_provider: int = Field(default=10, ge=1, le=100)
    max_results: int = Field(default=100, ge=1, le=100)

    @field_validator("providers")
    @classmethod
    def require_unique_providers(
        cls,
        value: list[DiscoveryProvider],
    ) -> list[DiscoveryProvider]:
        if len(value) != len(set(value)):
            raise ValueError("providers must not contain duplicates")
        return value


class ProviderSearchError(ResearchApiModel):
    provider: DiscoveryProvider
    message: str


class DiscoverResponse(ResearchApiModel):
    sources: list[ResearchSource]
    candidates: list[SourceCandidate]
    provider_errors: list[ProviderSearchError] = Field(default_factory=list)


class WorkspaceResponse(ResearchApiModel):
    workspace_id: UUID
    title: str
    description: str | None
    created_at: datetime


class ResearchRunResponse(ResearchApiModel):
    run_id: UUID
    workspace_id: UUID
    question: str
    max_sources: int
    max_tool_calls: int
    max_runtime_seconds: int
    status: ResearchRunStatus
    cancel_requested_at: datetime | None
    created_at: datetime
    updated_at: datetime
    error_code: str | None


class RunSubmissionRequest(ResearchApiModel):
    question: str = Field(min_length=5, max_length=4000)
    max_sources: int = Field(default=20, ge=1, le=100)
    max_tool_calls: int = Field(default=20, ge=1, le=100)
    max_runtime_seconds: int = Field(default=600, ge=30, le=3600)


class ResearchRunEvent(ResearchApiModel):
    event_id: int
    event_type: str
    payload: dict[str, object]
    created_at: datetime


class DraftReviewRequest(ResearchApiModel):
    review_status: Literal["approved", "rejected"]
