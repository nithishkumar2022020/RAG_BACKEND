from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.research.models import (
    ResearchRunStatus,
    ResearchSource,
    SourceCandidate,
)

DiscoveryProvider = Literal[
    "openalex",
    "crossref",
    "arxiv",
    "semantic_scholar",
    "pubmed",
    "searxng",
]
BYOKProvider = Literal[
    "gemini",
    "groq",
    "cerebras",
    "github_models",
    "mistral",
    "sambanova",
    "openrouter",
    "cloudflare_ai",
    "voyage",
    "jina",
    "cohere",
    "openai",
]


class ResearchApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class DiscoverRequest(ResearchApiModel):
    query: str = Field(min_length=2, max_length=2000)
    providers: list[DiscoveryProvider] = Field(
        default_factory=lambda: ["openalex", "crossref", "arxiv"],
        min_length=1,
        max_length=6,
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
    is_default_library: bool = False
    created_at: datetime


class ResearchRunResponse(ResearchApiModel):
    run_id: UUID
    workspace_id: UUID
    question: str
    max_sources: int
    max_tool_calls: int
    max_runtime_seconds: int
    status: ResearchRunStatus
    sub_questions: list[str] = Field(default_factory=list)
    reflection_rounds: int = 0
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


class DraftSectionUpdate(ResearchApiModel):
    heading: str = Field(min_length=1, max_length=300)
    content: str = Field(default="", max_length=100_000)
    claim_ids: list[UUID] = Field(default_factory=list, max_length=500)
    needs_researcher_input: bool = False


class DraftUpdateRequest(ResearchApiModel):
    title: str | None = Field(default=None, min_length=1, max_length=500)
    sections: list[DraftSectionUpdate] | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )


class ChatThreadCreateRequest(ResearchApiModel):
    title: str | None = Field(default=None, min_length=1, max_length=300)
    source_ids: list[UUID] = Field(default_factory=list, max_length=100)


class ChatThreadResponse(ResearchApiModel):
    thread_id: UUID
    workspace_id: UUID
    title: str
    created_at: datetime
    updated_at: datetime | None = None
    message_count: int = Field(default=0, ge=0)


class ChatMessageRequest(ResearchApiModel):
    content: str = Field(min_length=1, max_length=16_000)
    source_ids: list[UUID] | None = Field(default=None, max_length=100)
    top_k: int = Field(default=6, ge=1, le=30)
    model_preference: str | None = Field(default=None, max_length=100)


class ChatMessageResponse(ResearchApiModel):
    message_id: UUID
    thread_id: UUID
    role: Literal["user", "assistant", "system"]
    content: str
    citations: list[dict[str, object]] = Field(default_factory=list)
    evidence_ids: list[UUID] = Field(default_factory=list)
    provider_used: str | None = None
    model_used: str | None = None
    created_at: datetime


class BYOKKeySaveRequest(ResearchApiModel):
    provider: BYOKProvider
    api_key: str = Field(min_length=8, max_length=500)
    label: str | None = Field(default=None, max_length=120)
    base_url: str | None = Field(default=None, max_length=500)
    default_model: str | None = Field(default=None, max_length=200)
    rpm_limit: int | None = Field(default=None, ge=1, le=10_000)


class BYOKKeyInfoResponse(ResearchApiModel):
    key_id: UUID
    provider: BYOKProvider
    masked_key: str
    label: str | None = None
    base_url: str | None = None
    default_model: str | None = None
    is_active: bool = True
    created_at: datetime
    last_used_at: datetime | None = None


class BYOKSettingsUpdateRequest(ResearchApiModel):
    strict_byok: bool = False
    preferred_provider: BYOKProvider | None = None
