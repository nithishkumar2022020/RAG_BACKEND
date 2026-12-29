import re
from datetime import UTC, date, datetime
from enum import StrEnum
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator


class ResearchSourceKind(StrEnum):
    UPLOADED_PDF = "uploaded_pdf"
    SCHOLARLY_RECORD = "scholarly_record"
    WEB_PAGE = "web_page"


class SourceAccessLevel(StrEnum):
    METADATA = "metadata"
    ABSTRACT = "abstract"
    FULL_TEXT = "full_text"
    USER_PROVIDED = "user_provided"


class EvidenceModality(StrEnum):
    TEXT = "text"
    FIGURE = "figure"
    TABLE = "table"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"


class ResearchRunStatus(StrEnum):
    QUEUED = "queued"
    PLANNING = "planning"
    SEARCHING = "searching"
    INGESTING = "ingesting"
    SYNTHESIZING = "synthesizing"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ClaimSupportStatus(StrEnum):
    SUPPORTED = "supported"
    PARTIAL = "partial"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"


class PaperOutputFormat(StrEnum):
    MARKDOWN = "markdown"
    DOCX = "docx"
    LATEX = "latex"
    BIBTEX = "bibtex"


class DraftReviewStatus(StrEnum):
    NEEDS_REVIEW = "needs_review"
    APPROVED = "approved"
    REJECTED = "rejected"


class WorkspaceRole(StrEnum):
    OWNER = "owner"
    EDITOR = "editor"
    VIEWER = "viewer"


class ResearchModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ResearchAuthor(ResearchModel):
    name: str = Field(min_length=1, max_length=300)
    identifier: str | None = Field(default=None, max_length=300)


class ResearchWorkspace(ResearchModel):
    workspace_id: UUID = Field(default_factory=uuid4)
    owner_sub: str = Field(min_length=1, max_length=255)
    title: str = Field(min_length=1, max_length=300)
    description: str | None = Field(default=None, max_length=4000)
    is_default_library: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("created_at")
    @classmethod
    def require_timezone_aware_created_at(cls, value: datetime) -> datetime:
        if value.utcoffset() is None:
            raise ValueError("created_at must include a timezone")
        return value


class ResearchWorkspaceCreate(ResearchModel):
    title: str = Field(min_length=1, max_length=300)
    description: str | None = Field(default=None, max_length=4000)


class WorkspaceMember(ResearchModel):
    workspace_id: UUID
    user_sub: str = Field(min_length=1, max_length=255)
    role: WorkspaceRole


class ResearchSource(ResearchModel):
    source_id: UUID = Field(default_factory=uuid4)
    workspace_id: UUID
    kind: ResearchSourceKind
    title: str = Field(min_length=1, max_length=1000)
    canonical_url: HttpUrl | None = None
    doi: str | None = Field(default=None, max_length=500)
    provider: str | None = Field(default=None, max_length=100)
    external_id: str | None = Field(default=None, max_length=500)
    open_access_url: HttpUrl | None = None
    authors: list[ResearchAuthor] = Field(default_factory=list, max_length=500)
    publisher: str | None = Field(default=None, max_length=500)
    published_at: date | None = None
    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    access_level: SourceAccessLevel
    license: str | None = Field(default=None, max_length=500)
    content_sha256: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")
    storage_key: str | None = Field(default=None, max_length=1000)
    ingestion_status: str = Field(default="completed", max_length=40)
    chunk_count: int = Field(default=0, ge=0)
    error_detail: str | None = Field(default=None, max_length=2000)

    @field_validator("doi")
    @classmethod
    def normalize_doi(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = re.sub(
            r"^https?://(dx\.)?doi\.org/",
            "",
            value.strip(),
            flags=re.IGNORECASE,
        )
        normalized = re.sub(r"^doi:\s*", "", normalized, flags=re.IGNORECASE)
        if normalized and not re.fullmatch(r"10\.\d{4,9}/\S+", normalized):
            raise ValueError("doi must use the DOI 10.<registrant>/<suffix> form")
        return normalized.casefold() or None

    @field_validator("retrieved_at")
    @classmethod
    def require_timezone_aware_retrieved_at(cls, value: datetime) -> datetime:
        if value.utcoffset() is None:
            raise ValueError("retrieved_at must include a timezone")
        return value


class SourceCandidate(ResearchModel):
    provider: str = Field(min_length=1, max_length=100)
    external_id: str | None = Field(default=None, max_length=500)
    kind: ResearchSourceKind
    title: str = Field(min_length=1, max_length=1000)
    canonical_url: HttpUrl
    doi: str | None = Field(default=None, max_length=500)
    authors: list[ResearchAuthor] = Field(default_factory=list, max_length=500)
    publisher: str | None = Field(default=None, max_length=500)
    published_at: date | None = None
    access_level: SourceAccessLevel = SourceAccessLevel.METADATA
    license: str | None = Field(default=None, max_length=500)
    open_access_url: HttpUrl | None = None
    abstract: str | None = Field(default=None, max_length=100_000)
    snippet: str | None = Field(default=None, max_length=20_000)

    @field_validator("doi")
    @classmethod
    def normalize_candidate_doi(cls, value: str | None) -> str | None:
        return ResearchSource.normalize_doi(value)

    def to_research_source(self, workspace_id: UUID) -> ResearchSource:
        return ResearchSource(
            workspace_id=workspace_id,
            kind=self.kind,
            title=self.title,
            canonical_url=self.canonical_url,
            doi=self.doi,
            provider=self.provider,
            external_id=self.external_id,
            open_access_url=self.open_access_url,
            authors=self.authors,
            publisher=self.publisher,
            published_at=self.published_at,
            access_level=self.access_level,
            license=self.license,
        )


class EvidenceLocator(ResearchModel):
    page: int | None = Field(default=None, ge=1)
    section: str | None = Field(default=None, max_length=1000)
    start_offset: int | None = Field(default=None, ge=0)
    end_offset: int | None = Field(default=None, ge=0)
    timestamp_ms: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_locator(self) -> "EvidenceLocator":
        if not any(
            value is not None
            for value in (
                self.page,
                self.section,
                self.start_offset,
                self.timestamp_ms,
            )
        ):
            raise ValueError("an evidence locator must identify a page, section, offset, or time")
        if (
            self.start_offset is not None
            and self.end_offset is not None
            and self.end_offset < self.start_offset
        ):
            raise ValueError("end_offset must be greater than or equal to start_offset")
        return self


class EvidenceSpan(ResearchModel):
    evidence_id: UUID = Field(default_factory=uuid4)
    source_id: UUID
    locator: EvidenceLocator
    modality: EvidenceModality = EvidenceModality.TEXT
    text: str = Field(min_length=1, max_length=100_000)
    extraction_method: str = Field(min_length=1, max_length=200)
    confidence: float | None = Field(default=None, ge=0, le=1)


class ResearchRunRequest(ResearchModel):
    workspace_id: UUID
    question: str = Field(min_length=5, max_length=4000)
    max_sources: int = Field(default=20, ge=1, le=100)
    max_tool_calls: int = Field(default=20, ge=1, le=100)
    max_runtime_seconds: int = Field(default=600, ge=30, le=3600)


class ResearchRun(ResearchModel):
    run_id: UUID = Field(default_factory=uuid4)
    workspace_id: UUID
    owner_sub: str = Field(min_length=1, max_length=255)
    question: str = Field(min_length=5, max_length=4000)
    max_sources: int = Field(default=20, ge=1, le=100)
    max_tool_calls: int = Field(default=20, ge=1, le=100)
    max_runtime_seconds: int = Field(default=600, ge=30, le=3600)
    status: ResearchRunStatus = ResearchRunStatus.QUEUED
    sub_questions: list[str] = Field(default_factory=list, max_length=20)
    reflection_rounds: int = Field(default=0, ge=0, le=10)
    cancel_requested_at: datetime | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    error_code: str | None = Field(default=None, max_length=100)

    @model_validator(mode="after")
    def require_timezone_aware_timestamps(self) -> "ResearchRun":
        if self.created_at.utcoffset() is None or self.updated_at.utcoffset() is None:
            raise ValueError("research run timestamps must include a timezone")
        if self.cancel_requested_at is not None and self.cancel_requested_at.utcoffset() is None:
            raise ValueError("cancel_requested_at must include a timezone")
        if self.updated_at < self.created_at:
            raise ValueError("updated_at cannot precede created_at")
        return self


class ClaimedResearchJob(ResearchModel):
    job_id: UUID
    run_id: UUID
    workspace_id: UUID
    owner_sub: str
    question: str
    max_sources: int = Field(ge=1, le=100)
    max_tool_calls: int = Field(ge=1, le=100)
    max_runtime_seconds: int = Field(ge=30, le=3600)
    attempt: int = Field(ge=1)
    lease_owner: str = Field(min_length=1, max_length=200)
    lease_expires_at: datetime


class ResearchClaim(ResearchModel):
    claim_id: UUID = Field(default_factory=uuid4)
    text: str = Field(min_length=1, max_length=4000)
    evidence_ids: list[UUID] = Field(default_factory=list, max_length=100)
    support_status: ClaimSupportStatus

    @model_validator(mode="after")
    def supported_claims_need_evidence(self) -> "ResearchClaim":
        if self.support_status == ClaimSupportStatus.SUPPORTED and not self.evidence_ids:
            raise ValueError("supported claims must reference at least one evidence span")
        if len(self.evidence_ids) != len(set(self.evidence_ids)):
            raise ValueError("evidence_ids must not contain duplicates")
        return self


class PaperSection(ResearchModel):
    heading: str = Field(min_length=1, max_length=300)
    content: str = Field(default="", max_length=100_000)
    claim_ids: list[UUID] = Field(default_factory=list, max_length=500)
    needs_researcher_input: bool = False


class ResearchPaperDraft(ResearchModel):
    draft_id: UUID = Field(default_factory=uuid4)
    workspace_id: UUID
    run_id: UUID
    title: str = Field(min_length=1, max_length=500)
    output_format: PaperOutputFormat = PaperOutputFormat.MARKDOWN
    sections: list[PaperSection] = Field(min_length=1, max_length=100)
    claims: list[ResearchClaim] = Field(default_factory=list, max_length=2000)
    review_status: DraftReviewStatus = DraftReviewStatus.NEEDS_REVIEW
    version: int = Field(default=1, ge=1)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("updated_at")
    @classmethod
    def require_timezone_aware_updated_at(cls, value: datetime) -> datetime:
        if value.utcoffset() is None:
            raise ValueError("updated_at must include a timezone")
        return value

    @model_validator(mode="after")
    def validate_section_claim_references(self) -> "ResearchPaperDraft":
        claim_ids = [claim.claim_id for claim in self.claims]
        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError("paper draft claim IDs must be unique")
        available = set(claim_ids)
        for section in self.sections:
            if not set(section.claim_ids).issubset(available):
                raise ValueError("paper section references a claim missing from this draft")
        return self
