import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from cryptography.exceptions import InvalidTag
from pgvector.sqlalchemy import Vector
from rank_bm25 import BM25Okapi
from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    TypeDecorator,
    UniqueConstraint,
    and_,
    bindparam,
    create_engine,
    delete,
    event,
    func,
    or_,
    select,
    text,
)
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from app.core.crypto import decrypt_secret, encrypt_secret, mask_api_key, sha256_text
from app.research.models import (
    ClaimedResearchJob,
    DraftReviewStatus,
    EvidenceLocator,
    EvidenceModality,
    EvidenceSpan,
    PaperOutputFormat,
    PaperSection,
    ResearchClaim,
    ResearchPaperDraft,
    ResearchRun,
    ResearchRunRequest,
    ResearchRunStatus,
    ResearchSource,
    ResearchSourceKind,
    ResearchWorkspace,
    ResearchWorkspaceCreate,
    SourceAccessLevel,
)
from app.research.validation import validate_claim_evidence_ids
from app.services.llm_orchestrator import SUPPORTED_PROVIDERS, BYOKContext
from app.services.retrieval import _compute_rrf, extract_search_terms, hybrid_search, tokenize

_IN_CLAUSE_BATCH_SIZE = 500


class Base(DeclarativeBase):
    pass


class UTCDateTime(TypeDecorator[datetime]):
    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Any) -> datetime | None:
        if value is None:
            return None
        if value.utcoffset() is None:
            raise ValueError("database timestamps must include a timezone")
        return value.astimezone(UTC)

    def process_result_value(self, value: datetime | None, dialect: Any) -> datetime | None:
        if value is not None and value.utcoffset() is None:
            return value.replace(tzinfo=UTC)
        return value


class EmbeddingVector(TypeDecorator[list[float]]):
    impl = JSON(none_as_null=True)
    cache_ok = True

    def __init__(self, dimension: int = 768) -> None:
        super().__init__()
        self.dimension = dimension

    def load_dialect_impl(self, dialect: Any) -> Any:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(Vector(self.dimension))
        return dialect.type_descriptor(JSON(none_as_null=True))

    def process_bind_param(
        self,
        value: list[float] | None,
        dialect: Any,
    ) -> list[float] | None:
        if value is None:
            return None
        floats = [float(item) for item in value]
        if dialect.name == "postgresql" and len(floats) != self.dimension:
            raise ValueError(
                f"Expected embedding vector of dimension {self.dimension}, got {len(floats)}"
            )
        return floats

    def process_result_value(
        self,
        value: Any,
        dialect: Any,
    ) -> list[float] | None:
        if value is None:
            return None
        return [float(item) for item in value]


class _ChatThreadDict(dict[str, Any]):
    """Dict matching ChatThreadResponse (extra='forbid') while exposing thread source_ids."""

    source_ids: list[UUID]

    def __init__(self, data: dict[str, Any], source_ids: list[UUID]) -> None:
        super().__init__(data)
        self.source_ids = source_ids

    def get(self, key: str, default: Any = None) -> Any:
        if key == "source_ids":
            return self.source_ids
        return super().get(key, default)

    def __getitem__(self, key: str) -> Any:
        if key == "source_ids":
            return self.source_ids
        return super().__getitem__(key)


class _ByokKeyInfoDict(dict[str, Any]):
    """Dict matching BYOKKeyInfoResponse (extra='forbid') while exposing rpm_limit."""

    rpm_limit: int | None

    def __init__(self, data: dict[str, Any], rpm_limit: int | None) -> None:
        super().__init__(data)
        self.rpm_limit = rpm_limit

    def get(self, key: str, default: Any = None) -> Any:
        if key == "rpm_limit":
            return self.rpm_limit
        return super().get(key, default)

    def __getitem__(self, key: str) -> Any:
        if key == "rpm_limit":
            return self.rpm_limit
        return super().__getitem__(key)


class _ByokSettingsDict(dict[str, Any]):
    """Dict matching BYOKSettingsUpdateRequest while exposing owner_sub and updated_at."""

    owner_sub: str
    updated_at: datetime | None

    def __init__(
        self,
        data: dict[str, Any],
        *,
        owner_sub: str,
        updated_at: datetime | None,
    ) -> None:
        super().__init__(data)
        self.owner_sub = owner_sub
        self.updated_at = updated_at

    def get(self, key: str, default: Any = None) -> Any:
        if key == "owner_sub":
            return self.owner_sub
        if key == "updated_at":
            return self.updated_at
        return super().get(key, default)

    def __getitem__(self, key: str) -> Any:
        if key == "owner_sub":
            return self.owner_sub
        if key == "updated_at":
            return self.updated_at
        return super().__getitem__(key)


class WorkspaceRow(Base):
    __tablename__ = "research_workspaces"

    workspace_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    owner_sub: Mapped[str] = mapped_column(String(255), index=True)
    title: Mapped[str] = mapped_column(String(300))
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_default_library: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(timezone=True))


class SourceRow(Base):
    __tablename__ = "research_sources"
    __table_args__ = (
        Index("uq_research_source_workspace_doi", "workspace_id", "doi", unique=True),
        Index("uq_research_source_workspace_url", "workspace_id", "canonical_url", unique=True),
        Index(
            "uq_research_source_workspace_hash",
            "workspace_id",
            "content_sha256",
            unique=True,
        ),
    )

    source_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    workspace_id: Mapped[str] = mapped_column(
        ForeignKey("research_workspaces.workspace_id", ondelete="CASCADE"),
    )
    kind: Mapped[str] = mapped_column(String(40))
    title: Mapped[str] = mapped_column(String(1000))
    canonical_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    doi: Mapped[str | None] = mapped_column(String(500), nullable=True)
    provider: Mapped[str | None] = mapped_column(String(100), nullable=True)
    external_id: Mapped[str | None] = mapped_column(String(500), nullable=True)
    open_access_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    authors: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    publisher: Mapped[str | None] = mapped_column(String(500), nullable=True)
    published_at: Mapped[date | None] = mapped_column(Date, nullable=True)
    retrieved_at: Mapped[datetime] = mapped_column(UTCDateTime(timezone=True))
    access_level: Mapped[str] = mapped_column(String(40))
    license: Mapped[str | None] = mapped_column(String(500), nullable=True)
    content_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    storage_key: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    ingestion_status: Mapped[str] = mapped_column(String(40), default="completed")
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    error_detail: Mapped[str | None] = mapped_column(Text, nullable=True)


class EvidenceRow(Base):
    __tablename__ = "research_evidence"
    __table_args__ = (
        Index("ix_research_evidence_source_page", "source_id", "page"),
    )

    evidence_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    source_id: Mapped[str] = mapped_column(
        ForeignKey("research_sources.source_id", ondelete="CASCADE"),
    )
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    section: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    chunk_index: Mapped[int] = mapped_column(Integer, default=0)
    start_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)
    end_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)
    timestamp_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    modality: Mapped[str] = mapped_column(String(40))
    text: Mapped[str] = mapped_column(Text)
    extraction_method: Mapped[str] = mapped_column(String(200))
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    embedding: Mapped[list[float] | None] = mapped_column(EmbeddingVector(768), nullable=True)


class EmbeddingCacheRow(Base):
    __tablename__ = "research_embedding_cache"

    text_sha256: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_name: Mapped[str] = mapped_column(String(200))
    dimension: Mapped[int] = mapped_column(Integer, default=768)
    embedding: Mapped[list[float]] = mapped_column(EmbeddingVector(768))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(timezone=True))


class PdfIngestionJobRow(Base):
    __tablename__ = "research_pdf_jobs"
    __table_args__ = (
        Index("ix_research_pdf_job_claim", "status", "available_at", "lease_expires_at"),
    )

    job_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    owner_sub: Mapped[str] = mapped_column(String(255), index=True)
    workspace_id: Mapped[str] = mapped_column(
        ForeignKey("research_workspaces.workspace_id", ondelete="CASCADE"),
        index=True,
    )
    source_id: Mapped[str] = mapped_column(
        ForeignKey("research_sources.source_id", ondelete="CASCADE"),
        index=True,
    )
    filename: Mapped[str] = mapped_column(String(1000))
    status: Mapped[str] = mapped_column(String(40))
    chunks: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    semantic_chunking: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    analyze_visuals: Mapped[bool] = mapped_column(Boolean, default=False)
    encrypted_byok: Mapped[str | None] = mapped_column(Text, nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    available_at: Mapped[datetime] = mapped_column(UTCDateTime(timezone=True))
    lease_owner: Mapped[str | None] = mapped_column(String(200), nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        UTCDateTime(timezone=True),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(timezone=True))


class ResearchRunRow(Base):
    __tablename__ = "research_runs"
    __table_args__ = (
        Index("ix_research_run_workspace_created", "workspace_id", "created_at"),
        UniqueConstraint(
            "owner_sub",
            "idempotency_key",
            name="uq_research_run_owner_idempotency",
        ),
    )

    run_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    workspace_id: Mapped[str] = mapped_column(
        ForeignKey("research_workspaces.workspace_id", ondelete="CASCADE"),
    )
    owner_sub: Mapped[str] = mapped_column(String(255), index=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(255), nullable=True)
    question: Mapped[str] = mapped_column(Text)
    max_sources: Mapped[int] = mapped_column(Integer, default=20)
    max_tool_calls: Mapped[int] = mapped_column(Integer, default=20)
    max_runtime_seconds: Mapped[int] = mapped_column(Integer, default=600)
    status: Mapped[str] = mapped_column(String(40), index=True)
    sub_questions: Mapped[list[str]] = mapped_column(JSON, default=list)
    reflection_rounds: Mapped[int] = mapped_column(Integer, default=0)
    encrypted_byok: Mapped[str | None] = mapped_column(Text, nullable=True)
    cancel_requested_at: Mapped[datetime | None] = mapped_column(
        UTCDateTime(timezone=True),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(timezone=True))
    error_code: Mapped[str | None] = mapped_column(String(100), nullable=True)


class ResearchRunEventRow(Base):
    __tablename__ = "research_run_events"
    __table_args__ = (Index("ix_research_run_event_cursor", "run_id", "event_id"),)

    event_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        ForeignKey("research_runs.run_id", ondelete="CASCADE"),
    )
    event_type: Mapped[str] = mapped_column(String(100))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(timezone=True))


class ResearchRunEvidenceRow(Base):
    __tablename__ = "research_run_evidence"

    run_id: Mapped[str] = mapped_column(
        ForeignKey("research_runs.run_id", ondelete="CASCADE"),
        primary_key=True,
    )
    evidence_id: Mapped[str] = mapped_column(
        ForeignKey("research_evidence.evidence_id", ondelete="CASCADE"),
        primary_key=True,
    )
    added_at: Mapped[datetime] = mapped_column(UTCDateTime(timezone=True))


class ResearchJobRow(Base):
    __tablename__ = "research_jobs"
    __table_args__ = (
        Index("ix_research_job_claim", "status", "available_at", "lease_expires_at"),
    )

    job_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    run_id: Mapped[str] = mapped_column(
        ForeignKey("research_runs.run_id", ondelete="CASCADE"),
        unique=True,
    )
    status: Mapped[str] = mapped_column(String(40))
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    available_at: Mapped[datetime] = mapped_column(UTCDateTime(timezone=True))
    lease_owner: Mapped[str | None] = mapped_column(String(200), nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        UTCDateTime(timezone=True),
        nullable=True,
    )
    last_error_code: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(timezone=True))


class PaperDraftRow(Base):
    __tablename__ = "research_paper_drafts"

    draft_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    workspace_id: Mapped[str] = mapped_column(
        ForeignKey("research_workspaces.workspace_id", ondelete="CASCADE"),
        index=True,
    )
    run_id: Mapped[str] = mapped_column(ForeignKey("research_runs.run_id", ondelete="CASCADE"))
    title: Mapped[str] = mapped_column(String(500))
    output_format: Mapped[str] = mapped_column(String(30))
    sections: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    claims: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    review_status: Mapped[str] = mapped_column(String(40))
    version: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(timezone=True))


class ChatThreadRow(Base):
    __tablename__ = "research_chat_threads"
    __table_args__ = (
        Index("ix_research_chat_thread_workspace", "workspace_id", "updated_at"),
    )

    thread_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    workspace_id: Mapped[str] = mapped_column(
        ForeignKey("research_workspaces.workspace_id", ondelete="CASCADE"),
    )
    owner_sub: Mapped[str] = mapped_column(String(255), index=True)
    title: Mapped[str] = mapped_column(String(300))
    source_ids: Mapped[list[str]] = mapped_column(JSON, default=list)
    message_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(timezone=True))


class ChatMessageRow(Base):
    __tablename__ = "research_chat_messages"
    __table_args__ = (
        Index("ix_research_chat_msg_thread_seq", "thread_id", "seq"),
    )

    message_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    thread_id: Mapped[str] = mapped_column(
        ForeignKey("research_chat_threads.thread_id", ondelete="CASCADE"),
    )
    seq: Mapped[int] = mapped_column(Integer, default=0)
    role: Mapped[str] = mapped_column(String(20))
    content: Mapped[str] = mapped_column(Text)
    citations: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    evidence_ids: Mapped[list[str]] = mapped_column(JSON, default=list)
    provider_used: Mapped[str | None] = mapped_column(String(100), nullable=True)
    model_used: Mapped[str | None] = mapped_column(String(200), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(timezone=True))


class UserApiKeyRow(Base):
    __tablename__ = "research_user_api_keys"
    __table_args__ = (
        Index("ix_research_user_api_keys_owner_provider", "owner_sub", "provider"),
        UniqueConstraint(
            "owner_sub",
            "provider",
            "key_sha256",
            name="uq_research_user_api_key_digest",
        ),
    )

    key_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    owner_sub: Mapped[str] = mapped_column(String(255), index=True)
    provider: Mapped[str] = mapped_column(String(40))
    key_sha256: Mapped[str] = mapped_column(String(64))
    encrypted_key: Mapped[str] = mapped_column(Text)
    masked_key: Mapped[str] = mapped_column(String(64))
    label: Mapped[str | None] = mapped_column(String(120), nullable=True)
    base_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    default_model: Mapped[str | None] = mapped_column(String(200), nullable=True)
    rpm_limit: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(timezone=True))
    last_used_at: Mapped[datetime | None] = mapped_column(
        UTCDateTime(timezone=True),
        nullable=True,
    )


class UserByokSettingsRow(Base):
    __tablename__ = "research_user_byok_settings"

    owner_sub: Mapped[str] = mapped_column(String(255), primary_key=True)
    strict_byok: Mapped[bool] = mapped_column(Boolean, default=False)
    preferred_provider: Mapped[str | None] = mapped_column(String(40), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(timezone=True))


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _format_pgvector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{float(v):.10g}" for v in vec) + "]"


class ResearchRepository:
    def __init__(self, database_url: str) -> None:
        url = make_url(database_url)
        is_sqlite = url.get_backend_name() == "sqlite"
        if is_sqlite and url.database not in {None, ":memory:"}:
            Path(url.database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        connect_args = {"check_same_thread": False} if is_sqlite else {}
        self.engine = create_engine(database_url, pool_pre_ping=True, connect_args=connect_args)
        if is_sqlite:
            @event.listens_for(self.engine, "connect")
            def _enable_sqlite_foreign_keys(dbapi_connection: Any, _record: Any) -> None:
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.close()

        self._sessions = sessionmaker(self.engine, expire_on_commit=False)

    def create_schema(self) -> None:
        if self.engine.dialect.name == "postgresql":
            with self.engine.begin() as conn:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(self.engine)
        if self.engine.dialect.name == "postgresql":
            with self.engine.begin() as conn:
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_research_evidence_embedding_hnsw "
                        "ON research_evidence USING hnsw (embedding vector_cosine_ops)"
                    )
                )
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_research_evidence_fts_gin "
                        "ON research_evidence USING gin "
                        "(to_tsvector('english', coalesce(section, '') || ' ' || text))"
                    )
                )

    def close(self) -> None:
        self.engine.dispose()

    # -------------------------------------------------------------------------
    # 1. Workspace & Source Lifecycle
    # -------------------------------------------------------------------------

    def create_workspace(
        self,
        owner_sub: str,
        request: ResearchWorkspaceCreate,
    ) -> ResearchWorkspace:
        workspace = ResearchWorkspace(
            owner_sub=owner_sub,
            title=request.title,
            description=request.description,
        )
        with self._sessions.begin() as session:
            session.add(
                WorkspaceRow(
                    workspace_id=str(workspace.workspace_id),
                    owner_sub=workspace.owner_sub,
                    title=workspace.title,
                    description=workspace.description,
                    is_default_library=workspace.is_default_library,
                    created_at=workspace.created_at,
                )
            )
        return workspace

    def get_or_create_default_workspace(self, owner_sub: str) -> ResearchWorkspace:
        with self._sessions.begin() as session:
            existing = session.scalar(
                select(WorkspaceRow)
                .where(
                    WorkspaceRow.owner_sub == owner_sub,
                    WorkspaceRow.is_default_library.is_(True),
                )
                .order_by(WorkspaceRow.created_at, WorkspaceRow.workspace_id)
                .limit(1)
            )
            if existing is not None:
                return self._workspace_model(existing)
            workspace = ResearchWorkspace(
                owner_sub=owner_sub,
                title="Quick PDF Library",
                is_default_library=True,
            )
            session.add(
                WorkspaceRow(
                    workspace_id=str(workspace.workspace_id),
                    owner_sub=workspace.owner_sub,
                    title=workspace.title,
                    description=workspace.description,
                    is_default_library=True,
                    created_at=workspace.created_at,
                )
            )
            return workspace

    def get_workspace(
        self,
        workspace_id: UUID,
        owner_sub: str,
    ) -> ResearchWorkspace | None:
        with self._sessions() as session:
            row = session.scalar(
                select(WorkspaceRow).where(
                    WorkspaceRow.workspace_id == str(workspace_id),
                    WorkspaceRow.owner_sub == owner_sub,
                )
            )
            return self._workspace_model(row) if row else None

    def list_workspaces(self, owner_sub: str) -> list[ResearchWorkspace]:
        with self._sessions() as session:
            rows = session.scalars(
                select(WorkspaceRow)
                .where(WorkspaceRow.owner_sub == owner_sub)
                .order_by(WorkspaceRow.created_at, WorkspaceRow.workspace_id)
            )
            return [self._workspace_model(row) for row in rows]

    def delete_workspace(self, workspace_id: UUID, owner_sub: str) -> list[str] | None:
        with self._sessions.begin() as session:
            workspace = session.scalar(
                select(WorkspaceRow).where(
                    WorkspaceRow.workspace_id == str(workspace_id),
                    WorkspaceRow.owner_sub == owner_sub,
                )
            )
            if workspace is None:
                return None
            pdf_source_ids = list(
                session.scalars(
                    select(SourceRow.source_id)
                    .where(
                        SourceRow.workspace_id == str(workspace_id),
                        SourceRow.kind == ResearchSourceKind.UPLOADED_PDF.value,
                    )
                    .order_by(SourceRow.retrieved_at, SourceRow.source_id)
                )
            )
            session.execute(
                delete(WorkspaceRow).where(
                    WorkspaceRow.workspace_id == str(workspace_id),
                    WorkspaceRow.owner_sub == owner_sub,
                )
            )
            return pdf_source_ids

    def add_source(self, source: ResearchSource, owner_sub: str) -> ResearchSource:
        criteria = []
        if source.doi:
            criteria.append(SourceRow.doi == source.doi)
        if source.canonical_url:
            criteria.append(SourceRow.canonical_url == str(source.canonical_url))
        if source.content_sha256:
            criteria.append(SourceRow.content_sha256 == source.content_sha256)
        try:
            with self._sessions.begin() as session:
                workspace = session.scalar(
                    select(WorkspaceRow).where(
                        WorkspaceRow.workspace_id == str(source.workspace_id),
                        WorkspaceRow.owner_sub == owner_sub,
                    )
                )
                if workspace is None:
                    raise ValueError("Research workspace not found")
                duplicates = (
                    session.scalars(
                        select(SourceRow).where(
                            SourceRow.workspace_id == str(source.workspace_id),
                            or_(*criteria),
                        )
                    ).all()
                    if criteria
                    else []
                )
                if len(duplicates) > 1:
                    raise ValueError("Source identifiers conflict with multiple existing records")
                if duplicates:
                    return self._source_model(duplicates[0])
                row = SourceRow(
                    source_id=str(source.source_id),
                    workspace_id=str(source.workspace_id),
                    kind=source.kind.value,
                    title=source.title,
                    canonical_url=str(source.canonical_url) if source.canonical_url else None,
                    doi=source.doi,
                    provider=source.provider,
                    external_id=source.external_id,
                    open_access_url=(
                        str(source.open_access_url) if source.open_access_url else None
                    ),
                    authors=[author.model_dump(mode="json") for author in source.authors],
                    publisher=source.publisher,
                    published_at=source.published_at,
                    retrieved_at=source.retrieved_at,
                    access_level=source.access_level.value,
                    license=source.license,
                    content_sha256=source.content_sha256,
                    storage_key=source.storage_key,
                    ingestion_status=source.ingestion_status,
                    chunk_count=source.chunk_count,
                    error_detail=source.error_detail,
                )
                session.add(row)
        except IntegrityError:
            with self._sessions() as session:
                duplicates = (
                    session.scalars(
                        select(SourceRow).where(
                            SourceRow.workspace_id == str(source.workspace_id),
                            or_(*criteria),
                        )
                    ).all()
                    if criteria
                    else []
                )
                if len(duplicates) == 1:
                    return self._source_model(duplicates[0])
                if len(duplicates) > 1:
                    raise ValueError(
                        "Source identifiers conflict with multiple existing records"
                    )
            raise
        return source

    def get_source(self, source_id: UUID, owner_sub: str) -> ResearchSource | None:
        with self._sessions() as session:
            row = session.scalar(
                select(SourceRow)
                .join(WorkspaceRow, WorkspaceRow.workspace_id == SourceRow.workspace_id)
                .where(
                    SourceRow.source_id == str(source_id),
                    WorkspaceRow.owner_sub == owner_sub,
                )
            )
            return self._source_model(row) if row is not None else None

    def list_sources(self, workspace_id: UUID, owner_sub: str) -> list[ResearchSource] | None:
        with self._sessions() as session:
            workspace = session.scalar(
                select(WorkspaceRow.workspace_id).where(
                    WorkspaceRow.workspace_id == str(workspace_id),
                    WorkspaceRow.owner_sub == owner_sub,
                )
            )
            if workspace is None:
                return None
            rows = session.scalars(
                select(SourceRow)
                .where(SourceRow.workspace_id == str(workspace_id))
                .order_by(SourceRow.retrieved_at, SourceRow.source_id)
            )
            return [self._source_model(row) for row in rows]

    def delete_source(self, source_id: UUID, owner_sub: str) -> ResearchSource | None:
        with self._sessions.begin() as session:
            row = session.scalar(
                select(SourceRow)
                .join(WorkspaceRow, WorkspaceRow.workspace_id == SourceRow.workspace_id)
                .where(
                    SourceRow.source_id == str(source_id),
                    WorkspaceRow.owner_sub == owner_sub,
                )
            )
            if row is None:
                return None
            deleted_source = self._source_model(row)
            session.execute(
                delete(SourceRow).where(SourceRow.source_id == str(source_id))
            )
            return deleted_source

    def update_source_ingestion(
        self,
        source_id: UUID,
        owner_sub: str,
        *,
        status: str,
        chunk_count: int | None = None,
        storage_key: str | None = None,
        error_detail: str | None = None,
    ) -> ResearchSource | None:
        with self._sessions.begin() as session:
            row = session.scalar(
                select(SourceRow)
                .join(WorkspaceRow, WorkspaceRow.workspace_id == SourceRow.workspace_id)
                .where(
                    SourceRow.source_id == str(source_id),
                    WorkspaceRow.owner_sub == owner_sub,
                )
            )
            if row is None:
                return None
            row.ingestion_status = status
            if chunk_count is not None:
                row.chunk_count = chunk_count
            if storage_key is not None:
                row.storage_key = storage_key
            if error_detail is not None:
                row.error_detail = error_detail[:2000] if error_detail else None
            elif status == "completed":
                row.error_detail = None
            return self._source_model(row)

    def mark_source_fetched(
        self,
        source_id: UUID,
        owner_sub: str,
        content_sha256: str,
    ) -> ResearchSource | None:
        source_workspace_id: str | None = None
        try:
            with self._sessions.begin() as session:
                source = session.scalar(
                    select(SourceRow)
                    .join(WorkspaceRow)
                    .where(
                        SourceRow.source_id == str(source_id),
                        WorkspaceRow.owner_sub == owner_sub,
                    )
                )
                if source is None:
                    return None
                source_workspace_id = source.workspace_id
                duplicate = session.scalar(
                    select(SourceRow).where(
                        SourceRow.workspace_id == source.workspace_id,
                        SourceRow.content_sha256 == content_sha256,
                        SourceRow.source_id != source.source_id,
                    )
                )
                if duplicate is not None:
                    return self._source_model(duplicate)
                source.content_sha256 = content_sha256
                source.access_level = SourceAccessLevel.FULL_TEXT.value
                source.retrieved_at = datetime.now(UTC)
                return self._source_model(source)
        except IntegrityError:
            with self._sessions() as session:
                duplicate = session.scalar(
                    select(SourceRow)
                    .join(WorkspaceRow)
                    .where(
                        SourceRow.workspace_id == source_workspace_id,
                        SourceRow.content_sha256 == content_sha256,
                        WorkspaceRow.owner_sub == owner_sub,
                    )
                )
                if duplicate is not None:
                    return self._source_model(duplicate)
            raise

    # -------------------------------------------------------------------------
    # 2. Evidence, Embedding Cache & Unified Hybrid RRF Retrieval
    # -------------------------------------------------------------------------

    def add_evidence(
        self,
        workspace_id: UUID,
        owner_sub: str,
        spans: list[EvidenceSpan],
    ) -> None:
        if not spans:
            return
        with self._sessions.begin() as session:
            source_ids = {str(span.source_id) for span in spans}
            owned_source_ids = set(
                session.scalars(
                    select(SourceRow.source_id)
                    .join(WorkspaceRow)
                    .where(
                        SourceRow.source_id.in_(source_ids),
                        SourceRow.workspace_id == str(workspace_id),
                        WorkspaceRow.owner_sub == owner_sub,
                    )
                )
            )
            if owned_source_ids != source_ids:
                raise ValueError("One or more research sources were not found in this workspace")
            existing_keys = {
                (
                    row.source_id,
                    row.page,
                    row.section,
                    row.start_offset,
                    row.end_offset,
                    row.timestamp_ms,
                    row.modality,
                    row.extraction_method,
                    row.text,
                )
                for row in session.execute(
                    select(
                        EvidenceRow.source_id,
                        EvidenceRow.page,
                        EvidenceRow.section,
                        EvidenceRow.start_offset,
                        EvidenceRow.end_offset,
                        EvidenceRow.timestamp_ms,
                        EvidenceRow.modality,
                        EvidenceRow.extraction_method,
                        EvidenceRow.text,
                    ).where(EvidenceRow.source_id.in_(source_ids))
                )
            }
            new_spans = [
                span
                for span in spans
                if (
                    str(span.source_id),
                    span.locator.page,
                    span.locator.section,
                    span.locator.start_offset,
                    span.locator.end_offset,
                    span.locator.timestamp_ms,
                    span.modality.value,
                    span.extraction_method,
                    span.text,
                )
                not in existing_keys
            ]
            if not new_spans:
                return
            session.add_all(
                [
                    EvidenceRow(
                        evidence_id=str(span.evidence_id),
                        source_id=str(span.source_id),
                        page=span.locator.page,
                        section=span.locator.section,
                        chunk_index=index,
                        start_offset=span.locator.start_offset,
                        end_offset=span.locator.end_offset,
                        timestamp_ms=span.locator.timestamp_ms,
                        modality=span.modality.value,
                        text=span.text,
                        extraction_method=span.extraction_method,
                        confidence=span.confidence,
                    )
                    for index, span in enumerate(new_spans)
                ]
            )

    def list_evidence(
        self,
        source_id: UUID,
        owner_sub: str,
    ) -> list[EvidenceSpan] | None:
        with self._sessions() as session:
            owned_source = session.scalar(
                select(SourceRow.source_id)
                .join(WorkspaceRow)
                .where(
                    SourceRow.source_id == str(source_id),
                    WorkspaceRow.owner_sub == owner_sub,
                )
            )
            if owned_source is None:
                return None
            rows = session.scalars(
                select(EvidenceRow)
                .where(EvidenceRow.source_id == str(source_id))
                .order_by(
                    EvidenceRow.page,
                    EvidenceRow.chunk_index,
                    EvidenceRow.start_offset,
                    EvidenceRow.evidence_id,
                )
            )
            return [self._evidence_model(row) for row in rows]

    def get_evidence_by_ids(
        self,
        workspace_id: UUID,
        owner_sub: str,
        evidence_ids: list[UUID],
    ) -> list[EvidenceSpan]:
        requested = list({str(evidence_id) for evidence_id in evidence_ids})
        if not requested:
            return []
        found: list[EvidenceSpan] = []
        with self._sessions() as session:
            for start in range(0, len(requested), _IN_CLAUSE_BATCH_SIZE):
                batch = requested[start : start + _IN_CLAUSE_BATCH_SIZE]
                rows = session.scalars(
                    select(EvidenceRow)
                    .join(SourceRow)
                    .join(WorkspaceRow)
                    .where(
                        EvidenceRow.evidence_id.in_(batch),
                        SourceRow.workspace_id == str(workspace_id),
                        WorkspaceRow.owner_sub == owner_sub,
                    )
                )
                found.extend(self._evidence_model(row) for row in rows)
        return found

    def lookup_embedding_cache(self, hashes: list[str]) -> dict[str, list[float]]:
        unique_hashes = list({h.strip() for h in hashes if h and h.strip()})
        if not unique_hashes:
            return {}
        cached: dict[str, list[float]] = {}
        with self._sessions() as session:
            for start in range(0, len(unique_hashes), _IN_CLAUSE_BATCH_SIZE):
                batch = unique_hashes[start : start + _IN_CLAUSE_BATCH_SIZE]
                rows = session.scalars(
                    select(EmbeddingCacheRow).where(
                        EmbeddingCacheRow.text_sha256.in_(batch)
                    )
                )
                for row in rows:
                    if row.embedding is not None:
                        cached[row.text_sha256] = list(row.embedding)
        return cached

    def store_embedding_cache(
        self,
        vectors_by_hash: dict[str, list[float]],
        model_name: str,
    ) -> None:
        cleaned = {
            h.strip(): [float(x) for x in vec]
            for h, vec in vectors_by_hash.items()
            if h and h.strip() and vec
        }
        if not cleaned:
            return
        now = datetime.now(UTC)
        keys = list(cleaned.keys())
        with self._sessions.begin() as session:
            existing_rows: dict[str, EmbeddingCacheRow] = {}
            for start in range(0, len(keys), _IN_CLAUSE_BATCH_SIZE):
                batch = keys[start : start + _IN_CLAUSE_BATCH_SIZE]
                for row in session.scalars(
                    select(EmbeddingCacheRow).where(
                        EmbeddingCacheRow.text_sha256.in_(batch)
                    )
                ):
                    existing_rows[row.text_sha256] = row

            for digest, vec in cleaned.items():
                existing = existing_rows.get(digest)
                if existing is not None:
                    existing.model_name = model_name
                    existing.dimension = len(vec)
                    existing.embedding = vec
                else:
                    try:
                        with session.begin_nested():
                            session.add(
                                EmbeddingCacheRow(
                                    text_sha256=digest,
                                    model_name=model_name,
                                    dimension=len(vec),
                                    embedding=vec,
                                    created_at=now,
                                )
                            )
                            session.flush()
                    except IntegrityError:
                        concurrent = session.get(EmbeddingCacheRow, digest)
                        if concurrent is not None:
                            concurrent.model_name = model_name
                            concurrent.dimension = len(vec)
                            concurrent.embedding = vec

    def missing_evidence_embeddings(
        self,
        workspace_id: UUID,
        evidence_ids: list[UUID],
    ) -> list[UUID]:
        ordered_unique: list[UUID] = list(dict.fromkeys(evidence_ids))
        if not ordered_unique:
            return []
        str_ids = [str(eid) for eid in ordered_unique]
        missing_set: set[str] = set()
        with self._sessions() as session:
            for start in range(0, len(str_ids), _IN_CLAUSE_BATCH_SIZE):
                batch = str_ids[start : start + _IN_CLAUSE_BATCH_SIZE]
                rows = session.scalars(
                    select(EvidenceRow.evidence_id)
                    .join(SourceRow)
                    .where(
                        SourceRow.workspace_id == str(workspace_id),
                        EvidenceRow.evidence_id.in_(batch),
                        EvidenceRow.embedding.is_(None),
                    )
                )
                missing_set.update(rows)
        return [eid for eid in ordered_unique if str(eid) in missing_set]

    def save_evidence_embeddings(
        self,
        workspace_id: UUID,
        embeddings_by_id: dict[UUID, list[float]],
    ) -> int:
        if not embeddings_by_id:
            return 0
        by_str_id = {
            str(eid): [float(x) for x in vec]
            for eid, vec in embeddings_by_id.items()
            if vec
        }
        if not by_str_id:
            return 0
        str_ids = list(by_str_id.keys())
        updated = 0
        with self._sessions.begin() as session:
            for start in range(0, len(str_ids), _IN_CLAUSE_BATCH_SIZE):
                batch = str_ids[start : start + _IN_CLAUSE_BATCH_SIZE]
                rows = session.scalars(
                    select(EvidenceRow)
                    .join(SourceRow)
                    .where(
                        SourceRow.workspace_id == str(workspace_id),
                        EvidenceRow.evidence_id.in_(batch),
                    )
                )
                for row in rows:
                    row.embedding = by_str_id[row.evidence_id]
                    updated += 1
        return updated

    def upsert_document_chunks(
        self,
        workspace_id: UUID,
        owner_sub: str,
        source_id: UUID,
        chunks: list[dict[str, Any]],
        vectors: list[list[float]],
    ) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("Chunk count and embedding vector count must match")
        with self._sessions.begin() as session:
            source = session.scalar(
                select(SourceRow)
                .join(WorkspaceRow, WorkspaceRow.workspace_id == SourceRow.workspace_id)
                .where(
                    SourceRow.source_id == str(source_id),
                    SourceRow.workspace_id == str(workspace_id),
                    WorkspaceRow.owner_sub == owner_sub,
                )
            )
            if source is None:
                raise ValueError("Research source not found in this workspace")

            session.execute(
                delete(EvidenceRow).where(EvidenceRow.source_id == str(source_id))
            )

            seen_ids: set[str] = set()
            new_rows: list[EvidenceRow] = []
            for idx, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True)):
                page = chunk.get("page")
                chunk_idx = int(chunk.get("chunk_index", idx))
                raw_id = chunk.get("evidence_id") or chunk.get("id")
                ev_id_str: str | None = None
                if raw_id is not None:
                    try:
                        ev_id_str = str(UUID(str(raw_id)))
                    except (ValueError, TypeError):
                        ev_id_str = None
                if not ev_id_str or ev_id_str in seen_ids:
                    ev_id_str = str(
                        uuid5(NAMESPACE_URL, f"{source_id}:{page}:{chunk_idx}:{idx}")
                    )
                seen_ids.add(ev_id_str)

                modality_val = str(
                    chunk.get("modality") or EvidenceModality.TEXT.value
                )
                extraction_val = str(
                    chunk.get("extraction_method") or "pdf_text"
                )[:200]
                section_raw = chunk.get("section")
                section_val = str(section_raw)[:1000] if section_raw else None

                new_rows.append(
                    EvidenceRow(
                        evidence_id=ev_id_str,
                        source_id=str(source_id),
                        page=int(page) if page is not None else None,
                        section=section_val,
                        chunk_index=chunk_idx,
                        start_offset=(
                            int(chunk["start_offset"])
                            if chunk.get("start_offset") is not None
                            else None
                        ),
                        end_offset=(
                            int(chunk["end_offset"])
                            if chunk.get("end_offset") is not None
                            else None
                        ),
                        timestamp_ms=(
                            int(chunk["timestamp_ms"])
                            if chunk.get("timestamp_ms") is not None
                            else None
                        ),
                        modality=modality_val,
                        text=str(chunk["text"]),
                        extraction_method=extraction_val,
                        confidence=(
                            float(chunk["confidence"])
                            if chunk.get("confidence") is not None
                            else None
                        ),
                        embedding=[float(x) for x in vector] if vector else None,
                    )
                )

            if new_rows:
                session.add_all(new_rows)
            source.ingestion_status = "completed"
            source.chunk_count = len(new_rows)
            source.error_detail = None
            return len(new_rows)

    def hybrid_search_workspace(
        self,
        workspace_id: UUID,
        owner_sub: str,
        query: str,
        query_vector: list[float] | None = None,
        *,
        source_ids: list[UUID] | None = None,
        candidates: int = 20,
        top_k: int = 6,
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        if top_k <= 0 or candidates <= 0:
            return []
        if source_ids is not None and len(source_ids) == 0:
            return []

        if self.engine.dialect.name == "postgresql" and query_vector is not None:
            return self._hybrid_search_postgresql(
                workspace_id=workspace_id,
                owner_sub=owner_sub,
                query=query,
                query_vector=query_vector,
                source_ids=source_ids,
                candidates=candidates,
                top_k=top_k,
                rrf_k=rrf_k,
            )

        return self._hybrid_search_python(
            workspace_id=workspace_id,
            owner_sub=owner_sub,
            query=query,
            query_vector=query_vector,
            source_ids=source_ids,
            candidates=candidates,
            top_k=top_k,
            rrf_k=rrf_k,
        )

    def _hybrid_search_postgresql(
        self,
        *,
        workspace_id: UUID,
        owner_sub: str,
        query: str,
        query_vector: list[float],
        source_ids: list[UUID] | None,
        candidates: int,
        top_k: int,
        rrf_k: int,
    ) -> list[dict[str, Any]]:
        terms = extract_search_terms(query, max_terms=16)
        or_fts_query = " or ".join(terms) if terms else query.strip()
        raw_query = query.strip()
        qvec_literal = _format_pgvector_literal(query_vector)
        source_filter_clause = (
            "AND s.source_id IN :source_ids" if source_ids is not None else ""
        )

        sql_stmt = text(
            f"""
            WITH scoped AS NOT MATERIALIZED (
                SELECT
                    e.evidence_id,
                    e.source_id,
                    s.title AS source_title,
                    s.doi,
                    e.page,
                    e.section,
                    e.chunk_index,
                    e.start_offset,
                    e.end_offset,
                    e.modality,
                    e.text,
                    e.extraction_method,
                    e.embedding
                FROM research_evidence AS e
                JOIN research_sources AS s ON s.source_id = e.source_id
                JOIN research_workspaces AS w ON w.workspace_id = s.workspace_id
                WHERE w.workspace_id = :workspace_id
                  AND w.owner_sub = :owner_sub
                  {source_filter_clause}
            ),
            dense_ranked AS (
                SELECT
                    evidence_id,
                    ROW_NUMBER() OVER (
                        ORDER BY (embedding <=> CAST(:qvec AS vector)) ASC, evidence_id ASC
                    ) AS d_rank
                FROM scoped
                WHERE embedding IS NOT NULL
                ORDER BY (embedding <=> CAST(:qvec AS vector)) ASC, evidence_id ASC
                LIMIT :candidates
            ),
            lexical_scored AS (
                SELECT
                    evidence_id,
                    ts_rank_cd(
                        to_tsvector('english', coalesce(section, '') || ' ' || text),
                        websearch_to_tsquery('english', :or_query)
                    ) + 2.0 * ts_rank_cd(
                        to_tsvector('english', coalesce(section, '') || ' ' || text),
                        websearch_to_tsquery('english', :query)
                    ) AS l_score
                FROM scoped
                WHERE :or_query <> ''
                  AND to_tsvector('english', coalesce(section, '') || ' ' || text)
                      @@ websearch_to_tsquery('english', :or_query)
            ),
            lexical_ranked AS (
                SELECT
                    evidence_id,
                    l_score,
                    ROW_NUMBER() OVER (
                        ORDER BY l_score DESC, evidence_id ASC
                    ) AS l_rank
                FROM lexical_scored
                WHERE l_score > 0
                ORDER BY l_score DESC, evidence_id ASC
                LIMIT :candidates
            ),
            fused AS (
                SELECT
                    COALESCE(d.evidence_id, l.evidence_id) AS evidence_id,
                    COALESCE(1.0 / (:rrf_k + d.d_rank), 0.0)
                      + COALESCE(1.0 / (:rrf_k + l.l_rank), 0.0) AS rrf_score,
                    COALESCE(l.l_score, 0.0) AS l_score,
                    COALESCE(d.d_rank, :fallback_rank) AS d_rank
                FROM dense_ranked AS d
                FULL OUTER JOIN lexical_ranked AS l ON d.evidence_id = l.evidence_id
            )
            SELECT
                sc.evidence_id,
                sc.source_id,
                sc.source_title,
                sc.doi,
                sc.page,
                sc.section,
                sc.chunk_index,
                sc.start_offset,
                sc.end_offset,
                sc.modality,
                sc.text,
                sc.extraction_method,
                f.rrf_score
            FROM fused AS f
            JOIN scoped AS sc ON sc.evidence_id = f.evidence_id
            ORDER BY f.rrf_score DESC, f.l_score DESC, f.d_rank ASC, sc.evidence_id ASC
            LIMIT :top_k
            """
        )

        params: dict[str, Any] = {
            "workspace_id": str(workspace_id),
            "owner_sub": owner_sub,
            "qvec": qvec_literal,
            "query": raw_query,
            "or_query": or_fts_query,
            "candidates": candidates,
            "top_k": top_k,
            "rrf_k": rrf_k,
            "fallback_rank": candidates + 1,
        }
        if source_ids is not None:
            sql_stmt = sql_stmt.bindparams(bindparam("source_ids", expanding=True))
            params["source_ids"] = [str(sid) for sid in source_ids]

        with self._sessions() as session:
            rows = session.execute(sql_stmt, params).mappings().all()

        return [
            {
                "id": str(row["evidence_id"]),
                "evidence_id": UUID(str(row["evidence_id"])),
                "source_id": UUID(str(row["source_id"])),
                "document_id": str(row["source_id"]),
                "filename": row["source_title"],
                "source_title": row["source_title"],
                "doi": row["doi"],
                "page": row["page"] or 1,
                "section": row["section"],
                "chunk_index": int(row["chunk_index"] or 0),
                "start_offset": row["start_offset"],
                "end_offset": row["end_offset"],
                "modality": row["modality"],
                "text": row["text"],
                "extraction_method": row["extraction_method"],
                "rrf_score": float(row["rrf_score"]),
            }
            for row in rows
        ]

    def _hybrid_search_python(
        self,
        *,
        workspace_id: UUID,
        owner_sub: str,
        query: str,
        query_vector: list[float] | None,
        source_ids: list[UUID] | None,
        candidates: int,
        top_k: int,
        rrf_k: int,
    ) -> list[dict[str, Any]]:
        stmt = (
            select(EvidenceRow, SourceRow.title, SourceRow.doi)
            .join(SourceRow, SourceRow.source_id == EvidenceRow.source_id)
            .join(WorkspaceRow, WorkspaceRow.workspace_id == SourceRow.workspace_id)
            .where(
                WorkspaceRow.workspace_id == str(workspace_id),
                WorkspaceRow.owner_sub == owner_sub,
            )
            .order_by(
                SourceRow.title.asc(),
                func.coalesce(EvidenceRow.page, 0).asc(),
                EvidenceRow.chunk_index.asc(),
                func.coalesce(EvidenceRow.start_offset, 0).asc(),
                EvidenceRow.evidence_id.asc(),
            )
        )
        if source_ids is not None:
            stmt = stmt.where(SourceRow.source_id.in_([str(sid) for sid in source_ids]))

        with self._sessions() as session:
            fetched = session.execute(stmt).all()

        if not fetched:
            return []

        original_text_by_id: dict[str, str] = {}
        chunks_for_search: list[dict[str, Any]] = []
        scored_dense: list[tuple[float, str, dict[str, Any]]] = []

        for ev_row, source_title, doi in fetched:
            ev_id_str = ev_row.evidence_id
            original_text_by_id[ev_id_str] = ev_row.text
            searchable_text = (
                f"{ev_row.section}\n{ev_row.text}" if ev_row.section else ev_row.text
            )
            chunk_dict: dict[str, Any] = {
                "id": ev_id_str,
                "evidence_id": UUID(ev_id_str),
                "source_id": UUID(ev_row.source_id),
                "document_id": ev_row.source_id,
                "filename": source_title,
                "source_title": source_title,
                "doi": doi,
                "page": ev_row.page or 1,
                "section": ev_row.section,
                "chunk_index": int(ev_row.chunk_index or 0),
                "start_offset": ev_row.start_offset,
                "end_offset": ev_row.end_offset,
                "modality": ev_row.modality,
                "text": searchable_text,
                "extraction_method": ev_row.extraction_method,
                "rrf_score": 0.0,
            }
            chunks_for_search.append(chunk_dict)

            if query_vector is not None and ev_row.embedding is not None:
                sim = _cosine_similarity(query_vector, ev_row.embedding)
                scored_dense.append((sim, ev_id_str, chunk_dict))

        dense_results: list[dict[str, Any]] = []
        if query_vector is not None and scored_dense:
            scored_dense.sort(key=lambda item: (-item[0], item[1]))
            dense_results = [item[2] for item in scored_dense[:candidates]]

        fused = hybrid_search(
            query=query,
            dense_results=dense_results,
            chunks=chunks_for_search,
            candidates=candidates,
            top_k=top_k,
            rrf_k=rrf_k,
        )
        if not fused:
            return []

        # Compute exact RRF scores matching hybrid_search's dense + lexical candidate lists
        corpus = [tokenize(c["text"]) for c in chunks_for_search]
        query_tokens = tokenize(query)
        lexical_results: list[dict[str, Any]] = []
        if query_tokens and any(corpus):
            bm25 = BM25Okapi(corpus)
            for term, idf_val in list(bm25.idf.items()):
                if idf_val <= 0.0:
                    bm25.idf[term] = 1e-3
            raw_scores = bm25.get_scores(query_tokens)
            lex_indices = sorted(
                (i for i in range(len(chunks_for_search)) if float(raw_scores[i]) > 0.0),
                key=lambda i: (-float(raw_scores[i]), i),
            )[:candidates]
            lexical_results = [chunks_for_search[i] for i in lex_indices]

        rrf_scores, _, _, _ = _compute_rrf(
            [dense_results[:candidates], lexical_results],
            constant=rrf_k,
        )

        output: list[dict[str, Any]] = []
        for item in fused:
            cid = str(item["id"])
            result_item = dict(item)
            result_item["text"] = original_text_by_id[cid]
            result_item["rrf_score"] = float(rrf_scores.get(cid, 0.0))
            output.append(result_item)
        return output

    def get_all_source_chunks(
        self,
        owner_sub: str,
        source_ids: list[UUID],
        max_chunks: int = 10_000,
    ) -> list[dict[str, Any]]:
        if not source_ids or max_chunks <= 0:
            return []
        str_source_ids = list({str(sid) for sid in source_ids})
        stmt = (
            select(EvidenceRow, SourceRow.title, SourceRow.doi)
            .join(SourceRow, SourceRow.source_id == EvidenceRow.source_id)
            .join(WorkspaceRow, WorkspaceRow.workspace_id == SourceRow.workspace_id)
            .where(
                WorkspaceRow.owner_sub == owner_sub,
                SourceRow.source_id.in_(str_source_ids),
            )
            .order_by(
                SourceRow.title.asc(),
                func.coalesce(EvidenceRow.page, 0).asc(),
                EvidenceRow.chunk_index.asc(),
                func.coalesce(EvidenceRow.start_offset, 0).asc(),
                EvidenceRow.evidence_id.asc(),
            )
            .limit(max_chunks)
        )
        with self._sessions() as session:
            rows = session.execute(stmt).all()

        return [
            {
                "id": ev_row.evidence_id,
                "evidence_id": UUID(ev_row.evidence_id),
                "source_id": UUID(ev_row.source_id),
                "document_id": ev_row.source_id,
                "filename": source_title,
                "source_title": source_title,
                "doi": doi,
                "page": ev_row.page or 1,
                "section": ev_row.section,
                "chunk_index": int(ev_row.chunk_index or 0),
                "start_offset": ev_row.start_offset,
                "end_offset": ev_row.end_offset,
                "modality": ev_row.modality,
                "text": ev_row.text,
                "extraction_method": ev_row.extraction_method,
                "rrf_score": 0.0,
            }
            for ev_row, source_title, doi in rows
        ]

    def search_evidence_lexically(
        self,
        workspace_id: UUID,
        owner_sub: str,
        query: str,
        limit: int = 20,
    ) -> list[EvidenceSpan]:
        terms = extract_search_terms(query, max_terms=16)
        if not terms or limit <= 0:
            return []

        if self.engine.dialect.name == "postgresql":
            or_query = " or ".join(terms)
            sql_stmt = text(
                """
                SELECT e.evidence_id
                FROM research_evidence AS e
                JOIN research_sources AS s ON s.source_id = e.source_id
                JOIN research_workspaces AS w ON w.workspace_id = s.workspace_id
                WHERE w.workspace_id = :workspace_id
                  AND w.owner_sub = :owner_sub
                  AND to_tsvector('english', coalesce(e.section, '') || ' ' || e.text)
                      @@ websearch_to_tsquery('english', :or_query)
                ORDER BY (
                    ts_rank_cd(
                        to_tsvector('english', coalesce(e.section, '') || ' ' || e.text),
                        websearch_to_tsquery('english', :or_query)
                    ) + 2.0 * ts_rank_cd(
                        to_tsvector('english', coalesce(e.section, '') || ' ' || e.text),
                        websearch_to_tsquery('english', :raw_query)
                    )
                ) DESC, e.evidence_id ASC
                LIMIT :limit
                """
            )
            with self._sessions() as session:
                matched_ids = list(
                    session.scalars(
                        sql_stmt,
                        {
                            "workspace_id": str(workspace_id),
                            "owner_sub": owner_sub,
                            "or_query": or_query,
                            "raw_query": query.strip(),
                            "limit": limit,
                        },
                    )
                )
                if not matched_ids:
                    return []
                rows_by_id = {
                    row.evidence_id: row
                    for row in session.scalars(
                        select(EvidenceRow).where(
                            EvidenceRow.evidence_id.in_(matched_ids)
                        )
                    )
                }
                return [
                    self._evidence_model(rows_by_id[eid])
                    for eid in matched_ids
                    if eid in rows_by_id
                ]

        with self._sessions() as session:
            all_rows = session.scalars(
                select(EvidenceRow)
                .join(SourceRow)
                .join(WorkspaceRow)
                .where(
                    SourceRow.workspace_id == str(workspace_id),
                    WorkspaceRow.owner_sub == owner_sub,
                )
                .order_by(EvidenceRow.evidence_id)
            ).all()

        if not all_rows:
            return []

        corpus = [
            tokenize(f"{row.section} {row.text}" if row.section else row.text)
            for row in all_rows
        ]
        bm25_scores = [0.0] * len(all_rows)
        if any(corpus):
            bm25 = BM25Okapi(corpus)
            for term, idf_val in list(bm25.idf.items()):
                if idf_val <= 0.0:
                    bm25.idf[term] = 1e-3
            raw_scores = bm25.get_scores(terms)
            bm25_scores = [max(0.0, float(val)) for val in raw_scores]

        scored_rows: list[tuple[float, int, EvidenceRow]] = []
        for idx, row in enumerate(all_rows):
            score = bm25_scores[idx]
            combined_cf = (
                f"{row.section} {row.text}".casefold()
                if row.section
                else row.text.casefold()
            )
            substr_hits = sum(combined_cf.count(term) for term in terms)
            if score > 0.0 or substr_hits > 0:
                scored_rows.append((score + 1e-4 * substr_hits, substr_hits, row))

        scored_rows.sort(
            key=lambda item: (-round(item[0], 10), -item[1], item[2].evidence_id)
        )
        return [self._evidence_model(item[2]) for item in scored_rows[:limit]]

    # -------------------------------------------------------------------------
    # 3. Durable PDF Ingestion Job Queue
    # -------------------------------------------------------------------------

    def enqueue_pdf_job(
        self,
        owner_sub: str,
        workspace_id: UUID,
        source_id: UUID,
        filename: str,
        *,
        semantic_chunking: bool | None = None,
        analyze_visuals: bool = False,
        encrypted_byok: str | None = None,
    ) -> dict[str, Any]:
        now = datetime.now(UTC)
        job_id = str(uuid4())
        with self._sessions.begin() as session:
            source = session.scalar(
                select(SourceRow)
                .join(WorkspaceRow, WorkspaceRow.workspace_id == SourceRow.workspace_id)
                .where(
                    SourceRow.source_id == str(source_id),
                    SourceRow.workspace_id == str(workspace_id),
                    WorkspaceRow.owner_sub == owner_sub,
                )
            )
            if source is None:
                raise ValueError("Research source not found in this workspace")
            source.ingestion_status = "queued"
            source.error_detail = None
            session.add(
                PdfIngestionJobRow(
                    job_id=job_id,
                    owner_sub=owner_sub,
                    workspace_id=str(workspace_id),
                    source_id=str(source_id),
                    filename=filename[:1000],
                    status="queued",
                    chunks=None,
                    error_detail=None,
                    semantic_chunking=semantic_chunking,
                    analyze_visuals=bool(analyze_visuals),
                    encrypted_byok=encrypted_byok,
                    attempts=0,
                    available_at=now,
                    lease_owner=None,
                    lease_expires_at=None,
                    created_at=now,
                    updated_at=now,
                )
            )
        return {
            "job_id": job_id,
            "document_id": str(source_id),
            "source_id": str(source_id),
            "workspace_id": str(workspace_id),
            "filename": filename[:1000],
            "status": "queued",
            "chunks": None,
            "detail": None,
        }

    def get_pdf_job(
        self,
        job_id: str,
        owner_sub: str | None = None,
    ) -> dict[str, Any] | None:
        stmt = select(PdfIngestionJobRow).where(PdfIngestionJobRow.job_id == job_id)
        if owner_sub is not None:
            stmt = stmt.where(PdfIngestionJobRow.owner_sub == owner_sub)
        with self._sessions() as session:
            row = session.scalar(stmt)
            if row is None:
                return None
            return {
                "job_id": row.job_id,
                "document_id": row.source_id,
                "source_id": row.source_id,
                "workspace_id": row.workspace_id,
                "filename": row.filename,
                "status": row.status,
                "chunks": row.chunks,
                "detail": row.error_detail,
            }

    def claim_next_pdf_job(
        self,
        worker_id: str,
        lease_seconds: int = 180,
    ) -> dict[str, Any] | None:
        if not worker_id.strip() or lease_seconds <= 0:
            raise ValueError("Worker ID and lease duration must be positive")
        now = datetime.now(UTC)
        max_attempts = 3
        eligible = or_(
            and_(
                PdfIngestionJobRow.status == "queued",
                PdfIngestionJobRow.available_at <= now,
            ),
            and_(
                PdfIngestionJobRow.status == "processing",
                PdfIngestionJobRow.lease_expires_at <= now,
            ),
        )
        with self._sessions.begin() as session:
            candidates = session.scalars(
                select(PdfIngestionJobRow)
                .where(eligible)
                .order_by(
                    PdfIngestionJobRow.available_at,
                    PdfIngestionJobRow.created_at,
                )
                .limit(25)
                .with_for_update(skip_locked=True)
            )
            for job in candidates:
                source = session.get(SourceRow, job.source_id)
                if job.attempts >= max_attempts:
                    failure_msg = "PDF ingestion exceeded maximum retry attempts"
                    job.status = "failed"
                    job.error_detail = failure_msg
                    job.encrypted_byok = None
                    job.lease_owner = None
                    job.lease_expires_at = None
                    job.updated_at = now
                    if source is not None:
                        source.ingestion_status = "failed"
                        source.error_detail = failure_msg
                    continue

                job.status = "processing"
                job.attempts += 1
                job.lease_owner = worker_id
                job.lease_expires_at = now + timedelta(seconds=lease_seconds)
                job.updated_at = now
                if source is not None:
                    source.ingestion_status = "processing"
                return {
                    "job_id": job.job_id,
                    "owner_sub": job.owner_sub,
                    "workspace_id": UUID(job.workspace_id),
                    "source_id": UUID(job.source_id),
                    "document_id": job.source_id,
                    "filename": job.filename,
                    "semantic_chunking": job.semantic_chunking,
                    "analyze_visuals": bool(job.analyze_visuals),
                    "encrypted_byok": job.encrypted_byok,
                    "attempt": job.attempts,
                    "lease_owner": worker_id,
                    "lease_expires_at": job.lease_expires_at,
                }
        return None

    def complete_pdf_job(
        self,
        job_id: str | UUID,
        worker_id: str,
        *,
        chunks: int | None = None,
        chunk_count: int | None = None,
        error_detail: str | None = None,
        retryable: bool = False,
    ) -> None:
        now = datetime.now(UTC)
        resolved_chunks = chunks if chunks is not None else chunk_count
        job_id_str = str(job_id)
        with self._sessions.begin() as session:
            job = session.scalar(
                select(PdfIngestionJobRow).where(
                    PdfIngestionJobRow.job_id == job_id_str,
                    PdfIngestionJobRow.status == "processing",
                    PdfIngestionJobRow.lease_owner == worker_id,
                )
            )
            if job is None:
                raise ValueError("PDF job lease is no longer owned by this worker")

            source = session.get(SourceRow, job.source_id)
            if error_detail and retryable and job.attempts < 3:
                job.status = "queued"
                job.available_at = now + timedelta(seconds=min(2**job.attempts, 120))
                job.error_detail = error_detail[:2000]
                if source is not None:
                    source.ingestion_status = "queued"
            elif error_detail:
                trimmed = error_detail[:2000]
                job.status = "failed"
                job.error_detail = trimmed
                job.chunks = None
                if source is not None:
                    source.ingestion_status = "failed"
                    source.error_detail = trimmed
            else:
                job.status = "completed"
                job.chunks = resolved_chunks if resolved_chunks is not None else 0
                job.error_detail = None
                if source is not None:
                    source.ingestion_status = "completed"
                    source.error_detail = None
                    if resolved_chunks is not None:
                        source.chunk_count = resolved_chunks

            if job.status != "queued":
                job.encrypted_byok = None
            job.lease_owner = None
            job.lease_expires_at = None
            job.updated_at = now

    # -------------------------------------------------------------------------
    # 4. Research Runs, Plans & In-Place Draft Editing
    # -------------------------------------------------------------------------

    def create_run(
        self,
        owner_sub: str,
        request: ResearchRunRequest,
        idempotency_key: str | None = None,
        encrypted_byok: str | None = None,
    ) -> ResearchRun:
        if idempotency_key is not None:
            idempotency_key = idempotency_key.strip()
            if not idempotency_key or len(idempotency_key) > 255:
                raise ValueError("Idempotency-Key must contain 1 to 255 characters")
        now = datetime.now(UTC)
        run = ResearchRun(
            workspace_id=request.workspace_id,
            owner_sub=owner_sub,
            question=request.question,
            max_sources=request.max_sources,
            max_tool_calls=request.max_tool_calls,
            max_runtime_seconds=request.max_runtime_seconds,
            created_at=now,
            updated_at=now,
        )
        try:
            with self._sessions.begin() as session:
                if idempotency_key is not None:
                    existing = session.scalar(
                        select(ResearchRunRow).where(
                            ResearchRunRow.owner_sub == owner_sub,
                            ResearchRunRow.idempotency_key == idempotency_key,
                        )
                    )
                    if existing is not None:
                        if not self._same_run_request(existing, request):
                            raise ValueError(
                                "Idempotency-Key was already used with a different request"
                            )
                        return self._run_model(existing)
                workspace_exists = session.scalar(
                    select(WorkspaceRow.workspace_id).where(
                        WorkspaceRow.workspace_id == str(request.workspace_id),
                        WorkspaceRow.owner_sub == owner_sub,
                    )
                )
                if workspace_exists is None:
                    raise ValueError("Research workspace not found")
                run_row = self._run_row(run, encrypted_byok=encrypted_byok)
                run_row.idempotency_key = idempotency_key
                session.add(run_row)
                session.flush()
                session.add(
                    ResearchJobRow(
                        job_id=str(run.run_id),
                        run_id=str(run.run_id),
                        status="queued",
                        attempts=0,
                        available_at=now,
                        created_at=now,
                    )
                )
                session.add(
                    ResearchRunEventRow(
                        run_id=str(run.run_id),
                        event_type="run.queued",
                        payload={"status": ResearchRunStatus.QUEUED.value},
                        created_at=now,
                    )
                )
        except IntegrityError:
            if idempotency_key is None:
                raise
            existing = self._get_run_by_idempotency_key(owner_sub, idempotency_key)
            if existing is None:
                raise
            if not self._same_run_request(existing, request):
                raise ValueError(
                    "Idempotency-Key was already used with a different request"
                ) from None
            return existing
        return run

    def get_run(self, run_id: UUID, owner_sub: str) -> ResearchRun | None:
        with self._sessions() as session:
            row = session.scalar(
                select(ResearchRunRow).where(
                    ResearchRunRow.run_id == str(run_id),
                    ResearchRunRow.owner_sub == owner_sub,
                )
            )
            return self._run_model(row) if row else None

    def list_workspace_runs(
        self,
        workspace_id: UUID,
        owner_sub: str,
    ) -> list[ResearchRun] | None:
        with self._sessions() as session:
            workspace = session.scalar(
                select(WorkspaceRow.workspace_id).where(
                    WorkspaceRow.workspace_id == str(workspace_id),
                    WorkspaceRow.owner_sub == owner_sub,
                )
            )
            if workspace is None:
                return None
            rows = session.scalars(
                select(ResearchRunRow)
                .where(
                    ResearchRunRow.workspace_id == str(workspace_id),
                    ResearchRunRow.owner_sub == owner_sub,
                )
                .order_by(ResearchRunRow.created_at.desc(), ResearchRunRow.run_id.asc())
            )
            return [self._run_model(row) for row in rows]

    def get_run_encrypted_byok(self, run_id: UUID) -> str | None:
        with self._sessions() as session:
            return session.scalar(
                select(ResearchRunRow.encrypted_byok).where(
                    ResearchRunRow.run_id == str(run_id)
                )
            )

    def update_run_plan(
        self,
        job_id: UUID,
        worker_id: str,
        *,
        sub_questions: list[str] | None = None,
        reflection_rounds: int | None = None,
    ) -> None:
        now = datetime.now(UTC)
        with self._sessions.begin() as session:
            job = session.scalar(
                select(ResearchJobRow).where(
                    ResearchJobRow.job_id == str(job_id),
                    ResearchJobRow.status == "running",
                    ResearchJobRow.lease_owner == worker_id,
                    ResearchJobRow.lease_expires_at > now,
                )
            )
            if job is None:
                raise ValueError("Research job lease is no longer owned by this worker")
            run = session.get(ResearchRunRow, job.run_id)
            if run is None:
                raise ValueError("Research run not found")
            if sub_questions is not None:
                run.sub_questions = [str(item) for item in sub_questions]
            if reflection_rounds is not None:
                run.reflection_rounds = int(reflection_rounds)
            run.updated_at = now

    def cancel_run(self, run_id: UUID, owner_sub: str) -> ResearchRun | None:
        now = datetime.now(UTC)
        with self._sessions.begin() as session:
            run = session.scalar(
                select(ResearchRunRow).where(
                    ResearchRunRow.run_id == str(run_id),
                    ResearchRunRow.owner_sub == owner_sub,
                )
            )
            if run is None:
                return None
            status = ResearchRunStatus(run.status)
            if status in {
                ResearchRunStatus.COMPLETED,
                ResearchRunStatus.FAILED,
                ResearchRunStatus.CANCELLED,
            }:
                return self._run_model(run)
            job = session.scalar(
                select(ResearchJobRow).where(ResearchJobRow.run_id == run.run_id)
            )
            if job is None:
                raise RuntimeError("Research run has no persisted job")
            if job.status == "queued":
                job.status = "cancelled"
                run.status = ResearchRunStatus.CANCELLED.value
                run.encrypted_byok = None
                event_type = "run.cancelled"
            else:
                run.cancel_requested_at = run.cancel_requested_at or now
                event_type = "run.cancel_requested"
            run.updated_at = now
            self._add_event(
                session,
                run.run_id,
                event_type,
                {"status": run.status},
                now,
            )
            return self._run_model(run)

    def is_cancel_requested(self, job_id: UUID, worker_id: str) -> bool:
        with self._sessions() as session:
            row = session.execute(
                select(ResearchRunRow.cancel_requested_at)
                .join(ResearchJobRow, ResearchJobRow.run_id == ResearchRunRow.run_id)
                .where(
                    ResearchJobRow.job_id == str(job_id),
                    ResearchJobRow.status == "running",
                    ResearchJobRow.lease_owner == worker_id,
                )
            ).first()
            if row is None:
                raise ValueError("Research job lease is no longer owned by this worker")
            return row[0] is not None

    def update_run_progress(
        self,
        job_id: UUID,
        worker_id: str,
        status: ResearchRunStatus,
        message: str,
    ) -> None:
        if status not in {
            ResearchRunStatus.PLANNING,
            ResearchRunStatus.SEARCHING,
            ResearchRunStatus.INGESTING,
            ResearchRunStatus.SYNTHESIZING,
        }:
            raise ValueError("Research run progress status is not a worker stage")
        with self._sessions.begin() as session:
            job = session.scalar(
                select(ResearchJobRow).where(
                    ResearchJobRow.job_id == str(job_id),
                    ResearchJobRow.status == "running",
                    ResearchJobRow.lease_owner == worker_id,
                    ResearchJobRow.lease_expires_at > datetime.now(UTC),
                )
            )
            if job is None:
                raise ValueError("Research job lease is no longer owned by this worker")
            run = session.get(ResearchRunRow, job.run_id)
            if run is None:
                raise ValueError("Research run not found")
            now = datetime.now(UTC)
            run.status = status.value
            run.updated_at = now
            self._add_event(
                session,
                run.run_id,
                "run.progress",
                {"status": status.value, "message": message[:500]},
                now,
            )

    def renew_job_lease(
        self,
        job_id: UUID,
        worker_id: str,
        lease_seconds: int = 120,
    ) -> datetime:
        if lease_seconds <= 0:
            raise ValueError("Lease duration must be positive")
        now = datetime.now(UTC)
        expires_at = now + timedelta(seconds=lease_seconds)
        with self._sessions.begin() as session:
            job = session.scalar(
                select(ResearchJobRow).where(
                    ResearchJobRow.job_id == str(job_id),
                    ResearchJobRow.status == "running",
                    ResearchJobRow.lease_owner == worker_id,
                    ResearchJobRow.lease_expires_at > now,
                )
            )
            if job is None:
                raise ValueError("Research job lease is no longer owned by this worker")
            job.lease_expires_at = expires_at
        return expires_at

    def list_run_events(
        self,
        run_id: UUID,
        owner_sub: str,
        after_event_id: int = 0,
    ) -> list[dict[str, Any]]:
        with self._sessions() as session:
            owned_run = session.scalar(
                select(ResearchRunRow.run_id).where(
                    ResearchRunRow.run_id == str(run_id),
                    ResearchRunRow.owner_sub == owner_sub,
                )
            )
            if owned_run is None:
                return []
            rows = session.scalars(
                select(ResearchRunEventRow)
                .where(
                    ResearchRunEventRow.run_id == str(run_id),
                    ResearchRunEventRow.event_id > after_event_id,
                )
                .order_by(ResearchRunEventRow.event_id)
            )
            return [
                {
                    "event_id": row.event_id,
                    "event_type": row.event_type,
                    "payload": row.payload,
                    "created_at": row.created_at,
                }
                for row in rows
            ]

    def attach_run_evidence(
        self,
        run_id: UUID,
        owner_sub: str,
        evidence_ids: list[UUID],
    ) -> None:
        if not evidence_ids:
            return
        requested = {str(evidence_id) for evidence_id in evidence_ids}
        with self._sessions.begin() as session:
            run = session.scalar(
                select(ResearchRunRow).where(
                    ResearchRunRow.run_id == str(run_id),
                    ResearchRunRow.owner_sub == owner_sub,
                )
            )
            if run is None:
                raise ValueError("Research run not found")
            available = set(
                session.scalars(
                    select(EvidenceRow.evidence_id)
                    .join(SourceRow)
                    .where(
                        EvidenceRow.evidence_id.in_(requested),
                        SourceRow.workspace_id == run.workspace_id,
                    )
                )
            )
            if available != requested:
                raise ValueError("Evidence is missing or outside this research workspace")
            existing = set(
                session.scalars(
                    select(ResearchRunEvidenceRow.evidence_id).where(
                        ResearchRunEvidenceRow.run_id == str(run_id),
                        ResearchRunEvidenceRow.evidence_id.in_(requested),
                    )
                )
            )
            now = datetime.now(UTC)
            session.add_all(
                [
                    ResearchRunEvidenceRow(
                        run_id=str(run_id),
                        evidence_id=evidence_id,
                        added_at=now,
                    )
                    for evidence_id in requested - existing
                ]
            )

    def save_paper_draft(
        self,
        draft: ResearchPaperDraft,
        owner_sub: str,
    ) -> ResearchPaperDraft:
        with self._sessions.begin() as session:
            run = session.scalar(
                select(ResearchRunRow).where(
                    ResearchRunRow.run_id == str(draft.run_id),
                    ResearchRunRow.workspace_id == str(draft.workspace_id),
                    ResearchRunRow.owner_sub == owner_sub,
                    ResearchRunRow.status == ResearchRunStatus.COMPLETED.value,
                )
            )
            if run is None:
                raise ValueError("A completed research run in this workspace is required")
            if draft.review_status != DraftReviewStatus.NEEDS_REVIEW:
                raise ValueError("New paper drafts must remain in needs_review status")
            available_ids = {
                UUID(evidence_id)
                for evidence_id in session.scalars(
                    select(ResearchRunEvidenceRow.evidence_id).where(
                        ResearchRunEvidenceRow.run_id == str(draft.run_id)
                    )
                )
            }
            validate_claim_evidence_ids(draft.claims, available_ids)
            session.add(
                PaperDraftRow(
                    draft_id=str(draft.draft_id),
                    workspace_id=str(draft.workspace_id),
                    run_id=str(draft.run_id),
                    title=draft.title,
                    output_format=draft.output_format.value,
                    sections=[section.model_dump(mode="json") for section in draft.sections],
                    claims=[claim.model_dump(mode="json") for claim in draft.claims],
                    review_status=draft.review_status.value,
                    version=draft.version,
                    created_at=draft.updated_at,
                    updated_at=draft.updated_at,
                )
            )
        return draft

    def get_paper_draft(
        self,
        draft_id: UUID,
        owner_sub: str,
    ) -> ResearchPaperDraft | None:
        with self._sessions() as session:
            row = session.scalar(
                select(PaperDraftRow)
                .join(WorkspaceRow, WorkspaceRow.workspace_id == PaperDraftRow.workspace_id)
                .where(
                    PaperDraftRow.draft_id == str(draft_id),
                    WorkspaceRow.owner_sub == owner_sub,
                )
            )
            return self._paper_draft_model(row) if row is not None else None

    def list_workspace_drafts(
        self,
        workspace_id: UUID,
        owner_sub: str,
    ) -> list[ResearchPaperDraft] | None:
        with self._sessions() as session:
            workspace = session.scalar(
                select(WorkspaceRow.workspace_id).where(
                    WorkspaceRow.workspace_id == str(workspace_id),
                    WorkspaceRow.owner_sub == owner_sub,
                )
            )
            if workspace is None:
                return None
            rows = session.scalars(
                select(PaperDraftRow)
                .where(PaperDraftRow.workspace_id == str(workspace_id))
                .order_by(PaperDraftRow.updated_at.desc(), PaperDraftRow.draft_id.asc())
            )
            return [self._paper_draft_model(row) for row in rows]

    def get_draft_for_run(
        self,
        run_id: UUID,
        owner_sub: str,
    ) -> ResearchPaperDraft | None:
        with self._sessions() as session:
            row = session.scalar(
                select(PaperDraftRow)
                .join(WorkspaceRow, WorkspaceRow.workspace_id == PaperDraftRow.workspace_id)
                .where(
                    PaperDraftRow.run_id == str(run_id),
                    WorkspaceRow.owner_sub == owner_sub,
                )
                .order_by(
                    PaperDraftRow.updated_at.desc(),
                    PaperDraftRow.created_at.desc(),
                    PaperDraftRow.draft_id.asc(),
                )
                .limit(1)
            )
            return self._paper_draft_model(row) if row is not None else None

    def update_paper_draft(
        self,
        draft_id: UUID,
        owner_sub: str,
        *,
        title: str | None = None,
        sections: list[PaperSection] | None = None,
    ) -> ResearchPaperDraft | None:
        with self._sessions.begin() as session:
            row = session.scalar(
                select(PaperDraftRow)
                .join(WorkspaceRow, WorkspaceRow.workspace_id == PaperDraftRow.workspace_id)
                .where(
                    PaperDraftRow.draft_id == str(draft_id),
                    WorkspaceRow.owner_sub == owner_sub,
                )
            )
            if row is None:
                return None

            existing_claims = [
                ResearchClaim.model_validate(claim) for claim in row.claims
            ]
            available_claim_ids = {claim.claim_id for claim in existing_claims}

            if title is not None:
                cleaned_title = title.strip()
                if not cleaned_title:
                    raise ValueError("Paper draft title must not be empty")
                row.title = cleaned_title[:500]

            if sections is not None:
                if not sections:
                    raise ValueError("Paper draft must contain at least one section")
                parsed_sections = [
                    sec if isinstance(sec, PaperSection) else PaperSection.model_validate(sec)
                    for sec in sections
                ]
                for section in parsed_sections:
                    if not set(section.claim_ids).issubset(available_claim_ids):
                        raise ValueError(
                            "paper section references a claim missing from this draft"
                        )
                row.sections = [sec.model_dump(mode="json") for sec in parsed_sections]

            row.version = int(row.version or 1) + 1
            row.updated_at = datetime.now(UTC)
            row.review_status = DraftReviewStatus.NEEDS_REVIEW.value
            return self._paper_draft_model(row)

    def review_paper_draft(
        self,
        draft_id: UUID,
        owner_sub: str,
        review_status: DraftReviewStatus,
    ) -> ResearchPaperDraft | None:
        if review_status == DraftReviewStatus.NEEDS_REVIEW:
            raise ValueError("A reviewed draft must be approved or rejected")
        with self._sessions.begin() as session:
            row = session.scalar(
                select(PaperDraftRow)
                .join(WorkspaceRow, WorkspaceRow.workspace_id == PaperDraftRow.workspace_id)
                .where(
                    PaperDraftRow.draft_id == str(draft_id),
                    WorkspaceRow.owner_sub == owner_sub,
                )
            )
            if row is None:
                return None
            current_status = DraftReviewStatus(row.review_status)
            if current_status != DraftReviewStatus.NEEDS_REVIEW:
                if current_status == review_status:
                    return self._paper_draft_model(row)
                raise ValueError("Reviewed paper drafts cannot be changed")
            row.review_status = review_status.value
            row.updated_at = datetime.now(UTC)
        return self.get_paper_draft(draft_id, owner_sub)

    def claim_next_job(
        self,
        worker_id: str,
        lease_seconds: int = 120,
        max_attempts: int = 3,
    ) -> ClaimedResearchJob | None:
        if not worker_id.strip() or lease_seconds <= 0 or max_attempts <= 0:
            raise ValueError("Worker ID, lease duration, and max attempts must be positive")
        now = datetime.now(UTC)
        eligible = or_(
            and_(ResearchJobRow.status == "queued", ResearchJobRow.available_at <= now),
            and_(
                ResearchJobRow.status == "running",
                ResearchJobRow.lease_expires_at <= now,
            ),
        )
        with self._sessions.begin() as session:
            candidates = session.scalars(
                select(ResearchJobRow)
                .where(eligible)
                .order_by(ResearchJobRow.available_at, ResearchJobRow.created_at)
                .limit(50)
                .with_for_update(skip_locked=True)
            )
            for job in candidates:
                run = session.get(ResearchRunRow, job.run_id)
                if run is None:
                    job.status = "failed"
                    job.last_error_code = "orphaned_run"
                    continue
                if run.cancel_requested_at is not None:
                    job.status = "cancelled"
                    job.lease_owner = None
                    job.lease_expires_at = None
                    run.status = ResearchRunStatus.CANCELLED.value
                    run.encrypted_byok = None
                    run.updated_at = now
                    self._add_event(
                        session,
                        run.run_id,
                        "run.cancelled",
                        {"status": ResearchRunStatus.CANCELLED.value},
                        now,
                    )
                    continue
                if job.attempts >= max_attempts:
                    job.status = "failed"
                    job.lease_owner = None
                    job.lease_expires_at = None
                    job.last_error_code = "retry_limit_exceeded"
                    run.status = ResearchRunStatus.FAILED.value
                    run.error_code = job.last_error_code
                    run.encrypted_byok = None
                    run.updated_at = now
                    self._add_event(
                        session,
                        run.run_id,
                        "run.failed",
                        {"error_code": job.last_error_code},
                        now,
                    )
                    continue

                job.status = "running"
                job.attempts += 1
                job.lease_owner = worker_id
                job.lease_expires_at = now + timedelta(seconds=lease_seconds)
                run.status = ResearchRunStatus.PLANNING.value
                run.updated_at = now
                self._add_event(
                    session,
                    run.run_id,
                    "run.started",
                    {"attempt": job.attempts},
                    now,
                )
                return ClaimedResearchJob(
                    job_id=UUID(job.job_id),
                    run_id=UUID(run.run_id),
                    workspace_id=UUID(run.workspace_id),
                    owner_sub=run.owner_sub,
                    question=run.question,
                    max_sources=run.max_sources,
                    max_tool_calls=run.max_tool_calls,
                    max_runtime_seconds=run.max_runtime_seconds,
                    attempt=job.attempts,
                    lease_owner=worker_id,
                    lease_expires_at=job.lease_expires_at,
                )
        return None

    def finish_job(
        self,
        job_id: UUID,
        worker_id: str,
        error_code: str | None = None,
        retryable: bool = False,
    ) -> ResearchRunStatus:
        now = datetime.now(UTC)
        with self._sessions.begin() as session:
            job = session.scalar(
                select(ResearchJobRow).where(
                    ResearchJobRow.job_id == str(job_id),
                    ResearchJobRow.status == "running",
                    ResearchJobRow.lease_owner == worker_id,
                )
            )
            if job is None:
                raise ValueError("Research job lease is no longer owned by this worker")
            run = session.get(ResearchRunRow, job.run_id)
            if run is None:
                raise ValueError("Research run not found")

            if run.cancel_requested_at is not None:
                job.status = "cancelled"
                run.status = ResearchRunStatus.CANCELLED.value
                run.error_code = None
                run.encrypted_byok = None
                event_type = "run.cancelled"
            elif error_code and retryable and job.attempts < 3:
                job.status = "queued"
                job.available_at = now + timedelta(seconds=min(2 ** job.attempts, 300))
                run.status = ResearchRunStatus.QUEUED.value
                run.error_code = error_code
                event_type = "run.retry_scheduled"
            elif error_code:
                job.status = "failed"
                job.last_error_code = error_code[:100]
                run.status = ResearchRunStatus.FAILED.value
                run.error_code = error_code[:100]
                run.encrypted_byok = None
                event_type = "run.failed"
            else:
                job.status = "completed"
                run.status = ResearchRunStatus.COMPLETED.value
                run.error_code = None
                run.encrypted_byok = None
                event_type = "run.completed"

            job.lease_owner = None
            job.lease_expires_at = None
            run.updated_at = now
            self._add_event(
                session,
                run.run_id,
                event_type,
                {
                    "status": run.status,
                    "error_code": run.error_code,
                    "retryable": retryable,
                },
                now,
            )
            return ResearchRunStatus(run.status)

    def complete_job_with_draft(
        self,
        job_id: UUID,
        worker_id: str,
        draft: ResearchPaperDraft,
        evidence_ids: list[UUID],
    ) -> ResearchRunStatus:
        now = datetime.now(UTC)
        requested_ids = {str(evidence_id) for evidence_id in evidence_ids}
        if not requested_ids:
            raise ValueError("Research paper drafts require at least one evidence span")
        if len(requested_ids) != len(evidence_ids):
            raise ValueError("Run evidence IDs must not contain duplicates")
        with self._sessions.begin() as session:
            job = session.scalar(
                select(ResearchJobRow).where(
                    ResearchJobRow.job_id == str(job_id),
                    ResearchJobRow.status == "running",
                    ResearchJobRow.lease_owner == worker_id,
                    ResearchJobRow.lease_expires_at > now,
                )
            )
            if job is None:
                raise ValueError("Research job lease is no longer owned by this worker")
            run = session.get(ResearchRunRow, job.run_id)
            if run is None:
                raise ValueError("Research run not found")
            if run.cancel_requested_at is not None:
                job.status = "cancelled"
                run.status = ResearchRunStatus.CANCELLED.value
                run.encrypted_byok = None
                run.updated_at = now
                job.lease_owner = None
                job.lease_expires_at = None
                self._add_event(
                    session,
                    run.run_id,
                    "run.cancelled",
                    {"status": ResearchRunStatus.CANCELLED.value},
                    now,
                )
                return ResearchRunStatus.CANCELLED
            if (
                str(draft.run_id) != run.run_id
                or str(draft.workspace_id) != run.workspace_id
                or draft.review_status != DraftReviewStatus.NEEDS_REVIEW
            ):
                raise ValueError("Paper draft does not match the active research run")
            available_ids = set(
                session.scalars(
                    select(EvidenceRow.evidence_id)
                    .join(SourceRow)
                    .where(
                        EvidenceRow.evidence_id.in_(requested_ids),
                        SourceRow.workspace_id == run.workspace_id,
                    )
                )
            )
            if available_ids != requested_ids:
                raise ValueError("Run evidence is missing or outside this research workspace")
            validate_claim_evidence_ids(
                draft.claims,
                {UUID(evidence_id) for evidence_id in requested_ids},
            )
            existing_ids = set(
                session.scalars(
                    select(ResearchRunEvidenceRow.evidence_id).where(
                        ResearchRunEvidenceRow.run_id == run.run_id,
                        ResearchRunEvidenceRow.evidence_id.in_(requested_ids),
                    )
                )
            )
            session.add_all(
                [
                    ResearchRunEvidenceRow(
                        run_id=run.run_id,
                        evidence_id=evidence_id,
                        added_at=now,
                    )
                    for evidence_id in requested_ids - existing_ids
                ]
            )
            session.add(
                PaperDraftRow(
                    draft_id=str(draft.draft_id),
                    workspace_id=run.workspace_id,
                    run_id=run.run_id,
                    title=draft.title,
                    output_format=draft.output_format.value,
                    sections=[section.model_dump(mode="json") for section in draft.sections],
                    claims=[claim.model_dump(mode="json") for claim in draft.claims],
                    review_status=draft.review_status.value,
                    version=draft.version,
                    created_at=now,
                    updated_at=draft.updated_at,
                )
            )
            job.status = "completed"
            job.lease_owner = None
            job.lease_expires_at = None
            run.status = ResearchRunStatus.COMPLETED.value
            run.error_code = None
            run.encrypted_byok = None
            run.updated_at = now
            self._add_event(
                session,
                run.run_id,
                "run.completed",
                {"status": run.status, "draft_id": str(draft.draft_id)},
                now,
            )
            return ResearchRunStatus.COMPLETED

    # -------------------------------------------------------------------------
    # 5. Multi-Turn Workspace Chat
    # -------------------------------------------------------------------------

    def create_chat_thread(
        self,
        workspace_id: UUID,
        owner_sub: str,
        title: str | None = None,
        source_ids: list[UUID] | None = None,
    ) -> dict[str, Any]:
        now = datetime.now(UTC)
        cleaned_title = (
            title.strip() if title and title.strip() else "New Research Chat"
        )[:300]
        deduped_sources = list(dict.fromkeys(source_ids or []))

        with self._sessions.begin() as session:
            workspace = session.scalar(
                select(WorkspaceRow.workspace_id).where(
                    WorkspaceRow.workspace_id == str(workspace_id),
                    WorkspaceRow.owner_sub == owner_sub,
                )
            )
            if workspace is None:
                raise ValueError("Research workspace not found")

            if deduped_sources:
                requested_strs = {str(sid) for sid in deduped_sources}
                owned_strs = set(
                    session.scalars(
                        select(SourceRow.source_id).where(
                            SourceRow.workspace_id == str(workspace_id),
                            SourceRow.source_id.in_(requested_strs),
                        )
                    )
                )
                if owned_strs != requested_strs:
                    raise ValueError(
                        "One or more research sources were not found in this workspace"
                    )

            thread_uuid = uuid4()
            row = ChatThreadRow(
                thread_id=str(thread_uuid),
                workspace_id=str(workspace_id),
                owner_sub=owner_sub,
                title=cleaned_title,
                source_ids=[str(sid) for sid in deduped_sources],
                message_count=0,
                created_at=now,
                updated_at=now,
            )
            session.add(row)
            return self._chat_thread_dict(row)

    def list_chat_threads(
        self,
        workspace_id: UUID,
        owner_sub: str,
    ) -> list[dict[str, Any]] | None:
        with self._sessions() as session:
            workspace = session.scalar(
                select(WorkspaceRow.workspace_id).where(
                    WorkspaceRow.workspace_id == str(workspace_id),
                    WorkspaceRow.owner_sub == owner_sub,
                )
            )
            if workspace is None:
                return None
            rows = session.scalars(
                select(ChatThreadRow)
                .where(
                    ChatThreadRow.workspace_id == str(workspace_id),
                    ChatThreadRow.owner_sub == owner_sub,
                )
                .order_by(
                    ChatThreadRow.updated_at.desc(),
                    ChatThreadRow.thread_id.asc(),
                )
            )
            return [self._chat_thread_dict(row) for row in rows]

    def get_chat_thread(
        self,
        thread_id: UUID,
        owner_sub: str,
    ) -> dict[str, Any] | None:
        with self._sessions() as session:
            row = session.scalar(
                select(ChatThreadRow).where(
                    ChatThreadRow.thread_id == str(thread_id),
                    ChatThreadRow.owner_sub == owner_sub,
                )
            )
            return self._chat_thread_dict(row) if row is not None else None

    def delete_chat_thread(self, thread_id: UUID, owner_sub: str) -> bool:
        with self._sessions.begin() as session:
            result = session.execute(
                delete(ChatThreadRow).where(
                    ChatThreadRow.thread_id == str(thread_id),
                    ChatThreadRow.owner_sub == owner_sub,
                )
            )
            return bool(result.rowcount and result.rowcount > 0)

    def append_chat_message(
        self,
        thread_id: UUID,
        owner_sub: str,
        *,
        role: str,
        content: str,
        citations: list[dict[str, Any]] | None = None,
        evidence_ids: list[UUID] | None = None,
        provider_used: str | None = None,
        model_used: str | None = None,
    ) -> dict[str, Any]:
        if role not in {"user", "assistant", "system"}:
            raise ValueError(f"Unsupported chat message role: {role}")
        if not content or not content.strip():
            raise ValueError("Chat message content must not be empty")

        now = datetime.now(UTC)
        with self._sessions.begin() as session:
            thread = session.scalar(
                select(ChatThreadRow).where(
                    ChatThreadRow.thread_id == str(thread_id),
                    ChatThreadRow.owner_sub == owner_sub,
                )
            )
            if thread is None:
                raise ValueError("Chat thread not found")

            next_seq = int(thread.message_count or 0) + 1
            thread.message_count = next_seq
            thread.updated_at = now

            msg_row = ChatMessageRow(
                message_id=str(uuid4()),
                thread_id=thread.thread_id,
                seq=next_seq,
                role=role,
                content=content,
                citations=list(citations or []),
                evidence_ids=[str(eid) for eid in (evidence_ids or [])],
                provider_used=provider_used,
                model_used=model_used,
                created_at=now,
            )
            session.add(msg_row)
            return self._chat_message_dict(msg_row)

    def list_chat_messages(
        self,
        thread_id: UUID,
        owner_sub: str,
        limit: int = 50,
    ) -> list[dict[str, Any]] | None:
        with self._sessions() as session:
            thread = session.scalar(
                select(ChatThreadRow.thread_id).where(
                    ChatThreadRow.thread_id == str(thread_id),
                    ChatThreadRow.owner_sub == owner_sub,
                )
            )
            if thread is None:
                return None
            if limit <= 0:
                return []
            rows = session.scalars(
                select(ChatMessageRow)
                .where(ChatMessageRow.thread_id == str(thread_id))
                .order_by(ChatMessageRow.seq.desc())
                .limit(limit)
            ).all()
            return [self._chat_message_dict(row) for row in reversed(rows)]

    # -------------------------------------------------------------------------
    # 6. AES-256-GCM User BYOK Vault
    # -------------------------------------------------------------------------

    def save_user_byok_key(
        self,
        owner_sub: str,
        *,
        provider: str,
        api_key: str,
        master_secret: str,
        label: str | None = None,
        base_url: str | None = None,
        default_model: str | None = None,
        rpm_limit: int | None = None,
    ) -> dict[str, Any]:
        provider_norm = provider.strip().lower()
        if provider_norm not in SUPPORTED_PROVIDERS:
            raise ValueError(f"Unsupported BYOK provider: {provider}")
        cleaned_key = api_key.strip()
        if not cleaned_key:
            raise ValueError("BYOK API key must not be empty")

        aad = f"{owner_sub}:{provider_norm}"
        encrypted = encrypt_secret(cleaned_key, master_secret, aad=aad)
        masked = mask_api_key(cleaned_key)
        digest = sha256_text(cleaned_key)
        now = datetime.now(UTC)

        with self._sessions.begin() as session:
            existing = session.scalar(
                select(UserApiKeyRow).where(
                    UserApiKeyRow.owner_sub == owner_sub,
                    UserApiKeyRow.provider == provider_norm,
                    UserApiKeyRow.key_sha256 == digest,
                )
            )
            if existing is not None:
                existing.encrypted_key = encrypted
                existing.masked_key = masked
                existing.label = label.strip()[:120] if label and label.strip() else None
                existing.base_url = (
                    base_url.strip()[:500] if base_url and base_url.strip() else None
                )
                existing.default_model = (
                    default_model.strip()[:200]
                    if default_model and default_model.strip()
                    else None
                )
                existing.rpm_limit = rpm_limit
                existing.is_active = True
                return self._byok_key_dict(existing)

            row = UserApiKeyRow(
                key_id=str(uuid4()),
                owner_sub=owner_sub,
                provider=provider_norm,
                key_sha256=digest,
                encrypted_key=encrypted,
                masked_key=masked,
                label=label.strip()[:120] if label and label.strip() else None,
                base_url=base_url.strip()[:500] if base_url and base_url.strip() else None,
                default_model=(
                    default_model.strip()[:200]
                    if default_model and default_model.strip()
                    else None
                ),
                rpm_limit=rpm_limit,
                is_active=True,
                created_at=now,
                last_used_at=None,
            )
            session.add(row)
            return self._byok_key_dict(row)

    def list_user_byok_keys(self, owner_sub: str) -> list[dict[str, Any]]:
        with self._sessions() as session:
            rows = session.scalars(
                select(UserApiKeyRow)
                .where(UserApiKeyRow.owner_sub == owner_sub)
                .order_by(UserApiKeyRow.created_at.asc(), UserApiKeyRow.key_id.asc())
            )
            return [self._byok_key_dict(row) for row in rows]

    def delete_user_byok_key(self, key_id: UUID, owner_sub: str) -> bool:
        with self._sessions.begin() as session:
            result = session.execute(
                delete(UserApiKeyRow).where(
                    UserApiKeyRow.key_id == str(key_id),
                    UserApiKeyRow.owner_sub == owner_sub,
                )
            )
            return bool(result.rowcount and result.rowcount > 0)

    def get_user_byok_settings(self, owner_sub: str) -> dict[str, Any]:
        with self._sessions() as session:
            row = session.get(UserByokSettingsRow, owner_sub)
            if row is None:
                return _ByokSettingsDict(
                    {"strict_byok": False, "preferred_provider": None},
                    owner_sub=owner_sub,
                    updated_at=None,
                )
            return _ByokSettingsDict(
                {
                    "strict_byok": bool(row.strict_byok),
                    "preferred_provider": row.preferred_provider,
                },
                owner_sub=row.owner_sub,
                updated_at=row.updated_at,
            )

    def update_user_byok_settings(
        self,
        owner_sub: str,
        *,
        strict_byok: bool,
        preferred_provider: str | None = None,
    ) -> dict[str, Any]:
        pref_norm: str | None = None
        if preferred_provider and preferred_provider.strip():
            pref_norm = preferred_provider.strip().lower()
            if pref_norm not in SUPPORTED_PROVIDERS:
                raise ValueError(f"Unsupported BYOK provider: {preferred_provider}")

        now = datetime.now(UTC)
        with self._sessions.begin() as session:
            row = session.get(UserByokSettingsRow, owner_sub)
            if row is None:
                row = UserByokSettingsRow(
                    owner_sub=owner_sub,
                    strict_byok=bool(strict_byok),
                    preferred_provider=pref_norm,
                    updated_at=now,
                )
                session.add(row)
            else:
                row.strict_byok = bool(strict_byok)
                row.preferred_provider = pref_norm
                row.updated_at = now
            return _ByokSettingsDict(
                {
                    "strict_byok": bool(row.strict_byok),
                    "preferred_provider": row.preferred_provider,
                },
                owner_sub=row.owner_sub,
                updated_at=row.updated_at,
            )

    def resolve_byok_context(
        self,
        owner_sub: str | None,
        master_secret: str,
        header_byok: dict[str, Any] | None = None,
    ) -> BYOKContext | None:
        merged_keys: dict[str, list[str]] = {}

        if header_byok:
            raw_keys = header_byok.get("keys")
            source_map = raw_keys if isinstance(raw_keys, dict) else header_byok
            for raw_provider, raw_values in source_map.items():
                provider = str(raw_provider).strip().lower()
                if provider not in SUPPORTED_PROVIDERS:
                    continue
                values = (
                    [raw_values]
                    if isinstance(raw_values, str)
                    else (raw_values if isinstance(raw_values, list) else [])
                )
                for candidate in values:
                    if isinstance(candidate, str) and candidate.strip():
                        cleaned = candidate.strip()
                        bucket = merged_keys.setdefault(provider, [])
                        if cleaned not in bucket:
                            bucket.append(cleaned)

        user_strict_byok = False
        if owner_sub:
            now = datetime.now(UTC)
            with self._sessions.begin() as session:
                settings_row = session.get(UserByokSettingsRow, owner_sub)
                if settings_row is not None:
                    user_strict_byok = bool(settings_row.strict_byok)

                key_rows = session.scalars(
                    select(UserApiKeyRow)
                    .where(
                        UserApiKeyRow.owner_sub == owner_sub,
                        UserApiKeyRow.is_active.is_(True),
                    )
                    .order_by(UserApiKeyRow.created_at.asc(), UserApiKeyRow.key_id.asc())
                ).all()

                for row in key_rows:
                    aad = f"{owner_sub}:{row.provider}"
                    try:
                        decrypted = decrypt_secret(
                            row.encrypted_key,
                            master_secret,
                            aad=aad,
                        )
                    except InvalidTag as error:
                        raise ValueError(
                            "Encrypted BYOK secret failed AES-GCM authentication"
                        ) from error
                    row.last_used_at = now
                    bucket = merged_keys.setdefault(row.provider, [])
                    if decrypted not in bucket:
                        bucket.append(decrypted)

        if (
            header_byok is not None
            and "strict_byok" in header_byok
            and header_byok.get("strict_byok") is not None
        ):
            strict_byok = bool(header_byok["strict_byok"])
        else:
            strict_byok = user_strict_byok

        if not merged_keys and not strict_byok:
            return None

        return BYOKContext(keys=merged_keys, strict_byok=strict_byok)

    # -------------------------------------------------------------------------
    # Internal Mappers & Helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _add_event(
        session: Any,
        run_id: str,
        event_type: str,
        payload: dict[str, Any],
        created_at: datetime,
    ) -> None:
        session.add(
            ResearchRunEventRow(
                run_id=run_id,
                event_type=event_type,
                payload=payload,
                created_at=created_at,
            )
        )

    @staticmethod
    def _run_row(
        run: ResearchRun,
        *,
        encrypted_byok: str | None = None,
    ) -> ResearchRunRow:
        return ResearchRunRow(
            run_id=str(run.run_id),
            workspace_id=str(run.workspace_id),
            owner_sub=run.owner_sub,
            question=run.question,
            max_sources=run.max_sources,
            max_tool_calls=run.max_tool_calls,
            max_runtime_seconds=run.max_runtime_seconds,
            status=run.status.value,
            sub_questions=list(run.sub_questions),
            reflection_rounds=run.reflection_rounds,
            encrypted_byok=encrypted_byok,
            cancel_requested_at=run.cancel_requested_at,
            created_at=run.created_at,
            updated_at=run.updated_at,
            error_code=run.error_code,
        )

    @staticmethod
    def _workspace_model(row: WorkspaceRow) -> ResearchWorkspace:
        return ResearchWorkspace(
            workspace_id=UUID(row.workspace_id),
            owner_sub=row.owner_sub,
            title=row.title,
            description=row.description,
            is_default_library=bool(row.is_default_library),
            created_at=row.created_at,
        )

    @staticmethod
    def _source_model(row: SourceRow) -> ResearchSource:
        return ResearchSource(
            source_id=UUID(row.source_id),
            workspace_id=UUID(row.workspace_id),
            kind=ResearchSourceKind(row.kind),
            title=row.title,
            canonical_url=row.canonical_url,
            doi=row.doi,
            provider=row.provider,
            external_id=row.external_id,
            open_access_url=row.open_access_url,
            authors=row.authors,
            publisher=row.publisher,
            published_at=row.published_at,
            retrieved_at=row.retrieved_at,
            access_level=SourceAccessLevel(row.access_level),
            license=row.license,
            content_sha256=row.content_sha256,
            storage_key=row.storage_key,
            ingestion_status=row.ingestion_status,
            chunk_count=int(row.chunk_count or 0),
            error_detail=row.error_detail[:2000] if row.error_detail else None,
        )

    @staticmethod
    def _paper_draft_model(row: PaperDraftRow) -> ResearchPaperDraft:
        return ResearchPaperDraft(
            draft_id=UUID(row.draft_id),
            workspace_id=UUID(row.workspace_id),
            run_id=UUID(row.run_id),
            title=row.title,
            output_format=PaperOutputFormat(row.output_format),
            sections=[PaperSection.model_validate(section) for section in row.sections],
            claims=[ResearchClaim.model_validate(claim) for claim in row.claims],
            review_status=row.review_status,
            version=int(row.version or 1),
            updated_at=row.updated_at or row.created_at,
        )

    @staticmethod
    def _evidence_model(row: EvidenceRow) -> EvidenceSpan:
        return EvidenceSpan(
            evidence_id=UUID(row.evidence_id),
            source_id=UUID(row.source_id),
            locator=EvidenceLocator(
                page=row.page,
                section=row.section,
                start_offset=row.start_offset,
                end_offset=row.end_offset,
                timestamp_ms=row.timestamp_ms,
            ),
            modality=EvidenceModality(row.modality),
            text=row.text,
            extraction_method=row.extraction_method,
            confidence=row.confidence,
        )

    @staticmethod
    def _run_model(row: ResearchRunRow) -> ResearchRun:
        return ResearchRun(
            run_id=UUID(row.run_id),
            workspace_id=UUID(row.workspace_id),
            owner_sub=row.owner_sub,
            question=row.question,
            max_sources=row.max_sources,
            max_tool_calls=row.max_tool_calls,
            max_runtime_seconds=row.max_runtime_seconds,
            status=ResearchRunStatus(row.status),
            sub_questions=list(row.sub_questions or []),
            reflection_rounds=int(row.reflection_rounds or 0),
            cancel_requested_at=row.cancel_requested_at,
            created_at=row.created_at,
            updated_at=row.updated_at,
            error_code=row.error_code,
        )

    @staticmethod
    def _chat_thread_dict(row: ChatThreadRow) -> dict[str, Any]:
        parsed_source_ids = [UUID(sid) for sid in (row.source_ids or [])]
        return _ChatThreadDict(
            {
                "thread_id": UUID(row.thread_id),
                "workspace_id": UUID(row.workspace_id),
                "title": row.title,
                "created_at": row.created_at,
                "updated_at": row.updated_at,
                "message_count": int(row.message_count or 0),
            },
            parsed_source_ids,
        )

    @staticmethod
    def _chat_message_dict(row: ChatMessageRow) -> dict[str, Any]:
        return {
            "message_id": UUID(row.message_id),
            "thread_id": UUID(row.thread_id),
            "role": row.role,
            "content": row.content,
            "citations": list(row.citations or []),
            "evidence_ids": [UUID(eid) for eid in (row.evidence_ids or [])],
            "provider_used": row.provider_used,
            "model_used": row.model_used,
            "created_at": row.created_at,
        }

    @staticmethod
    def _byok_key_dict(row: UserApiKeyRow) -> dict[str, Any]:
        return _ByokKeyInfoDict(
            {
                "key_id": UUID(row.key_id),
                "provider": row.provider,
                "masked_key": row.masked_key,
                "label": row.label,
                "base_url": row.base_url,
                "default_model": row.default_model,
                "is_active": bool(row.is_active),
                "created_at": row.created_at,
                "last_used_at": row.last_used_at,
            },
            row.rpm_limit,
        )

    @staticmethod
    def _same_run_request(row: ResearchRunRow, request: ResearchRunRequest) -> bool:
        return (
            row.workspace_id == str(request.workspace_id)
            and row.question == request.question
            and row.max_sources == request.max_sources
            and row.max_tool_calls == request.max_tool_calls
            and row.max_runtime_seconds == request.max_runtime_seconds
        )

    def _get_run_by_idempotency_key(
        self,
        owner_sub: str,
        idempotency_key: str,
    ) -> ResearchRun | None:
        with self._sessions() as session:
            row = session.scalar(
                select(ResearchRunRow).where(
                    ResearchRunRow.owner_sub == owner_sub,
                    ResearchRunRow.idempotency_key == idempotency_key,
                )
            )
            return self._run_model(row) if row is not None else None
