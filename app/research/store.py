import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import (
    JSON,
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
    create_engine,
    or_,
    select,
)
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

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


class WorkspaceRow(Base):
    __tablename__ = "research_workspaces"

    workspace_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    owner_sub: Mapped[str] = mapped_column(String(255), index=True)
    title: Mapped[str] = mapped_column(String(300))
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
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
    start_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)
    end_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)
    timestamp_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    modality: Mapped[str] = mapped_column(String(40))
    text: Mapped[str] = mapped_column(Text)
    extraction_method: Mapped[str] = mapped_column(String(200))
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)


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
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(timezone=True))


class ResearchRepository:
    def __init__(self, database_url: str) -> None:
        url = make_url(database_url)
        if url.get_backend_name() == "sqlite" and url.database not in {None, ":memory:"}:
            Path(url.database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        connect_args = {"check_same_thread": False} if url.get_backend_name() == "sqlite" else {}
        self.engine = create_engine(database_url, pool_pre_ping=True, connect_args=connect_args)
        self._sessions = sessionmaker(self.engine, expire_on_commit=False)

    def create_schema(self) -> None:
        Base.metadata.create_all(self.engine)

    def close(self) -> None:
        self.engine.dispose()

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
                        start_offset=span.locator.start_offset,
                        end_offset=span.locator.end_offset,
                        timestamp_ms=span.locator.timestamp_ms,
                        modality=span.modality.value,
                        text=span.text,
                        extraction_method=span.extraction_method,
                        confidence=span.confidence,
                    )
                    for span in new_spans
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
                .order_by(EvidenceRow.page, EvidenceRow.start_offset, EvidenceRow.evidence_id)
            )
            return [self._evidence_model(row) for row in rows]

    def get_evidence_by_ids(
        self,
        workspace_id: UUID,
        owner_sub: str,
        evidence_ids: list[UUID],
    ) -> list[EvidenceSpan]:
        requested = {str(evidence_id) for evidence_id in evidence_ids}
        if not requested:
            return []
        with self._sessions() as session:
            rows = session.scalars(
                select(EvidenceRow)
                .join(SourceRow)
                .join(WorkspaceRow)
                .where(
                    EvidenceRow.evidence_id.in_(requested),
                    SourceRow.workspace_id == str(workspace_id),
                    WorkspaceRow.owner_sub == owner_sub,
                )
            )
            return [self._evidence_model(row) for row in rows]

    def search_evidence_lexically(
        self,
        workspace_id: UUID,
        owner_sub: str,
        query: str,
        limit: int = 20,
    ) -> list[EvidenceSpan]:
        terms = list(
            dict.fromkeys(
                term
                for term in re.findall(r"[^\W_]{3,}", query.casefold())
                if term not in {"about", "from", "that", "this", "with", "what", "when", "where"}
            )
        )[:12]
        if not terms or limit <= 0:
            return []
        conditions = [EvidenceRow.text.ilike(f"%{term}%") for term in terms]
        with self._sessions() as session:
            rows = session.scalars(
                select(EvidenceRow)
                .join(SourceRow)
                .join(WorkspaceRow)
                .where(
                    SourceRow.workspace_id == str(workspace_id),
                    WorkspaceRow.owner_sub == owner_sub,
                    or_(*conditions),
                )
                .limit(max(200, limit * 10))
            ).all()
        ranked = sorted(
            rows,
            key=lambda row: (
                -sum(row.text.casefold().count(term) for term in terms),
                row.evidence_id,
            ),
        )
        return [self._evidence_model(row) for row in ranked[:limit]]

    def create_run(
        self,
        owner_sub: str,
        request: ResearchRunRequest,
        idempotency_key: str | None = None,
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
                run_row = self._run_row(run)
                run_row.idempotency_key = idempotency_key
                session.add(run_row)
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
                    created_at=datetime.now(UTC),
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
            if row is None:
                return None
            return ResearchPaperDraft(
                draft_id=UUID(row.draft_id),
                workspace_id=UUID(row.workspace_id),
                run_id=UUID(row.run_id),
                title=row.title,
                output_format=PaperOutputFormat(row.output_format),
                sections=[PaperSection.model_validate(section) for section in row.sections],
                claims=[ResearchClaim.model_validate(claim) for claim in row.claims],
                review_status=row.review_status,
            )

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
                event_type = "run.failed"
            else:
                job.status = "completed"
                run.status = ResearchRunStatus.COMPLETED.value
                run.error_code = None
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
                    created_at=now,
                )
            )
            job.status = "completed"
            job.lease_owner = None
            job.lease_expires_at = None
            run.status = ResearchRunStatus.COMPLETED.value
            run.error_code = None
            run.updated_at = now
            self._add_event(
                session,
                run.run_id,
                "run.completed",
                {"status": run.status, "draft_id": str(draft.draft_id)},
                now,
            )
            return ResearchRunStatus.COMPLETED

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
    def _run_row(run: ResearchRun) -> ResearchRunRow:
        return ResearchRunRow(
            run_id=str(run.run_id),
            workspace_id=str(run.workspace_id),
            owner_sub=run.owner_sub,
            question=run.question,
            max_sources=run.max_sources,
            max_tool_calls=run.max_tool_calls,
            max_runtime_seconds=run.max_runtime_seconds,
            status=run.status.value,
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
            cancel_requested_at=row.cancel_requested_at,
            created_at=row.created_at,
            updated_at=row.updated_at,
            error_code=row.error_code,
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
