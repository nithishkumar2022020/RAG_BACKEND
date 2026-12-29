from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import select, text

from app.core.crypto import encrypt_secret
from app.research.api_models import (
    BYOKKeyInfoResponse,
    ChatMessageResponse,
    ChatThreadResponse,
)
from app.research.models import (
    ClaimSupportStatus,
    DraftReviewStatus,
    EvidenceLocator,
    EvidenceSpan,
    PaperSection,
    ResearchClaim,
    ResearchPaperDraft,
    ResearchRunRequest,
    ResearchRunStatus,
    ResearchSource,
    ResearchSourceKind,
    ResearchWorkspaceCreate,
    SourceAccessLevel,
)
from app.research.store import (
    ChatMessageRow,
    EvidenceRow,
    PdfIngestionJobRow,
    ResearchJobRow,
    ResearchRepository,
    UserApiKeyRow,
)

MASTER_SECRET = "test-master-secret-32-chars-minimum-key!"


@pytest.fixture
def repository(tmp_path: Path):
    store = ResearchRepository(f"sqlite:///{tmp_path / 'research.db'}")
    store.create_schema()
    yield store
    store.close()


def test_workspace_source_evidence_and_job_survive_repository_restart(
    repository: ResearchRepository,
    tmp_path: Path,
):
    workspace = repository.create_workspace(
        "cognito-user-sub",
        ResearchWorkspaceCreate(title="Microplastics literature"),
    )
    source = ResearchSource(
        workspace_id=workspace.workspace_id,
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="Microplastics in marine systems",
        doi="10.1234/marine.2025",
        provider="crossref",
        external_id="10.1234/marine.2025",
        open_access_url="https://example.org/marine.pdf",
        access_level=SourceAccessLevel.ABSTRACT,
    )
    repository.add_source(source, "cognito-user-sub")
    evidence = EvidenceSpan(
        source_id=source.source_id,
        locator=EvidenceLocator(page=4, section="Results"),
        text="The study observed particles in sampled water.",
        extraction_method="abstract_text",
    )
    repository.add_evidence(workspace.workspace_id, "cognito-user-sub", [evidence])
    assert repository.list_sources(workspace.workspace_id, "cognito-user-sub") == [source]
    assert repository.list_sources(workspace.workspace_id, "other-user") is None
    assert repository.list_evidence(source.source_id, "cognito-user-sub") == [evidence]
    assert repository.list_evidence(source.source_id, "other-user") is None
    assert repository.get_source(source.source_id, "cognito-user-sub") == source
    assert repository.get_source(source.source_id, "other-user") is None
    run = repository.create_run(
        "cognito-user-sub",
        ResearchRunRequest(
            workspace_id=workspace.workspace_id,
            question="What does current evidence show about marine microplastics?",
        ),
    )
    job = repository.claim_next_job("worker-a")

    assert job is not None
    assert job.run_id == run.run_id
    assert job.owner_sub == "cognito-user-sub"
    assert repository.get_run(run.run_id, "other-user") is None
    assert repository.list_run_events(run.run_id, "other-user") == []

    repository.close()
    reopened = ResearchRepository(f"sqlite:///{tmp_path / 'research.db'}")
    try:
        persisted_run = reopened.get_run(run.run_id, "cognito-user-sub")
        assert persisted_run is not None
        assert persisted_run.status == ResearchRunStatus.PLANNING
        events = reopened.list_run_events(run.run_id, "cognito-user-sub")
        assert [event["event_type"] for event in events] == ["run.queued", "run.started"]
        assert reopened.get_workspace(workspace.workspace_id, "cognito-user-sub") is not None
        assert reopened.finish_job(job.job_id, "worker-a") == ResearchRunStatus.COMPLETED
        reopened.attach_run_evidence(run.run_id, "cognito-user-sub", [evidence.evidence_id])
        draft = ResearchPaperDraft(
            workspace_id=workspace.workspace_id,
            run_id=run.run_id,
            title="Evidence-grounded review",
            sections=[PaperSection(heading="Findings", content="A finding.")],
            claims=[
                ResearchClaim(
                    text="The study observed particles in sampled water.",
                    evidence_ids=[evidence.evidence_id],
                    support_status=ClaimSupportStatus.SUPPORTED,
                )
            ],
        )
        reopened.save_paper_draft(draft, "cognito-user-sub")
        assert reopened.get_paper_draft(draft.draft_id, "cognito-user-sub") == draft
        assert reopened.get_paper_draft(draft.draft_id, "other-user") is None
        approved = reopened.review_paper_draft(
            draft.draft_id,
            "cognito-user-sub",
            DraftReviewStatus.APPROVED,
        )
        assert approved is not None
        assert approved.review_status == DraftReviewStatus.APPROVED
        with pytest.raises(ValueError, match="cannot be changed"):
            reopened.review_paper_draft(
                draft.draft_id,
                "cognito-user-sub",
                DraftReviewStatus.REJECTED,
            )
    finally:
        reopened.close()


def test_workspace_owner_filter_prevents_cross_user_source_and_run_creation(
    repository: ResearchRepository,
):
    workspace = repository.create_workspace(
        "owner-sub",
        ResearchWorkspaceCreate(title="Private research"),
    )
    source = ResearchSource(
        workspace_id=workspace.workspace_id,
        kind=ResearchSourceKind.WEB_PAGE,
        title="Public page",
        canonical_url="https://example.org/article",
        access_level=SourceAccessLevel.FULL_TEXT,
    )

    assert repository.get_workspace(workspace.workspace_id, "other-sub") is None
    with pytest.raises(ValueError, match="workspace not found"):
        repository.add_source(source, "other-sub")
    with pytest.raises(ValueError, match="workspace not found"):
        repository.create_run(
            "other-sub",
            ResearchRunRequest(
                workspace_id=workspace.workspace_id,
                question="What evidence does this paper report?",
            ),
        )


def test_workspace_listing_is_scoped_to_owner(repository: ResearchRepository):
    first = repository.create_workspace(
        "owner-a",
        ResearchWorkspaceCreate(title="First workspace"),
    )
    repository.create_workspace(
        "owner-b",
        ResearchWorkspaceCreate(title="Other owner"),
    )

    assert repository.list_workspaces("owner-a") == [first]
    assert repository.list_workspaces("owner-missing") == []


def test_sources_deduplicate_by_doi_and_canonical_url(repository: ResearchRepository):
    workspace = repository.create_workspace(
        "owner-sub",
        ResearchWorkspaceCreate(title="Deduplicated sources"),
    )
    first = ResearchSource(
        workspace_id=workspace.workspace_id,
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="First title",
        doi="10.5555/source",
        canonical_url="https://publisher.example/first",
        access_level=SourceAccessLevel.METADATA,
    )
    repository.add_source(first, "owner-sub")

    same_doi = ResearchSource(
        workspace_id=workspace.workspace_id,
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="Updated title from another provider",
        doi="10.5555/source",
        canonical_url="https://publisher.example/updated",
        access_level=SourceAccessLevel.METADATA,
    )
    same_url = ResearchSource(
        workspace_id=workspace.workspace_id,
        kind=ResearchSourceKind.WEB_PAGE,
        title="Same URL",
        canonical_url="https://publisher.example/first",
        access_level=SourceAccessLevel.METADATA,
    )

    assert repository.add_source(same_doi, "owner-sub").source_id == first.source_id
    assert repository.add_source(same_url, "owner-sub").source_id == first.source_id
    assert repository.list_sources(workspace.workspace_id, "owner-sub") == [first]


def test_conflicting_source_identifiers_fail_instead_of_merging_records(
    repository: ResearchRepository,
):
    workspace = repository.create_workspace(
        "owner-sub",
        ResearchWorkspaceCreate(title="Conflicting identifiers"),
    )
    first = ResearchSource(
        workspace_id=workspace.workspace_id,
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="First record",
        doi="10.1234/first",
        canonical_url="https://publisher.example/first",
        access_level=SourceAccessLevel.METADATA,
    )
    second = ResearchSource(
        workspace_id=workspace.workspace_id,
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="Second record",
        doi="10.1234/second",
        canonical_url="https://publisher.example/second",
        access_level=SourceAccessLevel.METADATA,
    )
    repository.add_source(first, "owner-sub")
    repository.add_source(second, "owner-sub")
    conflicting = ResearchSource(
        workspace_id=workspace.workspace_id,
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="Ambiguous record",
        doi=first.doi,
        canonical_url=second.canonical_url,
        access_level=SourceAccessLevel.METADATA,
    )

    with pytest.raises(ValueError, match="conflict with multiple"):
        repository.add_source(conflicting, "owner-sub")


def test_run_idempotency_returns_same_run_and_rejects_changed_payload(
    repository: ResearchRepository,
):
    workspace = repository.create_workspace(
        "owner-sub",
        ResearchWorkspaceCreate(title="Idempotency"),
    )
    request = ResearchRunRequest(
        workspace_id=workspace.workspace_id,
        question="What does current evidence show?",
    )

    first = repository.create_run("owner-sub", request, idempotency_key="request-42")
    repeated = repository.create_run("owner-sub", request, idempotency_key="request-42")

    assert repeated.run_id == first.run_id
    assert [
        event["event_type"]
        for event in repository.list_run_events(first.run_id, "owner-sub")
    ] == ["run.queued"]
    with pytest.raises(ValueError, match="different request"):
        repository.create_run(
            "owner-sub",
            request.model_copy(update={"question": "How was the evidence collected?"}),
            idempotency_key="request-42",
        )


def test_evidence_must_reference_sources_in_the_same_owned_workspace(
    repository: ResearchRepository,
):
    workspace = repository.create_workspace(
        "owner-sub",
        ResearchWorkspaceCreate(title="Source boundary"),
    )
    foreign_workspace = repository.create_workspace(
        "owner-sub",
        ResearchWorkspaceCreate(title="Other collection"),
    )
    foreign_source = ResearchSource(
        workspace_id=foreign_workspace.workspace_id,
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="Different workspace",
        access_level=SourceAccessLevel.METADATA,
    )
    repository.add_source(foreign_source, "owner-sub")
    evidence = EvidenceSpan(
        source_id=foreign_source.source_id,
        locator=EvidenceLocator(section="Abstract"),
        text="Metadata evidence.",
        extraction_method="provider_metadata",
    )

    with pytest.raises(ValueError, match="not found in this workspace"):
        repository.add_evidence(workspace.workspace_id, "owner-sub", [evidence])


def test_run_evidence_and_paper_citations_are_workspace_scoped(
    repository: ResearchRepository,
):
    workspace = repository.create_workspace(
        "owner-sub",
        ResearchWorkspaceCreate(title="Citation boundary"),
    )
    other_workspace = repository.create_workspace(
        "owner-sub",
        ResearchWorkspaceCreate(title="Other citations"),
    )
    source = ResearchSource(
        workspace_id=other_workspace.workspace_id,
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="Different workspace",
        access_level=SourceAccessLevel.ABSTRACT,
    )
    repository.add_source(source, "owner-sub")
    evidence = EvidenceSpan(
        source_id=source.source_id,
        locator=EvidenceLocator(section="Abstract"),
        text="Evidence from another workspace.",
        extraction_method="abstract_text",
    )
    repository.add_evidence(other_workspace.workspace_id, "owner-sub", [evidence])
    run = repository.create_run(
        "owner-sub",
        ResearchRunRequest(
            workspace_id=workspace.workspace_id,
            question="What does the evidence show about this topic?",
        ),
    )

    with pytest.raises(ValueError, match="outside this research workspace"):
        repository.attach_run_evidence(run.run_id, "owner-sub", [evidence.evidence_id])
    job = repository.claim_next_job("worker")
    assert job is not None
    repository.finish_job(job.job_id, "worker")

    claim = ResearchClaim(
        text="A cited fact",
        evidence_ids=[evidence.evidence_id],
        support_status=ClaimSupportStatus.SUPPORTED,
    )
    draft = ResearchPaperDraft(
        workspace_id=workspace.workspace_id,
        run_id=run.run_id,
        title="Invalid evidence",
        sections=[PaperSection(heading="Findings")],
        claims=[claim],
    )
    with pytest.raises(ValueError, match="not available to this research run"):
        repository.save_paper_draft(draft, "owner-sub")


def test_new_paper_draft_cannot_be_saved_as_approved(
    repository: ResearchRepository,
):
    workspace = repository.create_workspace(
        "owner-sub",
        ResearchWorkspaceCreate(title="Review state"),
    )
    run = repository.create_run(
        "owner-sub",
        ResearchRunRequest(
            workspace_id=workspace.workspace_id,
            question="What does the evidence show about this topic?",
        ),
    )
    job = repository.claim_next_job("worker")
    assert job is not None
    repository.finish_job(job.job_id, "worker")
    draft = ResearchPaperDraft(
        workspace_id=workspace.workspace_id,
        run_id=run.run_id,
        title="Must be reviewed",
        sections=[PaperSection(heading="Synthesis")],
        review_status=DraftReviewStatus.APPROVED,
    )

    with pytest.raises(ValueError, match="remain in needs_review"):
        repository.save_paper_draft(draft, "owner-sub")


def test_expired_worker_lease_can_be_reclaimed_and_wrong_worker_cannot_finish(
    repository: ResearchRepository,
):
    workspace = repository.create_workspace(
        "owner-sub",
        ResearchWorkspaceCreate(title="Lease recovery"),
    )
    run = repository.create_run(
        "owner-sub",
        ResearchRunRequest(
            workspace_id=workspace.workspace_id,
            question="How are the experiments designed?",
        ),
    )
    first_claim = repository.claim_next_job("worker-a", lease_seconds=1)
    assert first_claim is not None
    with repository._sessions.begin() as session:
        job = session.get(ResearchJobRow, str(run.run_id))
        assert job is not None
        job.lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)

    second_claim = repository.claim_next_job("worker-b", lease_seconds=60)
    assert second_claim is not None
    assert second_claim.attempt == 2
    with pytest.raises(ValueError, match="lease is no longer owned"):
        repository.finish_job(run.run_id, "worker-a")
    assert repository.finish_job(run.run_id, "worker-b") == ResearchRunStatus.COMPLETED


def test_running_run_cancellation_is_observed_before_job_completion(
    repository: ResearchRepository,
):
    workspace = repository.create_workspace(
        "owner-sub",
        ResearchWorkspaceCreate(title="Cancellation"),
    )
    run = repository.create_run(
        "owner-sub",
        ResearchRunRequest(
            workspace_id=workspace.workspace_id,
            question="What does the available evidence say?",
        ),
    )
    job = repository.claim_next_job("worker")
    assert job is not None
    assert repository.is_cancel_requested(job.job_id, "worker") is False
    renewed_until = repository.renew_job_lease(job.job_id, "worker", lease_seconds=180)
    assert renewed_until > job.lease_expires_at

    cancelling = repository.cancel_run(run.run_id, "owner-sub")

    assert cancelling is not None
    assert cancelling.cancel_requested_at is not None
    assert cancelling.status == ResearchRunStatus.PLANNING
    assert repository.is_cancel_requested(job.job_id, "worker") is True
    assert repository.finish_job(job.job_id, "worker") == ResearchRunStatus.CANCELLED


def test_queued_run_can_be_cancelled_before_a_worker_claims_it(
    repository: ResearchRepository,
):
    workspace = repository.create_workspace(
        "owner-sub",
        ResearchWorkspaceCreate(title="Queued cancellation"),
    )
    run = repository.create_run(
        "owner-sub",
        ResearchRunRequest(
            workspace_id=workspace.workspace_id,
            question="What does the available evidence say?",
        ),
    )

    cancelled = repository.cancel_run(run.run_id, "owner-sub")

    assert cancelled is not None
    assert cancelled.status == ResearchRunStatus.CANCELLED
    assert repository.claim_next_job("worker") is None
    events = repository.list_run_events(run.run_id, "owner-sub")
    assert [event["event_type"] for event in events] == ["run.queued", "run.cancelled"]


def test_database_url_default_is_local_and_production_requires_remote_postgres():
    from app.core.config import Settings

    development = Settings(_env_file=None)
    assert development.research_database_url.startswith("sqlite:")

    with pytest.raises(ValueError, match="remote PostgreSQL RESEARCH_DATABASE_URL"):
        Settings(APP_ENV="production", _env_file=None)


# -----------------------------------------------------------------------------
# New Unified Repository Tests: Lifecycle, Cascades, Hybrid RRF, Queue, Chat, BYOK
# -----------------------------------------------------------------------------


def test_default_workspace_source_ingestion_and_cascade_deletes(
    repository: ResearchRepository,
):
    default_ws = repository.get_or_create_default_workspace("alice")
    assert default_ws.title == "Quick PDF Library"
    assert default_ws.is_default_library is True
    assert repository.get_or_create_default_workspace("alice").workspace_id == default_ws.workspace_id
    assert repository.get_or_create_default_workspace("bob").workspace_id != default_ws.workspace_id

    pdf_source = ResearchSource(
        workspace_id=default_ws.workspace_id,
        kind=ResearchSourceKind.UPLOADED_PDF,
        title="paper-a.pdf",
        access_level=SourceAccessLevel.USER_PROVIDED,
        ingestion_status="queued",
    )
    scholarly_source = ResearchSource(
        workspace_id=default_ws.workspace_id,
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="Scholarly reference",
        doi="10.1234/ref.2026",
        access_level=SourceAccessLevel.ABSTRACT,
    )
    repository.add_source(pdf_source, "alice")
    repository.add_source(scholarly_source, "alice")

    updated = repository.update_source_ingestion(
        pdf_source.source_id,
        "alice",
        status="failed",
        storage_key="documents/paper-a.pdf",
        error_detail="Corrupt trailer",
    )
    assert updated is not None
    assert updated.ingestion_status == "failed"
    assert updated.storage_key == "documents/paper-a.pdf"
    assert updated.error_detail == "Corrupt trailer"
    assert repository.update_source_ingestion(pdf_source.source_id, "bob", status="completed") is None

    recovered = repository.update_source_ingestion(
        pdf_source.source_id,
        "alice",
        status="completed",
        chunk_count=4,
    )
    assert recovered is not None
    assert recovered.ingestion_status == "completed"
    assert recovered.chunk_count == 4
    assert recovered.error_detail is None

    ev = EvidenceSpan(
        source_id=scholarly_source.source_id,
        locator=EvidenceLocator(page=1, section="Abstract"),
        text="Important abstract text.",
        extraction_method="abstract_text",
    )
    repository.add_evidence(default_ws.workspace_id, "alice", [ev])

    # Delete individual source cascades its evidence
    assert repository.delete_source(scholarly_source.source_id, "bob") is None
    deleted_scholarly = repository.delete_source(scholarly_source.source_id, "alice")
    assert deleted_scholarly is not None
    assert deleted_scholarly.source_id == scholarly_source.source_id
    assert repository.get_source(scholarly_source.source_id, "alice") is None

    # Create child chat thread, PDF job, and run before deleting workspace
    thread = repository.create_chat_thread(default_ws.workspace_id, "alice", title="Notes")
    repository.append_chat_message(thread["thread_id"], "alice", role="user", content="Hello")
    repository.enqueue_pdf_job("alice", default_ws.workspace_id, pdf_source.source_id, "paper-a.pdf")
    repository.create_run(
        "alice",
        ResearchRunRequest(
            workspace_id=default_ws.workspace_id,
            question="Summarize paper-a findings.",
        ),
    )

    assert repository.delete_workspace(default_ws.workspace_id, "bob") is None
    deleted_pdf_ids = repository.delete_workspace(default_ws.workspace_id, "alice")
    assert deleted_pdf_ids == [str(pdf_source.source_id)]
    assert repository.get_workspace(default_ws.workspace_id, "alice") is None
    assert repository.get_chat_thread(thread["thread_id"], "alice") is None

    with repository._sessions() as session:
        assert session.scalars(select(EvidenceRow)).all() == []
        assert session.scalars(select(PdfIngestionJobRow)).all() == []
        assert session.scalars(select(ChatMessageRow)).all() == []


def test_embedding_cache_and_missing_evidence_embeddings(repository: ResearchRepository):
    vec_a = [0.5] * 768
    vec_b = [0.25] * 768
    repository.store_embedding_cache({"hash_a": vec_a, "hash_b": vec_b}, "gemini-embedding-001")
    cached = repository.lookup_embedding_cache(["hash_a", "hash_missing", "hash_b"])
    assert cached == {"hash_a": vec_a, "hash_b": vec_b}

    # Idempotent overwrite in cache
    vec_a_new = [0.75] * 768
    repository.store_embedding_cache({"hash_a": vec_a_new}, "gemini-embedding-001")
    assert repository.lookup_embedding_cache(["hash_a"])["hash_a"] == vec_a_new

    ws = repository.create_workspace("alice", ResearchWorkspaceCreate(title="Embeddings"))
    src = ResearchSource(
        workspace_id=ws.workspace_id,
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="Vector test paper",
        access_level=SourceAccessLevel.FULL_TEXT,
    )
    repository.add_source(src, "alice")
    ev1 = EvidenceSpan(
        source_id=src.source_id,
        locator=EvidenceLocator(page=1),
        text="First chunk without vector",
        extraction_method="pdf_text",
    )
    ev2 = EvidenceSpan(
        source_id=src.source_id,
        locator=EvidenceLocator(page=2),
        text="Second chunk without vector",
        extraction_method="pdf_text",
    )
    repository.add_evidence(ws.workspace_id, "alice", [ev1, ev2])

    missing = repository.missing_evidence_embeddings(
        ws.workspace_id,
        [ev2.evidence_id, ev1.evidence_id, uuid4()],
    )
    assert missing == [ev2.evidence_id, ev1.evidence_id]

    saved_count = repository.save_evidence_embeddings(
        ws.workspace_id,
        {ev1.evidence_id: vec_a},
    )
    assert saved_count == 1
    assert repository.missing_evidence_embeddings(
        ws.workspace_id,
        [ev1.evidence_id, ev2.evidence_id],
    ) == [ev2.evidence_id]


def test_upsert_document_chunks_hybrid_rrf_and_source_chunks(repository: ResearchRepository):
    ws = repository.create_workspace("alice", ResearchWorkspaceCreate(title="Hybrid RRF"))
    src1 = ResearchSource(
        workspace_id=ws.workspace_id,
        kind=ResearchSourceKind.UPLOADED_PDF,
        title="alpha_study.pdf",
        doi="10.1000/alpha",
        access_level=SourceAccessLevel.USER_PROVIDED,
        ingestion_status="processing",
    )
    src2 = ResearchSource(
        workspace_id=ws.workspace_id,
        kind=ResearchSourceKind.UPLOADED_PDF,
        title="beta_study.pdf",
        access_level=SourceAccessLevel.USER_PROVIDED,
        ingestion_status="processing",
    )
    repository.add_source(src1, "alice")
    repository.add_source(src2, "alice")

    v_axis_0 = [1.0, 0.0, 0.0, 0.0] + [0.0] * 764
    v_axis_1 = [0.0, 1.0, 0.0, 0.0] + [0.0] * 764
    v_both = [0.9, 0.1, 0.0, 0.0] + [0.0] * 764

    count1 = repository.upsert_document_chunks(
        ws.workspace_id,
        "alice",
        src1.source_id,
        chunks=[
            {
                "page": 2,
                "chunk_index": 0,
                "section": "Results",
                "start_offset": 0,
                "end_offset": 65,
                "text": "Semantic match without exact rare keyword: oceanic polymer fragments.",
            },
            {
                "page": 1,
                "chunk_index": 0,
                "section": "Introduction",
                "start_offset": 0,
                "end_offset": 72,
                "text": "Hybrid winner mentioning nanoplastic bioaccumulation in copepods directly.",
            },
        ],
        vectors=[v_axis_0, v_both],
    )
    assert count1 == 2

    count2 = repository.upsert_document_chunks(
        ws.workspace_id,
        "alice",
        src2.source_id,
        chunks=[
            {
                "page": 3,
                "chunk_index": 0,
                "section": "Discussion",
                "start_offset": 10,
                "end_offset": 64,
                "text": "Lexical match mentioning copepods bioaccumulation under orthogonal vector.",
            }
        ],
        vectors=[v_axis_1],
    )
    assert count2 == 1

    refreshed_src1 = repository.get_source(src1.source_id, "alice")
    assert refreshed_src1 is not None
    assert refreshed_src1.ingestion_status == "completed"
    assert refreshed_src1.chunk_count == 2

    # Hybrid RRF search ranks chunk matching BOTH vector + lexical terms #1
    results = repository.hybrid_search_workspace(
        ws.workspace_id,
        "alice",
        query="nanoplastic bioaccumulation in copepods",
        query_vector=v_axis_0,
        candidates=10,
        top_k=3,
        rrf_k=60,
    )
    assert len(results) == 3
    assert "Hybrid winner" in results[0]["text"]
    assert results[0]["rrf_score"] > results[1]["rrf_score"]
    assert results[0]["filename"] == "alpha_study.pdf"
    assert results[0]["source_title"] == "alpha_study.pdf"
    assert results[0]["doi"] == "10.1000/alpha"
    assert results[0]["source_id"] == src1.source_id
    assert results[0]["document_id"] == str(src1.source_id)

    # Source filter & cross-owner isolation
    filtered = repository.hybrid_search_workspace(
        ws.workspace_id,
        "alice",
        query="copepods",
        query_vector=v_axis_0,
        source_ids=[src2.source_id],
    )
    assert len(filtered) == 1
    assert filtered[0]["source_id"] == src2.source_id
    assert repository.hybrid_search_workspace(ws.workspace_id, "alice", "copepods", source_ids=[]) == []
    assert repository.hybrid_search_workspace(ws.workspace_id, "intruder", "copepods", v_axis_0) == []

    # Lexical-only fallback when query_vector is None
    lex_only = repository.hybrid_search_workspace(
        ws.workspace_id,
        "alice",
        query="nanoplastic copepods",
        query_vector=None,
    )
    assert len(lex_only) == 2
    assert "Hybrid winner" in lex_only[0]["text"]

    # Whole-document ordered chunk listing
    all_chunks = repository.get_all_source_chunks("alice", [src2.source_id, src1.source_id])
    assert [(c["filename"], c["page"]) for c in all_chunks] == [
        ("alpha_study.pdf", 1),
        ("alpha_study.pdf", 2),
        ("beta_study.pdf", 3),
    ]
    assert repository.get_all_source_chunks("intruder", [src1.source_id]) == []


def test_search_evidence_lexically_ranks_full_workspace_beyond_200_rows(
    repository: ResearchRepository,
):
    ws = repository.create_workspace("alice", ResearchWorkspaceCreate(title="Large corpus"))
    src = ResearchSource(
        workspace_id=ws.workspace_id,
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="Large benchmark corpus",
        access_level=SourceAccessLevel.FULL_TEXT,
    )
    repository.add_source(src, "alice")

    spans = [
        EvidenceSpan(
            source_id=src.source_id,
            locator=EvidenceLocator(page=idx + 1),
            text=f"Background boilerplate observation number {idx} with generic context.",
            extraction_method="pdf_text",
        )
        for idx in range(240)
    ]
    needle = EvidenceSpan(
        source_id=src.source_id,
        locator=EvidenceLocator(page=245, section="Key Result"),
        text=" Superconducting topological qubit coherence exceeded 1.8 milliseconds.",
        extraction_method="pdf_text",
    )
    spans.append(needle)
    repository.add_evidence(ws.workspace_id, "alice", spans)

    ranked = repository.search_evidence_lexically(
        ws.workspace_id,
        "alice",
        "generic topological qubit coherence",
        limit=5,
    )
    assert ranked
    assert ranked[0].evidence_id == needle.evidence_id


def test_durable_pdf_job_queue_leases_and_byok_wiping(repository: ResearchRepository):
    ws = repository.get_or_create_default_workspace("alice")
    src = ResearchSource(
        workspace_id=ws.workspace_id,
        kind=ResearchSourceKind.UPLOADED_PDF,
        title="quantum.pdf",
        access_level=SourceAccessLevel.USER_PROVIDED,
    )
    repository.add_source(src, "alice")

    enqueued = repository.enqueue_pdf_job(
        "alice",
        ws.workspace_id,
        src.source_id,
        "quantum.pdf",
        semantic_chunking=True,
        analyze_visuals=True,
        encrypted_byok="v1:ephemeral-ciphertext",
    )
    job_id = enqueued["job_id"]
    assert enqueued["status"] == "queued"
    assert enqueued["document_id"] == str(src.source_id)
    assert repository.get_pdf_job(job_id, "bob") is None
    assert repository.get_pdf_job(job_id, "alice") == enqueued

    claimed = repository.claim_next_pdf_job("pdf-worker-1", lease_seconds=60)
    assert claimed is not None
    assert claimed["job_id"] == job_id
    assert claimed["workspace_id"] == ws.workspace_id
    assert claimed["source_id"] == src.source_id
    assert claimed["semantic_chunking"] is True
    assert claimed["analyze_visuals"] is True
    assert claimed["encrypted_byok"] == "v1:ephemeral-ciphertext"
    assert repository.claim_next_pdf_job("pdf-worker-2") is None

    # Expire lease and reclaim
    with repository._sessions.begin() as session:
        row = session.get(PdfIngestionJobRow, job_id)
        assert row is not None
        row.lease_expires_at = datetime.now(UTC) - timedelta(seconds=5)

    reclaimed = repository.claim_next_pdf_job("pdf-worker-2", lease_seconds=60)
    assert reclaimed is not None
    assert reclaimed["attempt"] == 2
    with pytest.raises(ValueError, match="no longer owned"):
        repository.complete_pdf_job(job_id, "pdf-worker-1", chunks=12)

    repository.complete_pdf_job(job_id, "pdf-worker-2", chunks=12)
    completed_status = repository.get_pdf_job(job_id, "alice")
    assert completed_status is not None
    assert completed_status["status"] == "completed"
    assert completed_status["chunks"] == 12
    assert completed_status["detail"] is None

    updated_src = repository.get_source(src.source_id, "alice")
    assert updated_src is not None
    assert updated_src.ingestion_status == "completed"
    assert updated_src.chunk_count == 12

    with repository._sessions() as session:
        row = session.get(PdfIngestionJobRow, job_id)
        assert row is not None
        assert row.encrypted_byok is None


def test_run_plan_byok_wiping_and_draft_in_place_editing(repository: ResearchRepository):
    ws = repository.create_workspace("alice", ResearchWorkspaceCreate(title="Synthesis"))
    src = ResearchSource(
        workspace_id=ws.workspace_id,
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="Primary source",
        access_level=SourceAccessLevel.FULL_TEXT,
    )
    repository.add_source(src, "alice")
    ev = EvidenceSpan(
        source_id=src.source_id,
        locator=EvidenceLocator(page=2, section="Methods"),
        text="Randomized controlled protocol with n=420 participants.",
        extraction_method="pdf_text",
    )
    repository.add_evidence(ws.workspace_id, "alice", [ev])

    run = repository.create_run(
        "alice",
        ResearchRunRequest(
            workspace_id=ws.workspace_id,
            question="How were the clinical cohorts randomized?",
        ),
        encrypted_byok="v1:transient-run-byok",
    )
    assert repository.get_run_encrypted_byok(run.run_id) == "v1:transient-run-byok"

    claimed = repository.claim_next_job("worker-1")
    assert claimed is not None
    repository.update_run_plan(
        claimed.job_id,
        "worker-1",
        sub_questions=["Cohort size?", "Randomization protocol?"],
        reflection_rounds=2,
    )
    updated_run = repository.get_run(run.run_id, "alice")
    assert updated_run is not None
    assert updated_run.sub_questions == ["Cohort size?", "Randomization protocol?"]
    assert updated_run.reflection_rounds == 2
    assert repository.list_workspace_runs(ws.workspace_id, "alice") == [updated_run]
    assert repository.list_workspace_runs(ws.workspace_id, "bob") is None

    claim = ResearchClaim(
        text="The trial randomized 420 participants.",
        evidence_ids=[ev.evidence_id],
        support_status=ClaimSupportStatus.SUPPORTED,
    )
    draft = ResearchPaperDraft(
        workspace_id=ws.workspace_id,
        run_id=run.run_id,
        title="Initial Draft",
        sections=[
            PaperSection(
                heading="Methods",
                content="Original prose.",
                claim_ids=[claim.claim_id],
            )
        ],
        claims=[claim],
    )
    status = repository.complete_job_with_draft(
        claimed.job_id,
        "worker-1",
        draft,
        [ev.evidence_id],
    )
    assert status == ResearchRunStatus.COMPLETED
    assert repository.get_run_encrypted_byok(run.run_id) is None

    fetched_for_run = repository.get_draft_for_run(run.run_id, "alice")
    assert fetched_for_run == draft
    assert repository.get_draft_for_run(run.run_id, "bob") is None
    assert repository.list_workspace_drafts(ws.workspace_id, "alice") == [draft]

    # Approve, then edit in-place -> version increments & review_status resets to needs_review!
    approved = repository.review_paper_draft(
        draft.draft_id,
        "alice",
        DraftReviewStatus.APPROVED,
    )
    assert approved is not None
    assert approved.review_status == DraftReviewStatus.APPROVED

    with pytest.raises(ValueError, match="claim missing from this draft"):
        repository.update_paper_draft(
            draft.draft_id,
            "alice",
            sections=[
                PaperSection(
                    heading="Methods",
                    content="Bad claim reference.",
                    claim_ids=[uuid4()],
                )
            ],
        )

    edited = repository.update_paper_draft(
        draft.draft_id,
        "alice",
        title="Revised Systematic Review",
        sections=[
            PaperSection(
                heading="Methods & Cohort",
                content="Updated researcher-edited synthesis.",
                claim_ids=[claim.claim_id],
            )
        ],
    )
    assert edited is not None
    assert edited.version == 2
    assert edited.title == "Revised Systematic Review"
    assert edited.review_status == DraftReviewStatus.NEEDS_REVIEW
    assert edited.sections[0].heading == "Methods & Cohort"


def test_multi_turn_workspace_chat_threads_and_messages(repository: ResearchRepository):
    ws = repository.create_workspace("alice", ResearchWorkspaceCreate(title="Chat Workspace"))
    src = ResearchSource(
        workspace_id=ws.workspace_id,
        kind=ResearchSourceKind.UPLOADED_PDF,
        title="chat_doc.pdf",
        access_level=SourceAccessLevel.USER_PROVIDED,
    )
    repository.add_source(src, "alice")
    ev = EvidenceSpan(
        source_id=src.source_id,
        locator=EvidenceLocator(page=5),
        text="Key finding on page 5.",
        extraction_method="pdf_text",
    )
    repository.add_evidence(ws.workspace_id, "alice", [ev])

    with pytest.raises(ValueError, match="not found in this workspace"):
        repository.create_chat_thread(ws.workspace_id, "alice", source_ids=[uuid4()])

    thread = repository.create_chat_thread(
        ws.workspace_id,
        "alice",
        title="Architecture Q&A",
        source_ids=[src.source_id],
    )
    validated_thread = ChatThreadResponse.model_validate(thread)
    assert validated_thread.title == "Architecture Q&A"
    assert validated_thread.message_count == 0
    assert thread["source_ids"] == [src.source_id]
    assert thread.get("source_ids") == [src.source_id]

    msg1 = repository.append_chat_message(
        thread["thread_id"],
        "alice",
        role="user",
        content="What is reported on page 5?",
    )
    msg2 = repository.append_chat_message(
        thread["thread_id"],
        "alice",
        role="assistant",
        content="Page 5 reports the key finding [chat_doc.pdf, p. 5].",
        citations=[{"document_id": str(src.source_id), "filename": "chat_doc.pdf", "page": 5}],
        evidence_ids=[ev.evidence_id],
        provider_used="gemini",
        model_used="gemini-2.5-flash",
    )
    validated_msg2 = ChatMessageResponse.model_validate(msg2)
    assert validated_msg2.provider_used == "gemini"
    assert validated_msg2.evidence_ids == [ev.evidence_id]

    refreshed_thread = repository.get_chat_thread(thread["thread_id"], "alice")
    assert refreshed_thread is not None
    assert refreshed_thread["message_count"] == 2
    assert repository.list_chat_threads(ws.workspace_id, "bob") is None

    history = repository.list_chat_messages(thread["thread_id"], "alice", limit=10)
    assert history == [msg1, msg2]
    latest_one = repository.list_chat_messages(thread["thread_id"], "alice", limit=1)
    assert latest_one == [msg2]
    assert repository.list_chat_messages(thread["thread_id"], "bob") is None

    assert repository.delete_chat_thread(thread["thread_id"], "bob") is False
    assert repository.delete_chat_thread(thread["thread_id"], "alice") is True
    assert repository.get_chat_thread(thread["thread_id"], "alice") is None


def test_byok_aes256gcm_vault_priority_and_tamper_rejection(
    repository: ResearchRepository,
):
    assert repository.resolve_byok_context("alice", MASTER_SECRET) is None

    saved = repository.save_user_byok_key(
        "alice",
        provider="gemini",
        api_key="AIzaSyVaultSecretKey123456",
        master_secret=MASTER_SECRET,
        label="Personal Gemini",
        rpm_limit=30,
    )
    validated_info = BYOKKeyInfoResponse.model_validate(saved)
    assert validated_info.provider == "gemini"
    assert validated_info.masked_key == "AIza••••3456"
    assert "VaultSecretKey" not in str(saved)
    assert saved["rpm_limit"] == 30

    # Verify ciphertext in SQLite is never plaintext
    with repository._sessions() as session:
        raw_row = session.get(UserApiKeyRow, str(saved["key_id"]))
        assert raw_row is not None
        assert raw_row.encrypted_key.startswith("v1:")
        assert "AIzaSyVaultSecretKey123456" not in raw_row.encrypted_key

    keys_listed = repository.list_user_byok_keys("alice")
    assert len(keys_listed) == 1
    assert keys_listed[0]["masked_key"] == "AIza••••3456"

    settings = repository.update_user_byok_settings(
        "alice",
        strict_byok=True,
        preferred_provider="gemini",
    )
    assert settings["strict_byok"] is True
    assert settings["preferred_provider"] == "gemini"
    assert repository.get_user_byok_settings("alice")["strict_byok"] is True

    # Browser header keys take priority ahead of decrypted vault keys
    ctx = repository.resolve_byok_context(
        "alice",
        MASTER_SECRET,
        header_byok={"keys": {"gemini": ["AIzaSyBrowserEphemeral9999"]}},
    )
    assert ctx is not None
    assert ctx.strict_byok is True
    assert ctx.keys["gemini"] == [
        "AIzaSyBrowserEphemeral9999",
        "AIzaSyVaultSecretKey123456",
    ]

    # Explicit header strict_byok=False overrides user setting
    ctx_override = repository.resolve_byok_context(
        "alice",
        MASTER_SECRET,
        header_byok={"strict_byok": False},
    )
    assert ctx_override is not None
    assert ctx_override.strict_byok is False

    # Wrong master secret fails AES-GCM authentication
    with pytest.raises(ValueError, match="AES-GCM"):
        repository.resolve_byok_context("alice", "wrong-master-secret-key-00000000")

    # Cross-user AAD swap tampering in DB is rejected by AES-GCM AAD verification!
    attacker_cipher = encrypt_secret(
        "AIzaSyAttackerKey00000000",
        MASTER_SECRET,
        aad="mallory:gemini",
    )
    with repository._sessions.begin() as session:
        victim_row = session.get(UserApiKeyRow, str(saved["key_id"]))
        assert victim_row is not None
        victim_row.encrypted_key = attacker_cipher

    with pytest.raises(ValueError, match="AES-GCM"):
        repository.resolve_byok_context("alice", MASTER_SECRET)

    assert repository.delete_user_byok_key(saved["key_id"], "bob") is False
    assert repository.delete_user_byok_key(saved["key_id"], "alice") is True
    assert repository.list_user_byok_keys("alice") == []


def test_postgresql_hybrid_search_cte_query_generation(
    repository: ResearchRepository,
    monkeypatch: pytest.MonkeyPatch,
):
    executed: dict[str, object] = {}
    sample_ev_id = str(uuid4())
    sample_src_id = str(uuid4())

    class _FakeMappings:
        def all(self):
            return [
                {
                    "evidence_id": sample_ev_id,
                    "source_id": sample_src_id,
                    "source_title": "pg_paper.pdf",
                    "doi": "10.1000/pg",
                    "page": 7,
                    "section": "Methods",
                    "chunk_index": 2,
                    "start_offset": 100,
                    "end_offset": 240,
                    "modality": "text",
                    "text": "PostgreSQL hybrid RRF vector + tsvector hit.",
                    "extraction_method": "pdf_text",
                    "rrf_score": 0.032786885,
                }
            ]

    class _FakeResult:
        def mappings(self):
            return _FakeMappings()

    class _FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, stmt, params):
            executed["sql"] = str(stmt)
            executed["params"] = params
            return _FakeResult()

    class _FakeDialect:
        name = "postgresql"

    monkeypatch.setattr(repository.engine, "dialect", _FakeDialect())
    monkeypatch.setattr(repository, "_sessions", lambda: _FakeSession())

    ws_id = uuid4()
    filter_src_id = uuid4()
    hits = repository.hybrid_search_workspace(
        ws_id,
        "pg-owner",
        "neural scaling laws",
        [0.1] * 768,
        source_ids=[filter_src_id],
        candidates=20,
        top_k=5,
        rrf_k=60,
    )
    assert len(hits) == 1
    assert hits[0]["evidence_id"].hex == sample_ev_id.replace("-", "")
    assert hits[0]["rrf_score"] == pytest.approx(0.032786885)
    sql_str = str(executed["sql"])
    assert "embedding <=> CAST(:qvec AS vector)" in sql_str
    assert "ts_rank_cd" in sql_str
    assert "websearch_to_tsquery" in sql_str
    assert "1.0 / (:rrf_k +" in sql_str
    assert isinstance(text(sql_str), type(text("SELECT 1")))
