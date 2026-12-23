from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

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
from app.research.store import ResearchJobRow, ResearchRepository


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
    assert [event["event_type"] for event in repository.list_run_events(first.run_id, "owner-sub")] == [
        "run.queued"
    ]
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
        Settings(app_environment="production", _env_file=None)
