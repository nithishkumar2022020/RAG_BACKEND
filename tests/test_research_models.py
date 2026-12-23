from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.research.models import (
    ClaimSupportStatus,
    EvidenceLocator,
    EvidenceSpan,
    PaperOutputFormat,
    PaperSection,
    ResearchClaim,
    ResearchPaperDraft,
    ResearchRunRequest,
    ResearchSource,
    ResearchSourceKind,
    ResearchWorkspace,
    ResearchWorkspaceCreate,
    SourceAccessLevel,
    WorkspaceMember,
    WorkspaceRole,
)
from app.research.validation import validate_claim_evidence, validate_workspace_scope


def test_workspace_creation_request_does_not_accept_client_owner():
    with pytest.raises(ValidationError, match="owner_sub"):
        ResearchWorkspaceCreate(title="Comparative medicine", owner_sub="client-chosen-user")


def test_workspace_source_and_member_keep_owner_and_provenance():
    workspace = ResearchWorkspace(owner_sub="verified-sub", title="Climate literature")
    source = ResearchSource(
        workspace_id=workspace.workspace_id,
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="Climate impacts",
        doi="https://doi.org/10.1234/example.paper",
        canonical_url="https://example.org/paper",
        access_level=SourceAccessLevel.ABSTRACT,
    )
    member = WorkspaceMember(
        workspace_id=workspace.workspace_id,
        user_sub="collaborator-sub",
        role=WorkspaceRole.VIEWER,
    )

    assert source.doi == "10.1234/example.paper"
    assert source.retrieved_at.tzinfo is not None
    assert member.workspace_id == workspace.workspace_id
    assert workspace.owner_sub == "verified-sub"


def test_source_rejects_non_http_url_and_malformed_doi():
    with pytest.raises(ValidationError):
        ResearchSource(
            workspace_id=uuid4(),
            kind=ResearchSourceKind.WEB_PAGE,
            title="Unsafe scheme",
            canonical_url="file:///etc/passwd",
            access_level=SourceAccessLevel.FULL_TEXT,
        )
    with pytest.raises(ValidationError, match="DOI"):
        ResearchSource(
            workspace_id=uuid4(),
            kind=ResearchSourceKind.SCHOLARLY_RECORD,
            title="Malformed DOI",
            doi="not-a-doi",
            access_level=SourceAccessLevel.METADATA,
        )


def test_evidence_locator_requires_usable_page_section_or_time_location():
    with pytest.raises(ValidationError, match="evidence locator"):
        EvidenceLocator()
    with pytest.raises(ValidationError, match="end_offset"):
        EvidenceLocator(section="Results", start_offset=20, end_offset=10)


def test_supported_claims_require_evidence_and_reject_duplicate_ids():
    evidence_id = uuid4()
    with pytest.raises(ValidationError, match="at least one evidence span"):
        ResearchClaim(text="Supported fact", support_status=ClaimSupportStatus.SUPPORTED)
    with pytest.raises(ValidationError, match="duplicates"):
        ResearchClaim(
            text="Supported fact",
            evidence_ids=[evidence_id, evidence_id],
            support_status=ClaimSupportStatus.SUPPORTED,
        )


def test_claim_citations_must_resolve_to_evidence_in_this_run():
    span = EvidenceSpan(
        source_id=uuid4(),
        locator=EvidenceLocator(page=3),
        text="A source excerpt.",
        extraction_method="native_pdf_text",
    )
    claim = ResearchClaim(
        text="A cited fact",
        evidence_ids=[span.evidence_id],
        support_status=ClaimSupportStatus.SUPPORTED,
    )

    validate_claim_evidence([claim], [span])
    with pytest.raises(ValueError, match="not available to this research run"):
        validate_claim_evidence([claim], [])


def test_source_cannot_be_attached_to_a_different_workspace():
    workspace_id = uuid4()
    source_id = uuid4()

    with pytest.raises(ValueError, match="does not belong"):
        validate_workspace_scope(workspace_id, [source_id], {source_id: uuid4()})


def test_paper_draft_defaults_to_review_and_preserves_output_format():
    draft = ResearchPaperDraft(
        workspace_id=uuid4(),
        run_id=uuid4(),
        title="Literature synthesis",
        output_format=PaperOutputFormat.LATEX,
        sections=[
            PaperSection(
                heading="Methods",
                needs_researcher_input=True,
            )
        ],
    )

    assert draft.review_status.value == "needs_review"
    assert draft.output_format == PaperOutputFormat.LATEX
    assert draft.sections[0].needs_researcher_input


def test_paper_sections_cannot_reference_claims_outside_the_draft():
    with pytest.raises(ValidationError, match="claim missing from this draft"):
        ResearchPaperDraft(
            workspace_id=uuid4(),
            run_id=uuid4(),
            title="Invalid references",
            sections=[
                PaperSection(
                    heading="Findings",
                    claim_ids=[uuid4()],
                )
            ],
        )


def test_research_run_request_enforces_bounded_parameters():
    request = ResearchRunRequest(
        workspace_id=uuid4(),
        question="What does current evidence show?",
        max_sources=25,
    )
    assert request.max_sources == 25
    with pytest.raises(ValidationError):
        ResearchRunRequest(
            workspace_id=uuid4(),
            question="What does current evidence show?",
            max_sources=1000,
        )


def test_run_timestamps_require_timezone_and_monotonic_order():
    from app.research.models import ResearchRun

    now = datetime.now(UTC)
    with pytest.raises(ValidationError, match="cannot precede"):
        ResearchRun(
            workspace_id=uuid4(),
            owner_sub="verified-sub",
            question="What is known?",
            created_at=now,
            updated_at=now.replace(year=now.year - 1),
        )
