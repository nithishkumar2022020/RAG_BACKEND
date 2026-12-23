from pathlib import Path

from fastapi.testclient import TestClient

from app.core.auth import require_authenticated_client
from app.core.config import Settings, get_settings
from app.main import app
from app.research.connectors import OpenAlexProvider
from app.research.dependencies import get_research_repository
from app.research.models import (
    ClaimSupportStatus,
    EvidenceLocator,
    EvidenceSpan,
    PaperSection,
    ResearchClaim,
    ResearchPaperDraft,
    ResearchRunRequest,
    ResearchSource,
    ResearchSourceKind,
    ResearchWorkspaceCreate,
    SourceAccessLevel,
    SourceCandidate,
)
from app.research.store import ResearchRepository


def test_discovery_api_persists_provider_sources_and_deduplicates_abstracts(
    tmp_path: Path,
    monkeypatch,
):
    repository = ResearchRepository(f"sqlite:///{tmp_path / 'research-api.db'}")
    repository.create_schema()
    settings = Settings(
        _env_file=None,
        research_database_url=f"sqlite:///{tmp_path / 'research-api.db'}",
        research_web_search_url="",
    )
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_research_repository] = lambda: repository
    app.dependency_overrides[require_authenticated_client] = lambda: {"sub": "owner-sub"}
    monkeypatch.setattr(
        OpenAlexProvider,
        "search",
        lambda self, query, limit=10: [
            SourceCandidate(
                provider="openalex",
                external_id="W123",
                kind=ResearchSourceKind.SCHOLARLY_RECORD,
                title="A study of evidence",
                canonical_url="https://doi.org/10.1234/example",
                doi="10.1234/example",
                access_level=SourceAccessLevel.ABSTRACT,
                abstract="The study reports a measurable finding.",
            )
        ],
    )
    try:
        with TestClient(app) as client:
            workspace_response = client.post(
                "/api/v1/research/workspaces",
                json={"title": "Climate evidence"},
            )
            assert workspace_response.status_code == 201
            assert "owner_sub" not in workspace_response.json()
            workspace_id = workspace_response.json()["workspace_id"]

            for _ in range(2):
                response = client.post(
                    f"/api/v1/research/workspaces/{workspace_id}/discover",
                    json={"query": "climate evidence", "providers": ["openalex"]},
                )
                assert response.status_code == 200
                assert len(response.json()["sources"]) == 1

            sources = client.get(
                f"/api/v1/research/workspaces/{workspace_id}/sources",
            ).json()
            assert len(sources) == 1
            evidence = client.get(
                f"/api/v1/research/sources/{sources[0]['source_id']}/evidence",
            ).json()
            assert len(evidence) == 1
            assert evidence[0]["text"] == "The study reports a measurable finding."

            run_response = client.post(
                f"/api/v1/research/workspaces/{workspace_id}/runs",
                headers={"Idempotency-Key": "research-request-1"},
                json={"question": "What does this study report?"},
            )
            assert run_response.status_code == 202
            assert "owner_sub" not in run_response.json()
            run_id = run_response.json()["run_id"]
            repeated_run = client.post(
                f"/api/v1/research/workspaces/{workspace_id}/runs",
                headers={"Idempotency-Key": "research-request-1"},
                json={"question": "What does this study report?"},
            )
            assert repeated_run.json()["run_id"] == run_id
            run_events = client.get(f"/api/v1/research/runs/{run_id}/events")
            assert [event["event_type"] for event in run_events.json()] == ["run.queued"]
            cancelled = client.post(f"/api/v1/research/runs/{run_id}/cancel")
            assert cancelled.json()["status"] == "cancelled"

            app.dependency_overrides[require_authenticated_client] = lambda: {
                "sub": "different-owner"
            }
            hidden_workspace = client.get(
                f"/api/v1/research/workspaces/{workspace_id}",
            )
            assert hidden_workspace.status_code == 404
    finally:
        app.dependency_overrides.clear()
        repository.close()


def test_paper_export_requires_approval_and_supports_markdown(
    tmp_path: Path,
):
    database_url = f"sqlite:///{tmp_path / 'research-export.db'}"
    repository = ResearchRepository(database_url)
    repository.create_schema()
    workspace = repository.create_workspace(
        "owner-sub",
        ResearchWorkspaceCreate(title="Paper export"),
    )
    source = ResearchSource(
        workspace_id=workspace.workspace_id,
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="Evidence in studies",
        canonical_url="https://example.org/study",
        doi="10.1234/export",
        access_level=SourceAccessLevel.ABSTRACT,
    )
    repository.add_source(source, "owner-sub")
    evidence = EvidenceSpan(
        source_id=source.source_id,
        locator=EvidenceLocator(section="Abstract", start_offset=0, end_offset=28),
        text="The study supports the claim.",
        extraction_method="abstract_text",
    )
    repository.add_evidence(workspace.workspace_id, "owner-sub", [evidence])
    run = repository.create_run(
        "owner-sub",
        ResearchRunRequest(
            workspace_id=workspace.workspace_id,
            question="What evidence does the study report?",
        ),
    )
    job = repository.claim_next_job("worker")
    assert job is not None
    repository.finish_job(job.job_id, "worker")
    repository.attach_run_evidence(run.run_id, "owner-sub", [evidence.evidence_id])
    draft = ResearchPaperDraft(
        workspace_id=workspace.workspace_id,
        run_id=run.run_id,
        title="Study findings",
        sections=[
            PaperSection(
                heading="Findings",
                content="The study supports the claim [1].",
            )
        ],
        claims=[
            ResearchClaim(
                text="The study supports the claim.",
                evidence_ids=[evidence.evidence_id],
                support_status=ClaimSupportStatus.SUPPORTED,
            )
        ],
    )
    repository.save_paper_draft(draft, "owner-sub")
    settings = Settings(_env_file=None, research_database_url=database_url)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_research_repository] = lambda: repository
    app.dependency_overrides[require_authenticated_client] = lambda: {"sub": "owner-sub"}
    try:
        with TestClient(app) as client:
            export_url = f"/api/v1/research/paper-drafts/{draft.draft_id}/export"
            blocked = client.get(export_url)
            assert blocked.status_code == 409

            reviewed = client.post(
                f"/api/v1/research/paper-drafts/{draft.draft_id}/review",
                json={"review_status": "approved"},
            )
            assert reviewed.status_code == 200
            assert reviewed.json()["review_status"] == "approved"

            exported = client.get(f"{export_url}?output_format=markdown")
            assert exported.status_code == 200
            assert exported.headers["content-type"].startswith("text/markdown")
            assert "# Study findings" in exported.text
            assert "The study supports the claim [1]." in exported.text
    finally:
        app.dependency_overrides.clear()
        repository.close()


def test_workspace_pdf_upload_persists_page_evidence_and_original_file(
    tmp_path: Path,
    monkeypatch,
):
    import pymupdf

    from app.research import routes
    from app.stores.document_storage import LocalDocumentStorage

    database_url = f"sqlite:///{tmp_path / 'research-upload.db'}"
    repository = ResearchRepository(database_url)
    repository.create_schema()
    workspace = repository.create_workspace(
        "owner-sub",
        ResearchWorkspaceCreate(title="PDF evidence"),
    )
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "A user-provided study reports a measured result.")
    content = document.tobytes()
    document.close()
    settings = Settings(
        _env_file=None,
        research_database_url=database_url,
        data_dir=tmp_path / "data",
        document_storage_backend="local",
    )
    monkeypatch.setattr(
        routes,
        "create_document_storage",
        lambda configured_settings: LocalDocumentStorage(tmp_path / "data" / "documents"),
    )
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_research_repository] = lambda: repository
    app.dependency_overrides[require_authenticated_client] = lambda: {"sub": "owner-sub"}
    try:
        with TestClient(app) as client:
            response = client.post(
                f"/api/v1/research/workspaces/{workspace.workspace_id}/sources/pdf",
                files={"file": ("study.pdf", content, "application/pdf")},
            )
            assert response.status_code == 201
            source = response.json()
            assert source["kind"] == "uploaded_pdf"
            assert source["access_level"] == "user_provided"
            evidence = client.get(
                f"/api/v1/research/sources/{source['source_id']}/evidence",
            ).json()
            assert "measured result" in " ".join(span["text"] for span in evidence)
            assert all(span["locator"]["page"] == 1 for span in evidence)
            assert (
                tmp_path / "data" / "documents" / f"{source['source_id']}.pdf"
            ).exists()
    finally:
        app.dependency_overrides.clear()
        repository.close()


def test_workspace_pdf_upload_can_add_opt_in_visual_evidence(
    tmp_path: Path,
    monkeypatch,
):
    import pymupdf

    from app.research import routes
    from app.stores.document_storage import LocalDocumentStorage

    database_url = f"sqlite:///{tmp_path / 'research-visual-upload.db'}"
    repository = ResearchRepository(database_url)
    repository.create_schema()
    workspace = repository.create_workspace(
        "owner-sub",
        ResearchWorkspaceCreate(title="Visual PDF evidence"),
    )
    document = pymupdf.open()
    document.new_page()
    content = document.tobytes()
    document.close()

    class VisualAnalyzer:
        @staticmethod
        def analyze_pdf_visuals(pdf_content):
            return [(1, "The chart shows a rising trend.")]

    settings = Settings(
        _env_file=None,
        research_database_url=database_url,
        data_dir=tmp_path / "data",
        document_storage_backend="local",
    )
    monkeypatch.setattr(
        routes,
        "get_research_rag_service",
        lambda configured_settings: VisualAnalyzer(),
    )
    monkeypatch.setattr(
        routes,
        "create_document_storage",
        lambda configured_settings: LocalDocumentStorage(tmp_path / "data" / "documents"),
    )
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_research_repository] = lambda: repository
    app.dependency_overrides[require_authenticated_client] = lambda: {"sub": "owner-sub"}
    try:
        with TestClient(app) as client:
            response = client.post(
                f"/api/v1/research/workspaces/{workspace.workspace_id}/sources/pdf",
                data={"analyze_visuals": "true"},
                files={"file": ("scanned.pdf", content, "application/pdf")},
            )
            assert response.status_code == 201
            evidence = client.get(
                f"/api/v1/research/sources/{response.json()['source_id']}/evidence",
            ).json()
            visual = [span for span in evidence if span["extraction_method"] == "gemini_visual_analysis"]
            assert len(visual) == 1
            assert visual[0]["locator"]["section"] == "Visual analysis"
            assert visual[0]["text"] == "The chart shows a rising trend."
    finally:
        app.dependency_overrides.clear()
        repository.close()
