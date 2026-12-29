from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

from docx import Document
from fastapi.testclient import TestClient
from PIL import Image
from pypdf import PdfReader, PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from app.core.auth import require_authenticated_client
from app.core.config import Settings, get_settings
from app.main import app
from app.research.connectors import OpenAlexProvider
from app.research.dependencies import (
    get_llm_orchestrator,
    get_rag_service,
    get_research_repository,
)
from app.research.models import (
    ClaimSupportStatus,
    EvidenceLocator,
    EvidenceSpan,
    PaperSection,
    ResearchAuthor,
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
from app.services.llm_orchestrator import (
    GenerationRequest,
    LLMOrchestrator,
    LLMSlot,
    RawProviderResult,
)
from app.services.rag import RagService


def _make_pdf_bytes(
    text: str | None = None,
    *,
    embed_image: bool = False,
) -> bytes:
    """Build valid PDF bytes with pypdf.PdfWriter + optional embedded PIL raster image."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)

    if text:
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT\n/F1 12 Tf\n72 720 Td\n({escaped}) Tj\nET".encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)

    if embed_image:
        image = Image.new("RGB", (96, 64), color=(28, 92, 184))
        img_pdf = BytesIO()
        image.save(img_pdf, format="PDF")
        img_page = PdfReader(BytesIO(img_pdf.getvalue())).pages[0]
        page.merge_page(img_page)

    out = BytesIO()
    writer.write(out)
    return out.getvalue()


def _parse_sse_events(raw_body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_raw = "{}"
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line.removeprefix("event: ").strip()
            elif line.startswith("data: "):
                data_raw = line.removeprefix("data: ").strip()
        events.append((event_name, json.loads(data_raw)))
    return events


# =========================================================================
# 1. Public Zero-Token Showcase & Live Orchestrator Telemetry Endpoints
# =========================================================================


def test_public_zero_token_showcase_and_telemetry_endpoints():
    platform_secret = "AIzaSyPublicHealthSecret0000001"
    settings = Settings(
        _env_file=None,
        gemini_api_key=platform_secret,
        allow_visitor_byok=True,
        research_web_search_url="https://searx.example.test",
    )
    orchestrator = LLMOrchestrator(settings)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_llm_orchestrator] = lambda: orchestrator
    try:
        with TestClient(app) as client:
            cfg = client.get("/api/v1/public/config")
            assert cfg.status_code == 200
            cfg_json = cfg.json()
            assert cfg_json["allow_visitor_byok"] is True
            assert "searxng" in cfg_json["supported_discovery_providers"]
            assert cfg_json["supported_export_formats"] == [
                "markdown",
                "docx",
                "latex",
                "bibtex",
            ]

            health = client.get("/api/v1/public/orchestrator-health")
            assert health.status_code == 200
            assert platform_secret not in health.text
            assert health.json()["total_slots"] >= 1
            assert all(
                slot["masked_key"] and platform_secret not in slot["masked_key"]
                for slot in health.json()["slots"]
            )

            showcase = client.get("/api/v1/public/showcase")
            assert showcase.status_code == 200
            showcase_data = showcase.json()
            assert len(showcase_data["sources"]) == 4
            assert showcase_data["draft"]["review_status"] == "approved"

            ask = client.post(
                "/api/v1/public/showcase/ask",
                json={
                    "question": (
                        "How do Self-RAG critique tokens (ISREL, ISSUP) compare "
                        "to Corrective RAG (CRAG)?"
                    )
                },
            )
            assert ask.status_code == 200
            ask_json = ask.json()
            assert "Self-RAG" in ask_json["answer"]
            assert "CRAG" in ask_json["answer"]
            assert len(ask_json["citations"]) >= 1

            bib_export = client.get("/api/v1/public/showcase/export?output_format=bibtex")
            assert bib_export.status_code == 200
            assert bib_export.headers["content-type"].startswith("application/x-bibtex")
            assert "@article{" in bib_export.text
            assert "10.48550/arxiv.2005.11401" in bib_export.text
            assert r"10.1162/tacl\_a\_00638" in bib_export.text
    finally:
        app.dependency_overrides.clear()


# =========================================================================
# 2. Discovery, Idempotent Run Submission, Cancel & Cross-Owner Isolation
# =========================================================================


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


# =========================================================================
# 3. In-Place Draft Editing & Markdown / DOCX / LaTeX / BibTeX Exports
# =========================================================================


def test_paper_draft_approval_in_place_edit_version_reset_and_all_exports(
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
        title="Evidence in Retrieval Studies",
        canonical_url="https://example.org/study",
        doi="10.1234/export-2026",
        authors=[ResearchAuthor(name="Ada Lovelace")],
        publisher="Journal of Grounded AI",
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

    claim = ResearchClaim(
        text="The study supports the claim.",
        evidence_ids=[evidence.evidence_id],
        support_status=ClaimSupportStatus.SUPPORTED,
    )
    draft = ResearchPaperDraft(
        workspace_id=workspace.workspace_id,
        run_id=run.run_id,
        title="Study findings",
        sections=[
            PaperSection(
                heading="Findings",
                content="The study supports the claim [1].",
                claim_ids=[claim.claim_id],
            )
        ],
        claims=[claim],
    )
    repository.save_paper_draft(draft, "owner-sub")
    settings = Settings(_env_file=None, research_database_url=database_url)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_research_repository] = lambda: repository
    app.dependency_overrides[require_authenticated_client] = lambda: {"sub": "owner-sub"}
    try:
        with TestClient(app) as client:
            export_url = f"/api/v1/research/paper-drafts/{draft.draft_id}/export"
            # Unapproved draft cannot be exported
            assert client.get(export_url).status_code == 409

            # Approve version 1 and verify markdown, docx, and latex exports
            reviewed = client.post(
                f"/api/v1/research/paper-drafts/{draft.draft_id}/review",
                json={"review_status": "approved"},
            )
            assert reviewed.status_code == 200
            assert reviewed.json()["review_status"] == "approved"
            assert reviewed.json()["version"] == 1

            md_resp = client.get(f"{export_url}?output_format=markdown")
            assert md_resp.status_code == 200
            assert md_resp.headers["content-type"].startswith("text/markdown")
            assert "# Study findings" in md_resp.text
            assert "The study supports the claim [1]." in md_resp.text

            docx_resp = client.get(f"{export_url}?output_format=docx")
            assert docx_resp.status_code == 200
            parsed_docx = Document(BytesIO(docx_resp.content))
            docx_text = "\n".join(p.text for p in parsed_docx.paragraphs)
            assert "Study findings" in docx_text

            tex_resp = client.get(f"{export_url}?output_format=latex")
            assert tex_resp.status_code == 200
            assert tex_resp.headers["content-type"].startswith("application/x-latex")
            assert r"\section{Findings}" in tex_resp.text

            # PATCH draft in-place -> version increments to 2 & review_status resets to needs_review
            patched = client.patch(
                f"/api/v1/research/paper-drafts/{draft.draft_id}",
                json={
                    "title": "Revised Study Findings v2",
                    "sections": [
                        {
                            "heading": "Executive Findings",
                            "content": "Updated synthesis with verified evidence [1].",
                            "claim_ids": [str(claim.claim_id)],
                            "needs_researcher_input": False,
                        }
                    ],
                },
            )
            assert patched.status_code == 200
            patched_json = patched.json()
            assert patched_json["version"] == 2
            assert patched_json["review_status"] == "needs_review"
            assert patched_json["title"] == "Revised Study Findings v2"

            # Export must now return 409 until re-approved
            blocked_after_edit = client.get(f"{export_url}?output_format=bibtex")
            assert blocked_after_edit.status_code == 409

            reapproved = client.post(
                f"/api/v1/research/paper-drafts/{draft.draft_id}/review",
                json={"review_status": "approved"},
            )
            assert reapproved.status_code == 200
            assert reapproved.json()["review_status"] == "approved"

            bib_resp = client.get(f"{export_url}?output_format=bibtex")
            assert bib_resp.status_code == 200
            assert bib_resp.headers["content-type"].startswith("application/x-bibtex")
            assert "@article{" in bib_resp.text
            assert "10.1234/export-2026" in bib_resp.text
            assert "Ada Lovelace" in bib_resp.text
    finally:
        app.dependency_overrides.clear()
        repository.close()


# =========================================================================
# 4. PDF Upload (pypdf + PIL), Download, Source Delete & Workspace Cleanup
# =========================================================================


def test_workspace_pdf_lifecycle_download_and_storage_cleanup(tmp_path: Path):
    database_url = f"sqlite:///{tmp_path / 'research-upload.db'}"
    repository = ResearchRepository(database_url)
    repository.create_schema()
    settings = Settings(
        _env_file=None,
        research_database_url=database_url,
        data_dir=tmp_path / "data",
        document_storage_backend="local",
    )
    content_1 = _make_pdf_bytes("A user-provided study reports a measured result.")
    content_2 = _make_pdf_bytes("Second workspace PDF for workspace deletion cleanup.")

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_research_repository] = lambda: repository
    app.dependency_overrides[require_authenticated_client] = lambda: {"sub": "owner-sub"}
    try:
        with TestClient(app) as client:
            ws_resp = client.post(
                "/api/v1/research/workspaces",
                json={"title": "PDF Lifecycle Workspace"},
            )
            assert ws_resp.status_code == 201
            workspace_id = ws_resp.json()["workspace_id"]

            # Upload PDF 1
            up1 = client.post(
                f"/api/v1/research/workspaces/{workspace_id}/sources/pdf",
                files={"file": ("study-one.pdf", content_1, "application/pdf")},
            )
            assert up1.status_code == 201
            source_1 = up1.json()
            source_1_id = source_1["source_id"]
            assert source_1["kind"] == "uploaded_pdf"
            assert source_1["access_level"] == "user_provided"
            pdf_path_1 = tmp_path / "data" / "documents" / f"{source_1_id}.pdf"
            assert pdf_path_1.is_file()

            evidence = client.get(
                f"/api/v1/research/sources/{source_1_id}/evidence",
            ).json()
            assert "measured result" in " ".join(span["text"] for span in evidence)
            assert all(span["locator"]["page"] == 1 for span in evidence)

            # Download PDF 1
            dl_resp = client.get(f"/api/v1/research/sources/{source_1_id}/download")
            assert dl_resp.status_code == 200
            assert dl_resp.headers["content-type"] == "application/pdf"
            assert 'filename="study-one.pdf"' in dl_resp.headers["content-disposition"]
            assert dl_resp.content == content_1

            # Delete Source 1 -> verifies 204 and local PDF file cleanup
            del_src = client.delete(f"/api/v1/research/sources/{source_1_id}")
            assert del_src.status_code == 204
            assert not pdf_path_1.exists()
            assert client.get(f"/api/v1/research/sources/{source_1_id}").status_code == 404

            # Upload PDF 2, then delete entire workspace -> verifies local PDF file cleanup
            up2 = client.post(
                f"/api/v1/research/workspaces/{workspace_id}/sources/pdf",
                files={"file": ("study-two.pdf", content_2, "application/pdf")},
            )
            assert up2.status_code == 201
            source_2_id = up2.json()["source_id"]
            pdf_path_2 = tmp_path / "data" / "documents" / f"{source_2_id}.pdf"
            assert pdf_path_2.is_file()

            del_ws = client.delete(f"/api/v1/research/workspaces/{workspace_id}")
            assert del_ws.status_code == 204
            assert not pdf_path_2.exists()
            assert client.get(f"/api/v1/research/workspaces/{workspace_id}").status_code == 404
    finally:
        app.dependency_overrides.clear()
        repository.close()


def test_workspace_pdf_upload_smart_visual_analysis_with_embedded_pil_image(
    tmp_path: Path,
):
    database_url = f"sqlite:///{tmp_path / 'research-visual-upload.db'}"
    repository = ResearchRepository(database_url)
    repository.create_schema()
    workspace = repository.create_workspace(
        "owner-sub",
        ResearchWorkspaceCreate(title="Visual PDF evidence"),
    )
    # Include >120 chars of native text PLUS a real embedded PIL image so smart
    # `detect_visual_pages` triggers specifically via `has_raster=True`!
    rich_page_text = (
        "Section 4 reports empirical benchmark latency across all retrieval configurations "
        "evaluated in our controlled laboratory cluster environment with figure telemetry."
    )
    content = _make_pdf_bytes(rich_page_text, embed_image=True)

    settings = Settings(
        _env_file=None,
        research_database_url=database_url,
        data_dir=tmp_path / "data",
        document_storage_backend="local",
        gemini_api_key="AIzaSyVisualTestKey00000000001",
        embedding_dimension=4,
    )
    visual_calls: list[int] = []

    def provider_invoker(slot: LLMSlot, request: GenerationRequest) -> RawProviderResult:
        assert request.role == "visual"
        assert len(request.images) == 1
        png_bytes, mime_type = request.images[0]
        assert mime_type == "image/png"
        assert png_bytes.startswith(b"\x89PNG")
        visual_calls.append(1)
        return RawProviderResult(text="The embedded chart shows a rising accuracy trend.")

    orchestrator = LLMOrchestrator(
        settings,
        provider_invoker=provider_invoker,
        embedding_invoker=lambda slot, texts, task, dim: [
            [0.5, 0.5, 0.0, 0.0] for _ in texts
        ],
    )
    rag = RagService(settings, repository, orchestrator=orchestrator)

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_research_repository] = lambda: repository
    app.dependency_overrides[get_llm_orchestrator] = lambda: orchestrator
    app.dependency_overrides[get_rag_service] = lambda: rag
    app.dependency_overrides[require_authenticated_client] = lambda: {"sub": "owner-sub"}
    try:
        with TestClient(app) as client:
            response = client.post(
                f"/api/v1/research/workspaces/{workspace.workspace_id}/sources/pdf",
                data={"analyze_visuals": "true"},
                files={"file": ("figure-paper.pdf", content, "application/pdf")},
            )
            assert response.status_code == 201
            assert len(visual_calls) == 1

            evidence = client.get(
                f"/api/v1/research/sources/{response.json()['source_id']}/evidence",
            ).json()
            visual = [
                span
                for span in evidence
                if span["extraction_method"] == "gemini_visual_analysis"
            ]
            assert len(visual) == 1
            assert visual[0]["locator"]["section"] == "Visual analysis"
            assert visual[0]["text"] == "The embedded chart shows a rising accuracy trend."
    finally:
        app.dependency_overrides.clear()
        repository.close()


# =========================================================================
# 5. Multi-Turn Workspace Chat (JSON + SSE Streaming + Thread Lifecycle)
# =========================================================================


def test_multi_turn_workspace_chat_json_and_sse_streaming(tmp_path: Path):
    database_url = f"sqlite:///{tmp_path / 'research-chat.db'}"
    repository = ResearchRepository(database_url)
    repository.create_schema()
    workspace = repository.create_workspace(
        "owner-sub",
        ResearchWorkspaceCreate(title="Multi-Turn Chat Workspace"),
    )
    source = repository.add_source(
        ResearchSource(
            workspace_id=workspace.workspace_id,
            kind=ResearchSourceKind.SCHOLARLY_RECORD,
            title="CRAG Corrective Retrieval",
            canonical_url="https://arxiv.org/abs/2401.15884",
            access_level=SourceAccessLevel.FULL_TEXT,
            ingestion_status="completed",
        ),
        "owner-sub",
    )
    span = EvidenceSpan(
        source_id=source.source_id,
        locator=EvidenceLocator(page=3, section="Evaluator", start_offset=0, end_offset=95),
        text="CRAG uses a lightweight 0.77B T5-large retrieval evaluator before generation.",
        extraction_method="pypdf_text",
    )
    repository.add_evidence(workspace.workspace_id, "owner-sub", [span])
    persisted = repository.list_evidence(source.source_id, "owner-sub")
    assert persisted
    repository.save_evidence_embeddings(
        workspace.workspace_id,
        {persisted[0].evidence_id: [1.0, 0.0, 0.0, 0.0]},
    )

    settings = Settings(
        _env_file=None,
        research_database_url=database_url,
        gemini_api_key="AIzaSyChatTestKey0000000000001",
        embedding_dimension=4,
    )
    captured_stream_prompts: list[str] = []

    def provider_invoker(slot: LLMSlot, request: GenerationRequest) -> RawProviderResult:
        return RawProviderResult(
            text="CRAG uses a 0.77B T5-large evaluator [CRAG Corrective Retrieval, p. 3].",
            input_tokens=50,
            output_tokens=20,
        )

    def stream_invoker(slot: LLMSlot, request: GenerationRequest):
        captured_stream_prompts.append(request.prompt)
        return iter(
            [
                "It runs ",
                "before generation [CRAG Corrective Retrieval, p. 3].",
            ]
        )

    orchestrator = LLMOrchestrator(
        settings,
        provider_invoker=provider_invoker,
        stream_invoker=stream_invoker,
        embedding_invoker=lambda slot, texts, task, dim: [
            [1.0, 0.0, 0.0, 0.0] for _ in texts
        ],
    )
    rag = RagService(settings, repository, orchestrator=orchestrator)

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_research_repository] = lambda: repository
    app.dependency_overrides[get_llm_orchestrator] = lambda: orchestrator
    app.dependency_overrides[get_rag_service] = lambda: rag
    app.dependency_overrides[require_authenticated_client] = lambda: {"sub": "owner-sub"}
    try:
        with TestClient(app) as client:
            # 1. Create thread
            thread_resp = client.post(
                f"/api/v1/research/workspaces/{workspace.workspace_id}/threads",
                json={"title": "CRAG Architecture Q&A"},
            )
            assert thread_resp.status_code == 201
            thread_id = thread_resp.json()["thread_id"]

            # 2. Turn 1 synchronous message
            msg1 = client.post(
                f"/api/v1/research/threads/{thread_id}/messages",
                json={"content": "What evaluator model does CRAG use?"},
            )
            assert msg1.status_code == 200
            msg1_json = msg1.json()
            assert msg1_json["role"] == "assistant"
            assert "0.77B T5-large" in msg1_json["content"]
            assert len(msg1_json["citations"]) == 1
            assert msg1_json["citations"][0]["page"] == 3

            # 3. Turn 2 SSE streaming message (must include Turn 1 in Prior conversation)
            stream_resp = client.post(
                f"/api/v1/research/threads/{thread_id}/messages/stream",
                json={"content": "When does that evaluator run?"},
            )
            assert stream_resp.status_code == 200
            assert stream_resp.headers["content-type"].startswith("text/event-stream")
            sse_events = _parse_sse_events(stream_resp.text)
            event_names = [name for name, _ in sse_events]
            assert "meta" in event_names
            assert "answer_chunk" in event_names
            assert "citations" in event_names
            assert event_names[-1] == "message_saved"

            assert len(captured_stream_prompts) == 1
            assert "Prior conversation (JSON):" in captured_stream_prompts[0]
            assert "What evaluator model does CRAG use?" in captured_stream_prompts[0]

            # 4. List thread messages (user1, assistant1, user2, assistant2)
            history_resp = client.get(f"/api/v1/research/threads/{thread_id}/messages")
            assert history_resp.status_code == 200
            messages = history_resp.json()
            assert [m["role"] for m in messages] == [
                "user",
                "assistant",
                "user",
                "assistant",
            ]
            assert messages[-1]["content"] == (
                "It runs before generation [CRAG Corrective Retrieval, p. 3]."
            )

            # 5. Delete thread
            del_resp = client.delete(f"/api/v1/research/threads/{thread_id}")
            assert del_resp.status_code == 204
            assert (
                client.get(f"/api/v1/research/threads/{thread_id}/messages").status_code
                == 404
            )
    finally:
        app.dependency_overrides.clear()
        repository.close()


# =========================================================================
# 6. Dual-Mode AES-256-GCM BYOK Vault & Orchestrator Health API
# =========================================================================


def test_byok_vault_crud_settings_verify_and_secret_masking(tmp_path: Path):
    database_url = f"sqlite:///{tmp_path / 'research-byok.db'}"
    repository = ResearchRepository(database_url)
    repository.create_schema()

    raw_user_key = "gsk_super_secret_user_vault_key_987654321"
    raw_platform_key = "AIzaSyPlatformPoolSecretKey000000099"
    settings = Settings(
        _env_file=None,
        research_database_url=database_url,
        gemini_api_key=raw_platform_key,
        byok_master_key="test-master-key-for-aes-256-gcm-vault-32bytes!",
    )
    orchestrator = LLMOrchestrator(
        settings,
        provider_invoker=lambda slot, req: RawProviderResult(text="OK"),
    )

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_research_repository] = lambda: repository
    app.dependency_overrides[get_llm_orchestrator] = lambda: orchestrator
    app.dependency_overrides[require_authenticated_client] = lambda: {"sub": "vault-owner"}
    try:
        with TestClient(app) as client:
            # 1. Save BYOK key into AES-256-GCM vault
            save_resp = client.post(
                "/api/v1/research/byok/keys",
                json={
                    "provider": "groq",
                    "api_key": raw_user_key,
                    "label": "Personal Groq Key",
                    "rpm_limit": 30,
                },
            )
            assert save_resp.status_code == 201
            saved_json = save_resp.json()
            key_id = saved_json["key_id"]
            assert saved_json["provider"] == "groq"
            assert saved_json["masked_key"] != raw_user_key
            assert raw_user_key not in save_resp.text
            assert "api_key" not in saved_json

            # 2. List BYOK keys -> never returns raw key, only masked_key
            list_resp = client.get("/api/v1/research/byok/keys")
            assert list_resp.status_code == 200
            assert raw_user_key not in list_resp.text
            keys_list = list_resp.json()
            assert len(keys_list) == 1
            assert keys_list[0]["key_id"] == key_id
            assert keys_list[0]["masked_key"] == saved_json["masked_key"]

            # 3. Update & read BYOK settings
            put_settings = client.put(
                "/api/v1/research/byok/settings",
                json={"strict_byok": True, "preferred_provider": "groq"},
            )
            assert put_settings.status_code == 200
            assert put_settings.json()["strict_byok"] is True
            assert put_settings.json()["preferred_provider"] == "groq"

            get_byok_cfg = client.get("/api/v1/research/byok/settings")
            assert get_byok_cfg.status_code == 200
            assert get_byok_cfg.json()["strict_byok"] is True

            # 4. Live single-key probe verification
            verify_resp = client.post(
                "/api/v1/research/byok/verify",
                json={"provider": "groq", "api_key": raw_user_key},
            )
            assert verify_resp.status_code == 200
            verify_json = verify_resp.json()
            assert verify_json["valid"] is True
            assert verify_json["status_code"] == 200
            assert raw_user_key not in verify_resp.text

            # 5. Authenticated orchestrator health endpoint
            orch_health = client.get("/api/v1/research/orchestrator/health")
            assert orch_health.status_code == 200
            assert raw_platform_key not in orch_health.text
            assert raw_user_key not in orch_health.text
            assert orch_health.json()["total_slots"] >= 1

            # 6. Delete BYOK key
            del_key = client.delete(f"/api/v1/research/byok/keys/{key_id}")
            assert del_key.status_code == 204
            assert client.get("/api/v1/research/byok/keys").json() == []
    finally:
        app.dependency_overrides.clear()
        repository.close()
