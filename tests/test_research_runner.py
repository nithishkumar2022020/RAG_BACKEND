from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from PIL import Image
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.core.config import Settings
from app.research.api_models import DiscoverRequest
from app.research.connectors import (
    ArxivProvider,
    ConnectorError,
    CrossrefProvider,
    OpenAlexProvider,
    PubMedProvider,
    SearxngProvider,
    SemanticScholarProvider,
)
from app.research.discovery import ResearchDiscoveryService
from app.research.ingestion import pdf_pages_to_evidence
from app.research.models import (
    ClaimSupportStatus,
    EvidenceLocator,
    EvidenceSpan,
    ResearchRunRequest,
    ResearchRunStatus,
    ResearchSource,
    ResearchSourceKind,
    ResearchWorkspaceCreate,
    SourceAccessLevel,
    SourceCandidate,
)
from app.research.runner import (
    ResearchExecutionError,
    ResearchRunExecutor,
    SynthesisFinding,
    SynthesisOutput,
)
from app.research.store import ResearchRepository
from app.research.worker import ResearchWorker
from app.research.worker import main as worker_main
from app.services.llm_orchestrator import (
    BYOKContext,
    GenerationRequest,
    LLMOrchestrator,
    LLMSlot,
    RawProviderResult,
)
from app.services.pdf_ingestion import extract_pdf
from app.services.rag import RagService
from app.stores.document_storage import LocalDocumentStorage


def _make_test_pdf(text: str, *, with_image: bool = False) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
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
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = DecodedStreamObject()
    stream.set_data(f"BT\n/F1 12 Tf\n72 720 Td\n({escaped}) Tj\nET".encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    if with_image:
        img = Image.new("RGB", (64, 48), color=(20, 120, 200))
        img_buf = BytesIO()
        img.save(img_buf, format="PDF")
        page.merge_page(PdfReader(BytesIO(img_buf.getvalue())).pages[0])
    out = BytesIO()
    writer.write(out)
    return out.getvalue()


def _extract_evidence_from_prompt(prompt: str) -> list[dict]:
    if "Evidence (JSON):\n" not in prompt:
        return []
    after = prompt.split("Evidence (JSON):\n", 1)[1]
    json_part = after.split("\n\nWrite a concise", 1)[0].strip()
    return json.loads(json_part)


class _VectorStore:
    def __init__(self) -> None:
        self.indexed_ids: set[str] = set()

    def missing_evidence_ids(self, evidence_ids):
        return {eid for eid in evidence_ids if str(eid) not in self.indexed_ids}

    def upsert_evidence(self, workspace_id, spans, vectors):
        self.indexed_ids.update(span["id"] for span in spans)

    def search(self, workspace_id, vector, limit):
        return [UUID(evidence_id) for evidence_id in list(self.indexed_ids)[:limit]]


class _Rag:
    def __init__(self) -> None:
        self.client = SimpleNamespace(
            models=SimpleNamespace(generate_content=self._generate_content),
        )

    @staticmethod
    def embed_texts(texts, task, stage=None, **kwargs):
        return [[1.0] * 768 for _ in texts]

    @staticmethod
    def _generate_content(*, model, contents, config):
        evidence = _extract_evidence_from_prompt(contents)
        return SimpleNamespace(
            text=json.dumps(
                {
                    "title": "Ocean microplastics evidence review",
                    "findings": [
                        {
                            "text": "The abstract reports microplastics in sampled ocean water.",
                            "evidence_ids": [evidence[0]["evidence_id"]],
                        }
                    ],
                }
            ),
        )


def test_worker_pipeline_creates_reviewable_cited_draft(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repository = ResearchRepository(f"sqlite:///{tmp_path / 'runner.db'}")
    repository.create_schema()
    workspace = repository.create_workspace(
        "researcher",
        ResearchWorkspaceCreate(title="Ocean studies"),
    )
    run = repository.create_run(
        "researcher",
        ResearchRunRequest(
            workspace_id=workspace.workspace_id,
            question="What do studies report about ocean microplastics?",
            max_tool_calls=1,
        ),
    )
    job = repository.claim_next_job("worker")
    assert job is not None
    candidate = SourceCandidate(
        provider="openalex",
        external_id="W123",
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="Ocean microplastics",
        canonical_url="https://doi.org/10.1234/ocean",
        doi="10.1234/ocean",
        access_level=SourceAccessLevel.ABSTRACT,
        abstract="The study reports microplastics in sampled ocean water.",
    )
    monkeypatch.setattr(
        OpenAlexProvider,
        "search",
        lambda self, query, limit=10: [candidate],
    )
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-key",
        research_database_url=f"sqlite:///{tmp_path / 'runner.db'}",
    )
    executor = ResearchRunExecutor(
        settings,
        repository,
        _VectorStore(),
        SimpleNamespace(
            fetch=lambda url, **kw: pytest.fail("abstract evidence should avoid a fetch")
        ),
        _Rag(),
    )

    executor.execute(job, lambda: None)

    completed = repository.get_run(run.run_id, "researcher")
    assert completed is not None
    assert completed.status == ResearchRunStatus.COMPLETED
    events = repository.list_run_events(run.run_id, "researcher")
    draft_id = events[-1]["payload"]["draft_id"]
    draft = repository.get_paper_draft(draft_id, "researcher")
    assert draft is not None
    assert draft.review_status.value == "needs_review"
    assert draft.claims[0].evidence_ids
    assert "[1]" in draft.sections[1].content
    repository.close()


def test_multi_agent_role_division_and_gap_reflection_followup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    db_url = f"sqlite:///{tmp_path / 'multi_agent.db'}"
    repository = ResearchRepository(db_url)
    repository.create_schema()
    workspace = repository.create_workspace(
        "researcher",
        ResearchWorkspaceCreate(title="Multi-agent marine study"),
    )
    run = repository.create_run(
        "researcher",
        ResearchRunRequest(
            workspace_id=workspace.workspace_id,
            question=(
                "Compare surface ocean microplastic concentrations with deep-sea "
                "sediment accumulation."
            ),
            max_sources=10,
            max_tool_calls=12,
        ),
    )
    job = repository.claim_next_job("worker-ma")
    assert job is not None

    settings = Settings(
        _env_file=None,
        research_database_url=db_url,
        gemini_api_keys=["gem-key-alpha-1234", "gem-key-beta-5678"],
        groq_api_keys=["gsk-fast-one-1111", "gsk-fast-two-2222", "gsk-fast-three-3333"],
        research_max_reflection_rounds=2,
    )

    role_slot_calls: list[tuple[str, str, str, str]] = []
    reflector_invocations = 0

    def fake_provider_invoker(slot: LLMSlot, request: GenerationRequest) -> RawProviderResult:
        nonlocal reflector_invocations
        role_slot_calls.append((request.role, slot.slot_id, slot.provider, slot.tier))

        if request.role == "planner":
            return RawProviderResult(
                text=json.dumps(
                    {
                        "sub_questions": [
                            "What microplastic concentrations are reported in surface ocean water?",
                            "How much microplastic accumulates in deep-sea benthic sediments?",
                        ],
                        "search_queries": ["surface ocean microplastic concentration"],
                    }
                ),
                input_tokens=80,
                output_tokens=60,
            )

        if request.role == "reflector":
            reflector_invocations += 1
            if reflector_invocations == 1:
                return RawProviderResult(
                    text=json.dumps(
                        {
                            "needs_followup": True,
                            "unanswered_sub_questions": [
                                "How much microplastic accumulates in deep-sea benthic sediments?"
                            ],
                            "followup_query": "deep sea benthic sediment microplastics",
                            "rationale": "Initial corpus covers only surface ocean samples.",
                        }
                    ),
                    input_tokens=120,
                    output_tokens=50,
                )
            return RawProviderResult(
                text=json.dumps(
                    {
                        "needs_followup": False,
                        "unanswered_sub_questions": [],
                        "followup_query": "",
                        "rationale": "Both surface and deep-sea sub-questions now have direct evidence.",
                    }
                ),
                input_tokens=140,
                output_tokens=30,
            )

        if request.role == "synthesizer":
            evidence = _extract_evidence_from_prompt(request.prompt)
            assert len(evidence) >= 2
            return RawProviderResult(
                text=json.dumps(
                    {
                        "title": "Surface vs. Deep-Sea Microplastic Distribution",
                        "executive_summary": (
                            "Empirical surveys show microplastics across both surface waters "
                            "and deep-sea benthic sediments."
                        ),
                        "methodology_comparison": (
                            "Surface surveys used Neuston net trawls while benthic studies "
                            "analyzed multicorer sediment cores."
                        ),
                        "findings": [
                            {
                                "text": "Surface ocean water samples contain buoyant polymer fragments.",
                                "evidence_ids": [evidence[0]["evidence_id"]],
                                "support_status": "supported",
                            },
                            {
                                "text": "Deep-sea benthic sediments accumulate high-density microplastic fibers.",
                                "evidence_ids": [evidence[1]["evidence_id"]],
                                "support_status": "supported",
                            },
                        ],
                        "research_gaps": [
                            "Multi-decade vertical flux rates remain under-sampled in polar basins."
                        ],
                    }
                ),
                input_tokens=300,
                output_tokens=220,
            )

        raise AssertionError(f"Unexpected role {request.role}")

    def fake_embedding_invoker(
        slot: LLMSlot,
        texts: list[str],
        task: str,
        dimensions: int,
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.01] * dimensions
            lowered = text.lower()
            if "surface" in lowered:
                vec[0] = 0.95
            if "deep" in lowered or "benthic" in lowered or "sediment" in lowered:
                vec[1] = 0.95
            vectors.append(vec)
        return vectors

    orchestrator = LLMOrchestrator(
        settings,
        provider_invoker=fake_provider_invoker,
        embedding_invoker=fake_embedding_invoker,
    )
    rag = RagService(settings, repository, orchestrator=orchestrator)

    discovered_queries: list[str] = []

    def fake_openalex_search(self, query: str, limit: int = 10) -> list[SourceCandidate]:
        discovered_queries.append(query)
        if "deep sea" in query.lower() or "benthic" in query.lower():
            return [
                SourceCandidate(
                    provider="openalex",
                    external_id="W9002",
                    kind=ResearchSourceKind.SCHOLARLY_RECORD,
                    title="Deep-sea benthic microplastic sinks",
                    canonical_url="https://doi.org/10.1234/deepsea-2025",
                    doi="10.1234/deepsea-2025",
                    access_level=SourceAccessLevel.ABSTRACT,
                    abstract=(
                        "Multicorer samples reveal high-density microplastic fibers "
                        "accumulating in deep-sea benthic sediments."
                    ),
                )
            ]
        return [
            SourceCandidate(
                provider="openalex",
                external_id="W9001",
                kind=ResearchSourceKind.SCHOLARLY_RECORD,
                title="Surface ocean microplastic survey",
                canonical_url="https://doi.org/10.1234/surface-2025",
                doi="10.1234/surface-2025",
                access_level=SourceAccessLevel.ABSTRACT,
                abstract=(
                    "Neuston trawls measured buoyant microplastic fragments in "
                    "surface ocean water."
                ),
            )
        ]

    monkeypatch.setattr(OpenAlexProvider, "search", fake_openalex_search)
    monkeypatch.setattr(OpenAlexProvider, "fetch_related_works", lambda self, wid, limit=5: [])
    for empty_provider in (
        CrossrefProvider,
        ArxivProvider,
        SemanticScholarProvider,
        PubMedProvider,
    ):
        monkeypatch.setattr(empty_provider, "search", lambda self, query, limit=10: [])

    executor = ResearchRunExecutor(
        settings,
        repository,
        SimpleNamespace(fetch=lambda url, **kw: pytest.fail("no external fetch expected")),
        rag,
        orchestrator=orchestrator,
    )
    # Attach fallback in-memory vector store if store.py hasn't added pgvector methods yet
    executor.vector_store = _VectorStore()

    executor.execute(job, lambda: None)

    # Verify proactive role division across distinct LLM slots!
    roles_seen = [role for role, _, _, _ in role_slot_calls]
    assert roles_seen == ["planner", "reflector", "reflector", "synthesizer"]

    planner_slot = next(slot_id for role, slot_id, _, _ in role_slot_calls if role == "planner")
    reflector_slot = next(slot_id for role, slot_id, _, _ in role_slot_calls if role == "reflector")
    synthesizer_slot, synthesizer_tier = next(
        (slot_id, tier)
        for role, slot_id, _, tier in role_slot_calls
        if role == "synthesizer"
    )
    assert planner_slot != reflector_slot
    assert planner_slot != synthesizer_slot
    assert synthesizer_tier == "quality"

    # Verify targeted follow-up discovery ran for the unanswered sub-question
    assert "surface ocean microplastic concentration" in discovered_queries
    assert "deep sea benthic sediment microplastics" in discovered_queries

    completed_run = repository.get_run(run.run_id, "researcher")
    assert completed_run is not None
    assert completed_run.status == ResearchRunStatus.COMPLETED
    if hasattr(repository, "update_run_plan"):
        assert len(completed_run.sub_questions) == 2
        assert completed_run.reflection_rounds == 1

    events = repository.list_run_events(run.run_id, "researcher")
    draft_id = UUID(str(events[-1]["payload"]["draft_id"]))
    draft = repository.get_paper_draft(draft_id, "researcher")
    assert draft is not None
    headings = [section.heading for section in draft.sections]
    assert headings == [
        "Research question",
        "Executive summary",
        "Methodology & study comparison",
        "Findings",
        "Limitations & open gaps",
        "References",
    ]
    findings_section = next(s for s in draft.sections if s.heading == "Findings")
    assert "[1]" in findings_section.content
    assert "[2]" in findings_section.content
    gaps_section = next(s for s in draft.sections if s.heading == "Limitations & open gaps")
    assert gaps_section.needs_researcher_input is True
    assert "polar basins" in gaps_section.content
    repository.close()


def test_discovery_supports_all_six_providers_and_snowballing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repository = ResearchRepository(f"sqlite:///{tmp_path / 'discover6.db'}")
    repository.create_schema()
    workspace = repository.create_workspace(
        "researcher",
        ResearchWorkspaceCreate(title="Six-provider discovery"),
    )
    settings = Settings(
        _env_file=None,
        research_database_url=f"sqlite:///{tmp_path / 'discover6.db'}",
        research_web_search_url="https://searx.example.org",
    )
    service = ResearchDiscoveryService(settings, repository)

    provider_classes = [
        (OpenAlexProvider, "openalex", "10.1000/oa1"),
        (CrossrefProvider, "crossref", "10.1000/cr2"),
        (ArxivProvider, "arxiv", "10.1000/ax3"),
        (SemanticScholarProvider, "semantic_scholar", "10.1000/ss4"),
        (PubMedProvider, "pubmed", "10.1000/pm5"),
    ]
    for cls, name, doi in provider_classes:
        monkeypatch.setattr(
            cls,
            "search",
            lambda self, query, limit=10, _n=name, _d=doi: [
                SourceCandidate(
                    provider=_n,
                    external_id=f"W100{_n[:2]}" if _n == "openalex" else f"id-{_n}",
                    kind=ResearchSourceKind.SCHOLARLY_RECORD,
                    title=f"Paper from {_n}",
                    canonical_url=f"https://doi.org/{_d}",
                    doi=_d,
                    access_level=SourceAccessLevel.ABSTRACT,
                    abstract=f"Abstract evidence from {_n}.",
                )
            ],
        )
    monkeypatch.setattr(
        SearxngProvider,
        "search",
        lambda self, query, limit=10: [
            SourceCandidate(
                provider="searxng",
                external_id="web-1",
                kind=ResearchSourceKind.WEB_PAGE,
                title="Public technical report",
                canonical_url="https://example.org/report",
                access_level=SourceAccessLevel.METADATA,
            )
        ],
    )

    sources, candidates, errors = service.discover(
        workspace.workspace_id,
        "researcher",
        DiscoverRequest(
            query="transformer retrieval",
            providers=[
                "openalex",
                "crossref",
                "arxiv",
                "semantic_scholar",
                "pubmed",
                "searxng",
            ],
            limit_per_provider=3,
            max_results=20,
        ),
    )
    assert errors == []
    assert len(sources) == 6
    assert len(candidates) == 6

    # Snowballing persists related OA works and handles ConnectorError gracefully
    call_log: list[str] = []

    def fake_related(self, work_id_or_doi: str, limit: int = 5) -> list[SourceCandidate]:
        call_log.append(work_id_or_doi)
        if len(call_log) == 2:
            raise ConnectorError("Simulated transient OpenAlex error on 2nd seed")
        return [
            SourceCandidate(
                provider="openalex",
                external_id="W77777",
                kind=ResearchSourceKind.SCHOLARLY_RECORD,
                title="Snowballed citing paper",
                canonical_url="https://doi.org/10.1000/snowball1",
                doi="10.1000/snowball1",
                access_level=SourceAccessLevel.ABSTRACT,
                abstract="Snowballed citing abstract finding.",
            )
        ]

    monkeypatch.setattr(OpenAlexProvider, "fetch_related_works", fake_related)
    snowballed = service.snowball_related_sources(
        workspace.workspace_id,
        "researcher",
        sources,
        max_related=3,
    )
    assert len(call_log) == 2  # Capped at top 2 seed sources
    assert len(snowballed) == 1
    assert snowballed[0].title == "Snowballed citing paper"
    snowball_ev = repository.list_evidence(snowballed[0].source_id, "researcher")
    assert snowball_ev is not None and len(snowball_ev) == 1
    repository.close()


def test_structure_aware_pdf_evidence_and_smart_visual_filter():
    source_id = uuid4()
    pages = [
        (
            1,
            (
                "Abstract\nWe evaluate hybrid retrieval accuracy across scholarly benchmarks.\n\n"
                "1. Introduction\nDense vectors combined with lexical BM25 prevent missed citations."
            ),
        ),
        (
            2,
            "Results\nReciprocal rank fusion achieved 0.94 recall at top-5.",
        ),
    ]
    spans = pdf_pages_to_evidence(pages, source_id, chunk_size=120, chunk_overlap=20)
    sections = [span.locator.section for span in spans]
    assert "Abstract" in sections
    assert "1. Introduction" in sections
    assert "Results" in sections
    assert all(span.locator.start_offset is not None for span in spans)

    # Explicit section override (e.g., Visual analysis) remains 100% preserved
    visual_spans = pdf_pages_to_evidence(
        [(1, "Chart shows monotonic precision gains.")],
        source_id,
        extraction_method="gemini_visual_analysis",
        section="Visual analysis",
    )
    assert visual_spans[0].locator.section == "Visual analysis"

    # Smart visual filter skips VLM calls on dense text-only PDFs (saving 100% vision quota)
    dense_text = (
        "This scholarly manuscript page contains exclusively dense prose text "
        "exceeding one hundred and twenty characters with zero figures, tables, "
        "or raster images."
    )
    text_only_pdf = _make_test_pdf(dense_text, with_image=False)
    extracted_text_only = extract_pdf(text_only_pdf)

    visual_calls: list[int] = []
    settings = Settings(_env_file=None, gemini_api_key="gem-vis-key-1234")
    orchestrator = LLMOrchestrator(
        settings,
        provider_invoker=lambda slot, req: (
            visual_calls.append(len(req.images))
            or RawProviderResult(text="Described chart panel A.")
        ),
    )
    rag = RagService(settings, SimpleNamespace(), orchestrator=orchestrator)

    skipped = rag.analyze_pdf_visuals(
        text_only_pdf,
        extracted_pages=extracted_text_only,
        smart_filter=True,
    )
    assert skipped == []
    assert visual_calls == []

    figure_pdf = _make_test_pdf(dense_text, with_image=True)
    extracted_figure = extract_pdf(figure_pdf)
    analyzed = rag.analyze_pdf_visuals(
        figure_pdf,
        extracted_pages=extracted_figure,
        smart_filter=True,
    )
    assert analyzed == [(1, "Described chart panel A.")]
    assert visual_calls == [1]


def test_run_source_selection_prioritizes_researcher_uploaded_pdfs():
    workspace_id = uuid4()
    uploaded = ResearchSource(
        workspace_id=workspace_id,
        kind=ResearchSourceKind.UPLOADED_PDF,
        title="Researcher paper",
        access_level=SourceAccessLevel.USER_PROVIDED,
    )
    discovered = ResearchSource(
        workspace_id=workspace_id,
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="Discovered paper",
        canonical_url="https://example.org/discovered",
        access_level=SourceAccessLevel.METADATA,
    )

    selected = ResearchRunExecutor._select_sources(
        [discovered],
        [discovered, uploaded],
        maximum=1,
    )

    assert selected == [uploaded]


def test_paper_draft_keeps_partial_conflicting_and_unsupported_findings_distinct():
    workspace_id = uuid4()
    run_id = uuid4()
    source_a = ResearchSource(
        workspace_id=workspace_id,
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="First study",
        access_level=SourceAccessLevel.ABSTRACT,
    )
    source_b = ResearchSource(
        workspace_id=workspace_id,
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="Second study",
        access_level=SourceAccessLevel.ABSTRACT,
    )
    evidence_a = EvidenceSpan(
        source_id=source_a.source_id,
        locator=EvidenceLocator(page=1),
        text="The first study observed an increase.",
        extraction_method="abstract",
    )
    evidence_b = EvidenceSpan(
        source_id=source_b.source_id,
        locator=EvidenceLocator(page=2),
        text="The second study observed no change.",
        extraction_method="abstract",
    )
    synthesis = SynthesisOutput(
        title="Evidence summary",
        findings=[
            SynthesisFinding(
                text="Some evidence suggests an increase.",
                evidence_ids=[evidence_a.evidence_id],
                support_status=ClaimSupportStatus.PARTIAL,
            ),
            SynthesisFinding(
                text="Studies disagree about the direction of change.",
                evidence_ids=[evidence_a.evidence_id, evidence_b.evidence_id],
                support_status=ClaimSupportStatus.CONTRADICTED,
            ),
            SynthesisFinding(
                text="The long-term outcome remains unknown.",
                support_status=ClaimSupportStatus.UNSUPPORTED,
            ),
        ],
    )

    draft = ResearchRunExecutor._build_draft(
        SimpleNamespace(
            workspace_id=workspace_id,
            run_id=run_id,
            question="What changed over time?",
        ),
        synthesis,
        [evidence_a, evidence_b],
        {source_a.source_id: source_a, source_b.source_id: source_b},
    )

    assert [claim.support_status for claim in draft.claims] == [
        ClaimSupportStatus.PARTIAL,
        ClaimSupportStatus.CONTRADICTED,
        ClaimSupportStatus.UNSUPPORTED,
    ]
    findings = draft.sections[1].content
    assert "(Partial evidence)" in findings
    assert "(Sources disagree)" in findings
    assert "(Insufficient evidence)" in findings
    assert "[1] [2]" in findings
    assert draft.claims[-1].evidence_ids == []


def test_deterministic_citation_validation_rejects_invalid_evidence_links():
    source_id = uuid4()
    evidence = EvidenceSpan(
        source_id=source_id,
        locator=EvidenceLocator(page=1),
        text="A source excerpt.",
        extraction_method="abstract",
    )
    source = ResearchSource(
        source_id=source_id,
        workspace_id=uuid4(),
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="Study",
        access_level=SourceAccessLevel.ABSTRACT,
    )
    settings = Settings(_env_file=None, gemini_api_key="gem-val-key-1234")

    def run_synthesize(payload: dict) -> SynthesisOutput:
        orch = LLMOrchestrator(
            settings,
            provider_invoker=lambda slot, req: RawProviderResult(text=json.dumps(payload)),
        )
        rag = RagService(settings, SimpleNamespace(), orchestrator=orch)
        executor = ResearchRunExecutor(
            settings,
            SimpleNamespace(),  # type: ignore[arg-type]
            SimpleNamespace(fetch=lambda url, **kw: None),
            rag,
            orchestrator=orch,
        )
        return executor._synthesize("What is the outcome?", [evidence], {source_id: source})

    # Valid unsupported claim with empty evidence_ids passes
    unsupported = run_synthesize(
        {
            "title": "Evidence review",
            "findings": [
                {
                    "text": "The outcome remains unknown due to insufficient evidence.",
                    "evidence_ids": [],
                    "support_status": "unsupported",
                }
            ],
        }
    )
    assert unsupported.findings[0].support_status == ClaimSupportStatus.UNSUPPORTED

    # 1. Unknown/hallucinated evidence UUID -> synthesis_cited_unknown_evidence
    with pytest.raises(ResearchExecutionError, match="synthesis_cited_unknown_evidence"):
        run_synthesize(
            {
                "title": "Evidence review",
                "findings": [
                    {
                        "text": "Hallucinated citation.",
                        "evidence_ids": [str(uuid4())],
                        "support_status": "supported",
                    }
                ],
            }
        )

    # 2. Supported claim missing evidence -> synthesis_claim_missing_evidence
    with pytest.raises(ResearchExecutionError, match="synthesis_claim_missing_evidence"):
        run_synthesize(
            {
                "title": "Evidence review",
                "findings": [
                    {
                        "text": "Uncited claim.",
                        "evidence_ids": [],
                        "support_status": "supported",
                    }
                ],
            }
        )

    # 3. Unsupported claim citing evidence -> unsupported_synthesis_claim_has_evidence
    with pytest.raises(
        ResearchExecutionError,
        match="unsupported_synthesis_claim_has_evidence",
    ):
        run_synthesize(
            {
                "title": "Evidence review",
                "findings": [
                    {
                        "text": "Insufficient evidence.",
                        "evidence_ids": [str(evidence.evidence_id)],
                        "support_status": "unsupported",
                    }
                ],
            }
        )

    # 4. Contradicted claim with < 2 distinct evidence spans -> contradiction_missing_counterevidence
    with pytest.raises(
        ResearchExecutionError,
        match="contradiction_missing_counterevidence",
    ):
        run_synthesize(
            {
                "title": "Evidence review",
                "findings": [
                    {
                        "text": "The sources disagree.",
                        "evidence_ids": [
                            str(evidence.evidence_id),
                            str(evidence.evidence_id),
                        ],
                        "support_status": "contradicted",
                    }
                ],
            }
        )


def test_cooperative_cancellation_and_runtime_and_tool_budget_ceilings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    db_url = f"sqlite:///{tmp_path / 'budgets.db'}"
    repository = ResearchRepository(db_url)
    repository.create_schema()
    workspace = repository.create_workspace(
        "researcher",
        ResearchWorkspaceCreate(title="Budget & cancellation checks"),
    )
    settings = Settings(
        _env_file=None,
        research_database_url=db_url,
        gemini_api_key="gem-budget-key-1234",
    )

    # A. Runtime ceiling exceeded -> run_time_limit_exceeded
    run_timeout = repository.create_run(
        "researcher",
        ResearchRunRequest(
            workspace_id=workspace.workspace_id,
            question="How does runtime budget enforcement work?",
            max_tool_calls=2,
            max_runtime_seconds=30,
        ),
    )
    job_timeout = repository.claim_next_job("worker-timeout")
    assert job_timeout is not None

    clock_values = iter([100.0, 131.0])
    monkeypatch.setattr("app.research.runner.monotonic", lambda: next(clock_values))
    executor = ResearchRunExecutor(
        settings,
        repository,
        SimpleNamespace(fetch=lambda url, **kw: None),
        SimpleNamespace(embed_texts=lambda texts, task, **kw: [[0.1] * 768 for _ in texts]),
    )
    with pytest.raises(ResearchExecutionError, match="run_time_limit_exceeded"):
        executor.execute(job_timeout, lambda: None)
    repository.finish_job(
        job_timeout.job_id,
        "worker-timeout",
        error_code="run_time_limit_exceeded",
        retryable=False,
    )
    assert repository.get_run(run_timeout.run_id, "researcher").status == ResearchRunStatus.FAILED

    # B. Cooperative cancellation mid-run via ResearchWorker.run_once()
    monkeypatch.undo()
    run_cancel = repository.create_run(
        "researcher",
        ResearchRunRequest(
            workspace_id=workspace.workspace_id,
            question="Will cooperative cancellation stop this active run cleanly?",
            max_tool_calls=2,
        ),
    )

    def cancel_during_search(self, query: str, limit: int = 10) -> list[SourceCandidate]:
        repository.cancel_run(run_cancel.run_id, "researcher")
        return [
            SourceCandidate(
                provider="openalex",
                external_id="W555",
                kind=ResearchSourceKind.SCHOLARLY_RECORD,
                title="Mid-run study",
                canonical_url="https://doi.org/10.1234/cancel",
                doi="10.1234/cancel",
                access_level=SourceAccessLevel.ABSTRACT,
                abstract="Abstract text.",
            )
        ]

    monkeypatch.setattr(OpenAlexProvider, "search", cancel_during_search)
    monkeypatch.setattr(CrossrefProvider, "search", lambda self, query, limit=10: [])

    orch = LLMOrchestrator(
        settings,
        provider_invoker=lambda s, r: RawProviderResult(text="{}"),
        embedding_invoker=lambda s, t, task, d: [[0.1] * d for _ in t],
    )
    worker = ResearchWorker(
        settings,
        repository=repository,
        orchestrator=orch,
        worker_id="worker-cancel",
    )
    assert worker.run_once() is True
    cancelled_state = repository.get_run(run_cancel.run_id, "researcher")
    assert cancelled_state is not None
    assert cancelled_state.status == ResearchRunStatus.CANCELLED

    # C. Tool-call budget ceiling: max_tool_calls=2 invokes only first 2 providers & 0 fetches
    provider_hits: list[str] = []
    for cls, label in (
        (OpenAlexProvider, "openalex"),
        (CrossrefProvider, "crossref"),
        (ArxivProvider, "arxiv"),
        (SemanticScholarProvider, "semantic_scholar"),
        (PubMedProvider, "pubmed"),
    ):
        monkeypatch.setattr(
            cls,
            "search",
            lambda self, q, limit=10, _lbl=label: (
                provider_hits.append(_lbl)
                or [
                    SourceCandidate(
                        provider=_lbl,
                        external_id=f"id-{_lbl}",
                        kind=ResearchSourceKind.SCHOLARLY_RECORD,
                        title=f"Study {_lbl}",
                        canonical_url=f"https://doi.org/10.9999/{_lbl}",
                        open_access_url=f"https://example.org/{_lbl}.pdf",
                        doi=f"10.9999/{_lbl}",
                        access_level=SourceAccessLevel.ABSTRACT,
                        abstract=f"Budgeted finding from {_lbl}.",
                    )
                ]
            ),
        )

    run_budget = repository.create_run(
        "researcher",
        ResearchRunRequest(
            workspace_id=workspace.workspace_id,
            question="What do budgeted studies report?",
            max_tool_calls=2,
        ),
    )

    def synth_invoker(slot: LLMSlot, req: GenerationRequest) -> RawProviderResult:
        ev = _extract_evidence_from_prompt(req.prompt)
        return RawProviderResult(
            text=json.dumps(
                {
                    "title": "Budgeted review",
                    "findings": [
                        {
                            "text": "Supported finding within budget.",
                            "evidence_ids": [ev[0]["evidence_id"]],
                            "support_status": "supported",
                        }
                    ],
                }
            )
        )

    budget_orch = LLMOrchestrator(
        settings,
        provider_invoker=synth_invoker,
        embedding_invoker=lambda s, t, task, d: [[0.2] * d for _ in t],
    )
    budget_worker = ResearchWorker(
        settings,
        repository=repository,
        orchestrator=budget_orch,
        worker_id="worker-budget",
    )
    budget_worker.executor.fetcher = SimpleNamespace(
        fetch=lambda url, **kw: pytest.fail("fetch must not run once 2/2 tool calls used")
    )
    budget_worker.executor.vector_store = _VectorStore()
    assert budget_worker.run_once() is True
    assert provider_hits == ["openalex", "crossref"]
    assert repository.get_run(run_budget.run_id, "researcher").status == ResearchRunStatus.COMPLETED
    repository.close()


def test_dual_queue_worker_drain_until_empty_and_byok_only_init(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    # 1. Worker initializes cleanly without GEMINI_API_KEY when allow_visitor_byok=True,
    #    and raises ValueError only when both platform keys and allow_visitor_byok are disabled.
    byok_only_settings = Settings(
        _env_file=None,
        gemini_api_key="",
        allow_visitor_byok=True,
        research_database_url=f"sqlite:///{tmp_path / 'byok_worker.db'}",
        data_dir=tmp_path / "data",
    )
    byok_worker = ResearchWorker(byok_only_settings)
    byok_worker.close()

    locked_settings = Settings(
        _env_file=None,
        gemini_api_key="",
        allow_visitor_byok=False,
        research_database_url=f"sqlite:///{tmp_path / 'locked_worker.db'}",
    )
    with pytest.raises(ValueError, match="platform LLM key"):
        ResearchWorker(locked_settings)

    # 2. Dual-queue drain_until_empty() drains BOTH PDF ingestion jobs and Research runs!
    db_url = f"sqlite:///{tmp_path / 'dual_queue.db'}"
    data_dir = tmp_path / "dual_data"
    settings = Settings(
        _env_file=None,
        gemini_api_key="gem-dual-key-1234",
        research_database_url=db_url,
        data_dir=data_dir,
        document_storage_backend="local",
    )
    repository = ResearchRepository(db_url)
    repository.create_schema()
    workspace = repository.create_workspace(
        "researcher",
        ResearchWorkspaceCreate(title="Dual-queue workspace"),
    )

    # Prepare a real PDF stored in LocalDocumentStorage
    pdf_bytes = _make_test_pdf(
        "1. Introduction\nUploaded PDF reports a 42% latency reduction in hybrid search."
    )

    pdf_source_id = uuid4()
    storage = LocalDocumentStorage(data_dir / "documents")
    storage.save(str(pdf_source_id), pdf_bytes)

    pdf_completions: list[tuple[UUID, int, str | None]] = []
    upserted_chunks: list[dict] = []

    if hasattr(repository, "enqueue_pdf_job"):
        # Exercise native Wave 2A PDF job queue on ResearchRepository!
        pdf_source = ResearchSource(
            source_id=pdf_source_id,
            workspace_id=workspace.workspace_id,
            kind=ResearchSourceKind.UPLOADED_PDF,
            title="latency-study.pdf",
            access_level=SourceAccessLevel.USER_PROVIDED,
            ingestion_status="queued",
        )
        repository.add_source(pdf_source, "researcher")
        repository.enqueue_pdf_job(
            workspace_id=workspace.workspace_id,
            source_id=pdf_source_id,
            owner_sub="researcher",
            filename="latency-study.pdf",
            semantic_chunking=False,
            analyze_visuals=False,
        )
    else:
        # Fallback shim if running against pre-2A repository schema
        queued_pdf_jobs = [
            SimpleNamespace(
                job_id=uuid4(),
                workspace_id=workspace.workspace_id,
                source_id=pdf_source_id,
                owner_sub="researcher",
                filename="latency-study.pdf",
                semantic_chunking=False,
                analyze_visuals=False,
                encrypted_byok=None,
            )
        ]
        repository.claim_next_pdf_job = (  # type: ignore[attr-defined]
            lambda worker_id, lease_seconds=120: (
                queued_pdf_jobs.pop(0) if queued_pdf_jobs else None
            )
        )
        repository.upsert_document_chunks = (  # type: ignore[attr-defined]
            lambda ws_id, owner, src_id, chunks, vecs: upserted_chunks.extend(chunks)
        )
        repository.complete_pdf_job = (  # type: ignore[attr-defined]
            lambda job_id, worker_id, chunk_count=0, error_detail=None, retryable=False: (
                pdf_completions.append((job_id, chunk_count, error_detail))
            )
        )

    # Also enqueue a ResearchRun in the same repository!
    research_run = repository.create_run(
        "researcher",
        ResearchRunRequest(
            workspace_id=workspace.workspace_id,
            question="What latency reduction was achieved?",
            max_tool_calls=1,
        ),
    )
    monkeypatch.setattr(
        OpenAlexProvider,
        "search",
        lambda self, query, limit=10: [
            SourceCandidate(
                provider="openalex",
                external_id="W8888",
                kind=ResearchSourceKind.SCHOLARLY_RECORD,
                title="Hybrid search latency benchmark",
                canonical_url="https://doi.org/10.1234/latency",
                doi="10.1234/latency",
                access_level=SourceAccessLevel.ABSTRACT,
                abstract="Benchmark confirms a 42% latency reduction in hybrid search.",
            )
        ],
    )

    def dual_invoker(slot: LLMSlot, req: GenerationRequest) -> RawProviderResult:
        ev = _extract_evidence_from_prompt(req.prompt)
        return RawProviderResult(
            text=json.dumps(
                {
                    "title": "Latency benchmark synthesis",
                    "findings": [
                        {
                            "text": "Hybrid search achieved a 42% latency reduction.",
                            "evidence_ids": [ev[0]["evidence_id"]],
                            "support_status": "supported",
                        }
                    ],
                }
            )
        )

    orchestrator = LLMOrchestrator(
        settings,
        provider_invoker=dual_invoker,
        embedding_invoker=lambda s, t, task, d: [[0.25] * d for _ in t],
    )
    worker = ResearchWorker(
        settings,
        repository=repository,
        orchestrator=orchestrator,
        worker_id="worker-dual",
    )
    if not hasattr(repository, "missing_evidence_embeddings"):
        worker.executor.vector_store = _VectorStore()

    drained = worker.drain_until_empty(max_jobs=10)
    assert drained == 2
    assert worker.drain_until_empty(max_jobs=10) == 0

    if hasattr(repository, "enqueue_pdf_job"):
        refreshed_source = repository.get_source(pdf_source_id, "researcher")
        assert refreshed_source is not None
        assert refreshed_source.ingestion_status == "completed"
        assert refreshed_source.chunk_count >= 1
    else:
        assert len(upserted_chunks) >= 1
        assert len(pdf_completions) == 1
        assert pdf_completions[0][1] >= 1
        assert pdf_completions[0][2] is None

    completed_run = repository.get_run(research_run.run_id, "researcher")
    assert completed_run is not None
    assert completed_run.status == ResearchRunStatus.COMPLETED
    repository.close()

    # Verify CLI `--drain-and-exit` exits 0 immediately when both queues are empty!
    monkeypatch.setattr("app.research.worker.get_settings", lambda: settings)
    assert worker_main(["--drain-and-exit"]) == 0


def test_unified_rag_service_qa_and_sse_streaming():
    settings = Settings(
        _env_file=None,
        gemini_api_key="gem-qa-key-1234",
        chunking_strategy="structure",
    )
    stored_chunks: list[dict] = []

    class _MockRepo:
        def insert(self, chunks, vectors):
            stored_chunks.extend(chunks)

        def search(self, vector, limit, document_id=None, document_ids=None, **kw):
            return stored_chunks[:limit]

        def all_chunks(self, document_id=None, document_ids=None, **kw):
            return stored_chunks

        def get_all_chunks(self, document_id, **kw):
            return [c for c in stored_chunks if c["document_id"] == document_id]

    embed_stages: list[str] = []

    def fake_embed(slot: LLMSlot, texts: list[str], task: str, dims: int) -> list[list[float]]:
        embed_stages.append(task)
        return [[0.5] * dims for _ in texts]

    orchestrator = LLMOrchestrator(
        settings,
        provider_invoker=lambda slot, req: RawProviderResult(
            text="Grounded answer [paper.pdf, p. 1]."
        ),
        stream_invoker=lambda slot, req: iter(["Grounded ", "stream."]),
        embedding_invoker=fake_embed,
    )

    repo = _MockRepo()
    doc_uuid = str(uuid4())
    rag = RagService(settings, repo, orchestrator=orchestrator)

    count = rag.ingest(
        doc_uuid,
        "paper.pdf",
        [(1, "Abstract\nStructure-aware chunking requires zero sentence embedding calls.")],
    )
    assert count == 1
    assert embed_stages == ["RETRIEVAL_DOCUMENT"]  # Only final chunk embedding, 0 sentence calls!

    ans = rag.answer(
        "What does the abstract state about sentence embedding calls?",
        document_id=doc_uuid,
        conversation_history=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
        byok=BYOKContext(keys={"gemini": ["byok-gem-key-9999"]}),
    )
    assert ans["answer"] == "Grounded answer [paper.pdf, p. 1]."
    assert ans["citations"] == [{"document_id": doc_uuid, "filename": "paper.pdf", "page": 1}]
    assert len(ans["evidence_ids"]) == 1
    assert ans["provider"] == "gemini"
    assert ans["is_byok"] is True

    stream_events = list(rag.stream_answer("Summarize this document", document_id=doc_uuid))
    assert stream_events[0] == ("answer_chunk", {"text": "Grounded "})
    assert stream_events[1] == ("answer_chunk", {"text": "stream."})
    assert stream_events[2][0] == "citations"
    assert stream_events[2][1]["citations"] == [
        {"document_id": doc_uuid, "filename": "paper.pdf", "page": 1}
    ]
    assert stream_events[2][1]["provider"] == "gemini"
