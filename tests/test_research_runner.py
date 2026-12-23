import json
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from app.core.config import Settings
from app.research.connectors import OpenAlexProvider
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


class _VectorStore:
    def __init__(self):
        self.indexed_ids = set()

    def missing_evidence_ids(self, evidence_ids):
        return set(evidence_ids) - self.indexed_ids

    def upsert_evidence(self, workspace_id, spans, vectors):
        self.indexed_ids.update(span["id"] for span in spans)

    def search(self, workspace_id, vector, limit):
        return [UUID(evidence_id) for evidence_id in list(self.indexed_ids)[:limit]]


class _Rag:
    def __init__(self):
        self.client = SimpleNamespace(
            models=SimpleNamespace(generate_content=self._generate_content),
        )

    @staticmethod
    def embed_texts(texts, task, stage=None):
        return [[1.0] for _ in texts]

    @staticmethod
    def _generate_content(*, model, contents, config):
        evidence_json = contents.split("Evidence (JSON):\n", 1)[1].split(
            "\n\nWrite a concise",
            1,
        )[0]
        evidence = json.loads(evidence_json)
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
    monkeypatch,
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
    monkeypatch.setattr(OpenAlexProvider, "search", lambda self, query, limit=10: [candidate])
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-key",
        research_database_url=f"sqlite:///{tmp_path / 'runner.db'}",
    )
    executor = ResearchRunExecutor(
        settings,
        repository,
        _VectorStore(),
        SimpleNamespace(fetch=lambda url: pytest.fail("abstract evidence should avoid a fetch")),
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


def test_synthesis_requires_citations_for_supported_claims_and_counterevidence_for_conflicts():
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

    class _ResponseClient:
        def __init__(self, payload):
            self.payload = payload
            self.models = SimpleNamespace(generate_content=self.generate_content)

        def generate_content(self, **kwargs):
            return SimpleNamespace(text=json.dumps(self.payload))

    def executor_for(payload):
        executor = object.__new__(ResearchRunExecutor)
        executor.settings = SimpleNamespace(gemini_generation_model="test-model")
        executor.rag = SimpleNamespace(
            client=_ResponseClient(payload),
        )
        return executor

    unsupported = executor_for(
        {
            "title": "Evidence review",
            "findings": [
                {
                    "text": "The outcome remains unknown.",
                    "evidence_ids": [],
                    "support_status": "unsupported",
                }
            ],
        }
    )._synthesize("What is the outcome?", [evidence], {source_id: source})
    assert unsupported.findings[0].support_status == ClaimSupportStatus.UNSUPPORTED

    conflicting = executor_for(
        {
            "title": "Evidence review",
            "findings": [
                {
                    "text": "The sources disagree.",
                    "evidence_ids": [str(evidence.evidence_id)],
                    "support_status": "contradicted",
                }
            ],
        }
    )
    with pytest.raises(ResearchExecutionError, match="contradiction_missing_counterevidence"):
        conflicting._synthesize("What is the outcome?", [evidence], {source_id: source})
