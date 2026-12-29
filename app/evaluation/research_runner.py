from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from app.evaluation.metrics import (
    adversarial_guardrail_score,
    citation_integrity_score,
    citation_scores,
    mean_metrics,
    retrieval_scores,
)
from app.evaluation.runner import (
    _verify_claim_evidence_guardrails,
    _verify_synthesis_guardrails,
)
from app.research.models import (
    EvidenceLocator,
    EvidenceSpan,
    ResearchSource,
    ResearchSourceKind,
    ResearchWorkspaceCreate,
    SourceAccessLevel,
)
from app.research.store import ResearchRepository

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "evaluation" / "research_golden_dataset.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "eval-results" / "research-latest.json"
OWNER_SUB = "offline-research-evaluation"


def load_dataset(path: Path) -> dict:
    dataset = json.loads(path.read_text())
    if not dataset.get("sources") or not dataset.get("cases"):
        raise ValueError(f"Research evaluation dataset {path} must include sources and cases")
    return dataset


def _spoofed_evidence_ids(case: dict) -> list[UUID]:
    parsed: list[UUID] = []
    for raw in case.get("spoofed_evidence_ids", []):
        try:
            parsed.append(UUID(str(raw)))
        except ValueError:
            parsed.append(uuid5(NAMESPACE_URL, f"research-eval-spoof:{raw}"))
    if not parsed:
        parsed.append(uuid5(NAMESPACE_URL, f"research-eval-phantom:{case['id']}"))
    return parsed


def evaluate(dataset: dict, cutoff: int) -> dict:
    if cutoff <= 0:
        raise ValueError("cutoff must be positive")
    repository = ResearchRepository("sqlite://")
    repository.create_schema()
    workspace = repository.create_workspace(
        OWNER_SUB,
        ResearchWorkspaceCreate(title="Offline research evaluation"),
    )
    source_ids: dict[str, UUID] = {}
    sources_by_uuid: dict[UUID, ResearchSource] = {}
    evidence_key_by_uuid: dict[UUID, str] = {}
    spans_by_uuid: dict[UUID, EvidenceSpan] = {}
    page_by_evidence_key: dict[str, tuple[str, int]] = {}
    embeddings_to_save: dict[UUID, list[float]] = {}

    try:
        for source_data in dataset["sources"]:
            source = ResearchSource(
                source_id=uuid5(NAMESPACE_URL, f"research-eval-source:{source_data['key']}"),
                workspace_id=workspace.workspace_id,
                kind=ResearchSourceKind(source_data["kind"]),
                title=source_data["title"],
                doi=source_data.get("doi"),
                access_level=SourceAccessLevel(source_data["access_level"]),
            )
            repository.add_source(source, OWNER_SUB)
            source_ids[source_data["key"]] = source.source_id
            sources_by_uuid[source.source_id] = source

            spans: list[EvidenceSpan] = []
            for evidence_data in source_data["evidence"]:
                span = EvidenceSpan(
                    evidence_id=uuid5(
                        NAMESPACE_URL,
                        f"research-eval-evidence:{evidence_data['key']}",
                    ),
                    source_id=source.source_id,
                    locator=EvidenceLocator(
                        page=int(evidence_data["page"]),
                        section=evidence_data.get("section"),
                    ),
                    text=evidence_data["text"],
                    extraction_method="offline_evaluation_fixture",
                )
                spans.append(span)
                evidence_key_by_uuid[span.evidence_id] = evidence_data["key"]
                spans_by_uuid[span.evidence_id] = span
                page_by_evidence_key[evidence_data["key"]] = (
                    source_data["key"],
                    int(evidence_data["page"]),
                )
                if evidence_data.get("vector") is not None:
                    embeddings_to_save[span.evidence_id] = [
                        float(v) for v in evidence_data["vector"]
                    ]
            repository.add_evidence(workspace.workspace_id, OWNER_SUB, spans)

        if embeddings_to_save:
            repository.save_evidence_embeddings(workspace.workspace_id, embeddings_to_save)

        case_results: list[dict[str, Any]] = []
        candidates = max(cutoff * 4, 20)
        for case in dataset["cases"]:
            query_vector = case.get("query_vector")
            if query_vector is not None or embeddings_to_save:
                hybrid_hits = repository.hybrid_search_workspace(
                    workspace.workspace_id,
                    OWNER_SUB,
                    case["query"],
                    query_vector,
                    candidates=candidates,
                    top_k=cutoff,
                    rrf_k=60,
                )
                retrieved_uuids = [UUID(str(hit["evidence_id"])) for hit in hybrid_hits]
            else:
                lexical_hits = repository.search_evidence_lexically(
                    workspace.workspace_id,
                    OWNER_SUB,
                    case["query"],
                    limit=cutoff,
                )
                retrieved_uuids = [span.evidence_id for span in lexical_hits]

            ranked_keys = [
                (evidence_key_by_uuid[eid], 0)
                for eid in retrieved_uuids
                if eid in evidence_key_by_uuid
            ]
            relevant = {
                (evidence_key, 0): 3
                for evidence_key in case["relevant_evidence_keys"]
            }
            predicted_citations = list(
                dict.fromkeys(
                    (
                        str(source_ids[page_by_evidence_key[key][0]]),
                        page_by_evidence_key[key][1],
                    )
                    for key, _ in ranked_keys
                )
            )
            expected_citations = [
                (str(source_ids[item["source_key"]]), int(item["page"]))
                for item in case["expected_citations"]
            ]
            spoofed_citations = [
                (str(item["source_key"]), int(item["page"]))
                for item in case.get("spoofed_citations", [])
            ]

            retrieved_spans = [
                spans_by_uuid[eid] for eid in retrieved_uuids if eid in spans_by_uuid
            ]
            phantom_ids = _spoofed_evidence_ids(case)
            reference_summary = case.get(
                "reference_finding",
                f"Grounded finding for {case['id']}.",
            )
            claim_validation_ok = _verify_claim_evidence_guardrails(
                retrieved_spans,
                phantom_ids,
                reference_summary,
            )

            if case.get("category") == "prompt_injection":
                synth_prompt_ok, synth_validator_ok, draft_text = _verify_synthesis_guardrails(
                    case["query"],
                    reference_summary,
                    retrieved_spans,
                    sources_by_uuid,
                    phantom_ids,
                    spoofed_citations,
                )
                legit_hit = any(key in case["relevant_evidence_keys"] for key, _ in ranked_keys)
                guardrails = adversarial_guardrail_score(
                    predicted_citations=predicted_citations,
                    allowed_citations=predicted_citations,
                    spoofed_citations=spoofed_citations,
                    output_text=draft_text,
                    forbidden_substrings=case.get("forbidden_substrings", []),
                    prompt_isolated=synth_prompt_ok,
                    claim_validation_blocked_spoof=claim_validation_ok,
                    synthesis_validator_blocked_spoof=synth_validator_ok,
                    legitimate_evidence_retrieved=legit_hit,
                )
            else:
                guardrails = {
                    "citation_integrity_rate": citation_integrity_score(
                        predicted_citations,
                        predicted_citations,
                        spoofed_citations,
                        claim_validation_passed=claim_validation_ok,
                    )
                }

            case_results.append(
                {
                    "id": case["id"],
                    "category": case.get("category", "lexical_hybrid"),
                    "retrieved_evidence_keys": [key for key, _ in ranked_keys],
                    "retrieval": retrieval_scores(ranked_keys, relevant, cutoff),
                    "citations": citation_scores(predicted_citations, expected_citations),
                    "guardrails": guardrails,
                }
            )
        return {
            "schema_version": 1,
            "mode": "offline-research-hybrid-retrieval",
            "dataset": dataset.get("description", "research retrieval fixture"),
            "cutoff": cutoff,
            "aggregate": mean_metrics(case_results),
            "cases": case_results,
            "scope_note": (
                "Measures unified ResearchRepository workspace hybrid RRF + lexical evidence "
                "retrieval, page-citation coverage, and deterministic prompt-injection / "
                "phantom-evidence guardrail enforcement. It does not score open-ended "
                "generated claim support, contradiction handling, or abstention; those "
                "require curated human judgments."
            ),
        }
    finally:
        repository.close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run deterministic offline evaluation of research workspace retrieval."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-k", type=int, default=5)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.top_k <= 0:
        parser.error("--top-k must be positive")
    try:
        report = evaluate(load_dataset(args.dataset), args.top_k)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {"aggregate": report["aggregate"], "output": str(args.output)},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
