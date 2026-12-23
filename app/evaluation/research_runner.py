import argparse
import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from app.evaluation.metrics import citation_scores, mean_metrics, retrieval_scores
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


def evaluate(dataset: dict, cutoff: int) -> dict:
    repository = ResearchRepository("sqlite://")
    repository.create_schema()
    workspace = repository.create_workspace(
        OWNER_SUB,
        ResearchWorkspaceCreate(title="Offline research evaluation"),
    )
    source_ids = {}
    evidence_ids = {}
    page_by_evidence_key = {}
    try:
        for source_data in dataset["sources"]:
            source = ResearchSource(
                source_id=uuid5(NAMESPACE_URL, f"research-eval-source:{source_data['key']}"),
                workspace_id=workspace.workspace_id,
                kind=ResearchSourceKind(source_data["kind"]),
                title=source_data["title"],
                access_level=SourceAccessLevel(source_data["access_level"]),
            )
            repository.add_source(source, OWNER_SUB)
            source_ids[source_data["key"]] = source.source_id
            spans = []
            for evidence_data in source_data["evidence"]:
                span = EvidenceSpan(
                    evidence_id=uuid5(
                        NAMESPACE_URL,
                        f"research-eval-evidence:{evidence_data['key']}",
                    ),
                    source_id=source.source_id,
                    locator=EvidenceLocator(page=evidence_data["page"]),
                    text=evidence_data["text"],
                    extraction_method="offline_evaluation_fixture",
                )
                spans.append(span)
                evidence_ids[evidence_data["key"]] = span.evidence_id
                page_by_evidence_key[evidence_data["key"]] = (
                    source_data["key"],
                    evidence_data["page"],
                )
            repository.add_evidence(workspace.workspace_id, OWNER_SUB, spans)

        case_results = []
        for case in dataset["cases"]:
            retrieved = repository.search_evidence_lexically(
                workspace.workspace_id,
                OWNER_SUB,
                case["query"],
                limit=cutoff,
            )
            ranked_keys = [
                (evidence_key, 0)
                for span in retrieved
                for evidence_key, evidence_id in evidence_ids.items()
                if span.evidence_id == evidence_id
            ]
            relevant = {
                (evidence_key, 0): 3
                for evidence_key in case["relevant_evidence_keys"]
            }
            predicted_citations = [
                (str(source_ids[page_by_evidence_key[key][0]]), page_by_evidence_key[key][1])
                for key, _ in ranked_keys
            ]
            expected_citations = [
                (str(source_ids[item["source_key"]]), item["page"])
                for item in case["expected_citations"]
            ]
            case_results.append(
                {
                    "id": case["id"],
                    "retrieved_evidence_keys": [key for key, _ in ranked_keys],
                    "retrieval": retrieval_scores(ranked_keys, relevant, cutoff),
                    "citations": citation_scores(predicted_citations, expected_citations),
                }
            )
        return {
            "schema_version": 1,
            "mode": "offline-research-retrieval",
            "dataset": dataset.get("description", "research retrieval fixture"),
            "cutoff": cutoff,
            "aggregate": mean_metrics(case_results),
            "cases": case_results,
            "scope_note": (
                "Measures SQL lexical evidence retrieval and page-citation coverage only. "
                "It does not score generated claim support, contradiction handling, or "
                "abstention; those require curated human judgments."
            ),
        }
    finally:
        repository.close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run deterministic offline evaluation of research evidence retrieval."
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
