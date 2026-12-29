# RAG & Research Retrieval Evaluation Guide

SYNQRA Scholar ships two deterministic, network-free evaluation harnesses that run automatically in GitHub Actions CI (`backend-checks`), alongside an opt-in live evaluation mode for end-to-end provider testing:

1. **Hybrid RAG Evaluator (`python -m app.evaluation`):** Evaluates dense + lexical Reciprocal Rank Fusion (`app/services/retrieval.py`) and page-citation accuracy against `evaluation/golden_dataset.json` and compares results to `evaluation/baseline.json`.
2. **Research Evidence Retrieval Evaluator (`python -m app.evaluation.research_runner`):** Evaluates owner-scoped SQL lexical evidence search (`ResearchRepository.search_evidence_lexically`) and source/page citation coverage against `evaluation/research_golden_dataset.json`.

---

## 1. Offline CI Benchmarks (Zero Network / Zero Cost)

Install development dependencies (`python -m pip install -e ".[dev]"`), then run both offline benchmarks locally:

```bash
# 1. Hybrid RAG retrieval + citation regression check against checked-in baseline
python -m app.evaluation \
  --mode offline \
  --output eval-results/ci.json \
  --compare evaluation/baseline.json

# 2. Research workspace SQL lexical retrieval + citation benchmark
python -m app.evaluation.research_runner \
  --dataset evaluation/research_golden_dataset.json \
  --output eval-results/research-ci.json
```

Both commands execute in under two seconds, require zero cloud credentials or external databases, and write structured JSON reports to `eval-results/` (gitignored).

### Sweep Retrieval Hyperparameters Offline

Compare candidate pool sizes, `top-k` cutoffs, and RRF constants (`rrf_k`):

```bash
python -m app.evaluation \
  --mode offline \
  --candidates 20 \
  --top-k 5 \
  --rrf-k 60 \
  --output eval-results/experiment.json \
  --compare evaluation/baseline.json
```

> **Baseline compatibility rule:** `--compare` verifies that `schema_version`, `mode`, `dataset`, and `cutoff` (`--top-k`) match between the baseline and current run before computing metric deltas, while allowing `--candidates` and `--rrf-k` to vary intentionally during tuning experiments.

---

## 2. Live End-to-End Evaluation (Opt-In)

While offline mode uses deterministic fixture vectors to verify retrieval and fusion logic without spending API quota, `--mode live` exercises real embedding (`gemini-embedding-001`), chunking (`structure`, `semantic`, or `fixed`), unified database indexing, answer generation, and optional LLM-as-judge scoring:

```bash
# Standard live run (requires GEMINI_API_KEYS or GEMINI_API_KEY in .env)
python -m app.evaluation --mode live --output eval-results/live.json

# Live run with 1-5 faithfulness & relevance LLM judge scoring
python -m app.evaluation --mode live --judge --output eval-results/live-judged.json
```

Live runs isolate synthetic evaluation fixtures in an ephemeral evaluation workspace/database scope and clean up temporary state automatically upon completion without touching user workspaces. Live reports record model configuration and stage latencies (`fixture_ingestion`, `retrieval`, `generation`) while omitting API keys and database URLs.

---

## 3. Metrics Reference

### 3.1 Retrieval Quality (`app/evaluation/metrics.py`)

Ground truth is annotated at the `(document_id, page)` or `evidence_key` level with graded relevance $r \in \{0, 1, 2, 3\}$ so chunking changes can be compared fairly even when chunk boundaries shift:

- **Hit Rate@K:** Fraction of evaluation queries where at least one relevant item ($r > 0$) appears in the top $K$.
- **Recall@K:** Ratio of relevant items retrieved in the top $K$ to all relevant items annotated for the query.
- **MRR@K (Mean Reciprocal Rank):** Mean of $1 / \text{rank}_1$ for the highest-ranked relevant item within cutoff $K$.
- **nDCG@K (Normalized Discounted Cumulative Gain):** Graded ranking metric rewarding placing $r = 3$ evidence ahead of $r = 1$ evidence:
  $$\text{DCG}@K = \sum_{i=1}^{K} \frac{2^{r_i} - 1}{\log_2(i + 1)}, \qquad \text{nDCG}@K = \frac{\text{DCG}@K}{\text{IDCG}@K}$$

### 3.2 Hybrid Ranking Mechanics (`app/services/retrieval.py`)

`hybrid_search()` fuses the top `candidates` dense results and top `candidates` lexical results using Reciprocal Rank Fusion:

$$\text{RRF}(d) = \sum_{m \in \{\text{dense}, \text{lexical}\}} \frac{1}{\text{rrf\_k} + \text{rank}_m(d)}$$

Candidates are ordered by:

1. **Primary:** RRF score (`rrf_k = 60` default), rewarding passages surfaced by both semantic and lexical signals.
2. **Secondary tie-breaker:** Normalized BM25 lexical score (`0.0..1.0`), breaking equal-rank RRF ties in favor of exact terminology matches.
3. **Tertiary tie-breaker:** Dense semantic rank, followed by deterministic first-seen order.

### 3.3 Grounding, Citations & Answer Quality

- **Citation Precision / Recall / F1:** Compares deduplicated `(document_id, page)` pairs emitted by `citations_for()` against curated `expected_citations`.
- **Answer Token Precision / Recall / F1 (Live Mode):** Normalized word-level overlap against `reference_answer`—a fast lexical sanity signal rather than a semantic equivalence proof.
- **LLM Judge Faithfulness & Relevance (Live `--judge` Mode):** Temperature-`0` structured JSON evaluation (`1..5` integer scale) treating retrieved excerpts strictly as untrusted data.

---

## 4. Checked-In Golden Datasets & Baselines

### 4.1 RAG Golden Dataset (`evaluation/golden_dataset.json`)

Contains synthetic, non-proprietary fixtures testing single-document fact lookup, numerical extraction, safety thresholds, and cross-document boundary isolation (for example, `aurora_forge_operations.pdf` and `northstar_clinic_guide.pdf`).

Checked-in `evaluation/baseline.json` (`cutoff = 5`, `candidates = 20`, `rrf_k = 60`):

| Metric | Baseline | Notes |
| :--- | ---: | :--- |
| **Hit Rate@5** | `1.000` | Every case surfaces relevant evidence in top 5 |
| **Recall@5** | `1.000` | 100% relevant-page recall across fixture cases |
| **MRR@5** | `0.917` | Primary supporting page ranked `#1` on almost all queries |
| **nDCG@5** | `0.938` | High graded ranking fidelity |
| **Citation Recall** | `1.000` | Expected source pages are always cited |
| **Citation Precision / F1** | `0.367` / `0.528` | Conservative because `top_k = 5` retrieves neighbor pages alongside single-page gold labels |

### 4.2 Research Golden Dataset (`evaluation/research_golden_dataset.json`)

Exercises multi-source workspace isolation (`scholarly_record` abstracts + `uploaded_pdf` field protocols) across invented coastal-marsh carbon, soil-core replication, and urban-pollinator cases, achieving `1.000` Hit Rate, Recall, MRR, nDCG, and Citation Recall in CI.

---

## 5. Adding New Adversarial & Regression Cases

When extending [`evaluation/golden_dataset.json`](https://github.com/nithishkumar2022020/RAG_BACKEND/blob/main/evaluation/golden_dataset.json) or [`evaluation/research_golden_dataset.json`](https://github.com/nithishkumar2022020/RAG_BACKEND/blob/main/evaluation/research_golden_dataset.json):

- Use **invented, non-confidential content only**—never commit copyrighted PDFs, user uploads, or credentials.
- Include direct keyword lookups, semantic paraphrases, multi-document distractors, and abstention/boundary cases.
- Verify evaluator unit tests before updating any baseline:
  ```bash
  .venv/bin/pytest tests/test_evaluation.py tests/test_retrieval.py
  ```
