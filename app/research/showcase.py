from __future__ import annotations

import math
from collections import Counter
from datetime import UTC, date, datetime
from typing import Any
from uuid import UUID

from app.research.api_models import ResearchRunEvent, ResearchRunResponse, WorkspaceResponse
from app.research.models import (
    ClaimSupportStatus,
    DraftReviewStatus,
    EvidenceLocator,
    EvidenceModality,
    EvidenceSpan,
    PaperOutputFormat,
    PaperSection,
    ResearchAuthor,
    ResearchClaim,
    ResearchPaperDraft,
    ResearchRun,
    ResearchRunStatus,
    ResearchSource,
    ResearchSourceKind,
    ResearchWorkspace,
    SourceAccessLevel,
)
from app.research.rendering import render_paper_draft
from app.services.retrieval import extract_search_terms, hybrid_search, tokenize

SHOWCASE_WORKSPACE_ID = UUID("10000000-0000-4000-8000-000000000001")
SHOWCASE_RUN_ID = UUID("10000000-0000-4000-8000-000000000002")
SHOWCASE_DRAFT_ID = UUID("10000000-0000-4000-8000-000000000003")

SOURCE_LEWIS_ID = UUID("20000000-0000-4000-8000-000000000001")
SOURCE_ASAI_ID = UUID("20000000-0000-4000-8000-000000000002")
SOURCE_LIU_ID = UUID("20000000-0000-4000-8000-000000000003")
SOURCE_YAN_ID = UUID("20000000-0000-4000-8000-000000000004")

EVIDENCE_IDS = tuple(
    UUID(f"30000000-0000-4000-8000-{index:012d}") for index in range(1, 11)
)
CLAIM_IDS = tuple(
    UUID(f"40000000-0000-4000-8000-{index:012d}") for index in range(1, 7)
)

_SHOWCASE_BASE_TIME = datetime(2026, 1, 15, 14, 0, 0, tzinfo=UTC)

SHOWCASE_WORKSPACE = ResearchWorkspace(
    workspace_id=SHOWCASE_WORKSPACE_ID,
    owner_sub="public-showcase",
    title="Retrieval-Augmented Generation & Citation Faithfulness",
    description=(
        "Zero-token interactive SYNQRA Scholar showcase analyzing foundational RAG, "
        "Self-RAG critique tokens, long-context position bias (Lost in the Middle), "
        "and Corrective RAG (CRAG) evaluator architectures."
    ),
    is_default_library=False,
    created_at=_SHOWCASE_BASE_TIME,
)

SHOWCASE_SOURCES: list[ResearchSource] = [
    ResearchSource(
        source_id=SOURCE_LEWIS_ID,
        workspace_id=SHOWCASE_WORKSPACE_ID,
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        canonical_url="https://arxiv.org/abs/2005.11401",
        open_access_url="https://arxiv.org/pdf/2005.11401",
        doi="10.48550/arxiv.2005.11401",
        provider="openalex",
        external_id="W3035557042",
        authors=[
            ResearchAuthor(name="Patrick Lewis"),
            ResearchAuthor(name="Ethan Perez"),
            ResearchAuthor(name="Aleksandra Piktus"),
            ResearchAuthor(name="Fabio Petroni"),
            ResearchAuthor(name="Vladimir Karpukhin"),
            ResearchAuthor(name="Sebastian Riedel"),
            ResearchAuthor(name="Douwe Kiela"),
        ],
        publisher="Advances in Neural Information Processing Systems (NeurIPS)",
        published_at=date(2020, 5, 22),
        retrieved_at=_SHOWCASE_BASE_TIME,
        access_level=SourceAccessLevel.FULL_TEXT,
        license="CC-BY-4.0",
        ingestion_status="completed",
        chunk_count=3,
    ),
    ResearchSource(
        source_id=SOURCE_ASAI_ID,
        workspace_id=SHOWCASE_WORKSPACE_ID,
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
        canonical_url="https://arxiv.org/abs/2310.11511",
        open_access_url="https://arxiv.org/pdf/2310.11511",
        doi="10.48550/arxiv.2310.11511",
        provider="semantic_scholar",
        external_id="df5b0d2c0b7a8c92e711f07b6e989a2c4f679210",
        authors=[
            ResearchAuthor(name="Akari Asai"),
            ResearchAuthor(name="Zeqiu Wu"),
            ResearchAuthor(name="Yizhong Wang"),
            ResearchAuthor(name="Avirup Sil"),
            ResearchAuthor(name="Hannaneh Hajishirzi"),
        ],
        publisher="International Conference on Learning Representations (ICLR)",
        published_at=date(2023, 10, 17),
        retrieved_at=_SHOWCASE_BASE_TIME,
        access_level=SourceAccessLevel.FULL_TEXT,
        license="CC-BY-4.0",
        ingestion_status="completed",
        chunk_count=3,
    ),
    ResearchSource(
        source_id=SOURCE_LIU_ID,
        workspace_id=SHOWCASE_WORKSPACE_ID,
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="Lost in the Middle: How Language Models Use Long Contexts",
        canonical_url="https://doi.org/10.1162/tacl_a_00638",
        open_access_url="https://arxiv.org/pdf/2307.03172",
        doi="10.1162/tacl_a_00638",
        provider="crossref",
        external_id="10.1162/tacl_a_00638",
        authors=[
            ResearchAuthor(name="Nelson F. Liu"),
            ResearchAuthor(name="Kevin Lin"),
            ResearchAuthor(name="John Hewitt"),
            ResearchAuthor(name="Ashwin Paranjape"),
            ResearchAuthor(name="Michele Bevilacqua"),
            ResearchAuthor(name="Fabio Petroni"),
            ResearchAuthor(name="Percy Liang"),
        ],
        publisher="Transactions of the Association for Computational Linguistics (TACL)",
        published_at=date(2024, 2, 23),
        retrieved_at=_SHOWCASE_BASE_TIME,
        access_level=SourceAccessLevel.FULL_TEXT,
        license="CC-BY-4.0",
        ingestion_status="completed",
        chunk_count=2,
    ),
    ResearchSource(
        source_id=SOURCE_YAN_ID,
        workspace_id=SHOWCASE_WORKSPACE_ID,
        kind=ResearchSourceKind.SCHOLARLY_RECORD,
        title="Corrective Retrieval Augmented Generation",
        canonical_url="https://arxiv.org/abs/2401.15884",
        open_access_url="https://arxiv.org/pdf/2401.15884",
        doi="10.48550/arxiv.2401.15884",
        provider="arxiv",
        external_id="2401.15884",
        authors=[
            ResearchAuthor(name="Shi-Qi Yan"),
            ResearchAuthor(name="Jia-Chen Gu"),
            ResearchAuthor(name="Yun Zhu"),
            ResearchAuthor(name="Zhen-Hua Ling"),
        ],
        publisher="arXiv",
        published_at=date(2024, 1, 29),
        retrieved_at=_SHOWCASE_BASE_TIME,
        access_level=SourceAccessLevel.FULL_TEXT,
        license="CC-BY-4.0",
        ingestion_status="completed",
        chunk_count=2,
    ),
]

SHOWCASE_EVIDENCE_SPANS: list[EvidenceSpan] = [
    EvidenceSpan(
        evidence_id=EVIDENCE_IDS[0],
        source_id=SOURCE_LEWIS_ID,
        locator=EvidenceLocator(
            page=2,
            section="2 Methods: RAG-Sequence and RAG-Token",
            start_offset=120,
            end_offset=645,
        ),
        modality=EvidenceModality.TEXT,
        text=(
            "RAG combines a pre-trained parametric seq2seq generator (BART-large) with a "
            "non-parametric dense vector index of Wikipedia accessed via Dense Passage "
            "Retrieval (DPR). RAG-Sequence conditions the entire generated output on the "
            "same retrieved top-K latent documents, whereas RAG-Token allows the generator "
            "to marginalize over different retrieved documents per target token."
        ),
        extraction_method="pypdf_text",
        confidence=0.98,
    ),
    EvidenceSpan(
        evidence_id=EVIDENCE_IDS[1],
        source_id=SOURCE_LEWIS_ID,
        locator=EvidenceLocator(
            page=5,
            section="4.1 Open-Domain Question Answering (Table 1)",
            start_offset=80,
            end_offset=590,
        ),
        modality=EvidenceModality.TABLE,
        text=(
            "On Natural Questions and TriviaQA, RAG-Sequence establishes state-of-the-art "
            "open-domain exact match scores of 44.5 EM and 56.8/68.0 EM, outperforming "
            "closed-book T5-11B (36.6 EM) with over 17x fewer trainable parameters while "
            "enabling hot-swappable knowledge updates by replacing the non-parametric "
            "document index without model retraining."
        ),
        extraction_method="pypdf_table",
        confidence=0.97,
    ),
    EvidenceSpan(
        evidence_id=EVIDENCE_IDS[2],
        source_id=SOURCE_LEWIS_ID,
        locator=EvidenceLocator(
            page=7,
            section="4.2 Abstractive Generation & Fact Verification",
            start_offset=210,
            end_offset=715,
        ),
        modality=EvidenceModality.TEXT,
        text=(
            "Human evaluators rated RAG Jeopardy generations as more factual than standalone "
            "BART in 42.7% of cases versus only 7.1% for BART, confirming a substantial "
            "reduction in extrinsic hallucination. On FEVER 3-way claim verification, RAG "
            "reaches within 4.3% of complex domain-specific pipeline systems without "
            "requiring gold retrieval supervision."
        ),
        extraction_method="pypdf_text",
        confidence=0.96,
    ),
    EvidenceSpan(
        evidence_id=EVIDENCE_IDS[3],
        source_id=SOURCE_ASAI_ID,
        locator=EvidenceLocator(
            page=3,
            section="3 Self-RAG: Adaptive Retrieval & Critique Tokens",
            start_offset=140,
            end_offset=690,
        ),
        modality=EvidenceModality.TEXT,
        text=(
            "Self-RAG trains a single arbitrary language model to adaptively trigger "
            "on-demand retrieval and critique its own generations using four structured "
            "reflection tokens: Retrieve (whether external passages are needed), ISREL "
            "(passage relevance), ISSUP (whether claims are fully or partially supported "
            "by cited evidence), and ISUSE (overall response utility)."
        ),
        extraction_method="pypdf_text",
        confidence=0.98,
    ),
    EvidenceSpan(
        evidence_id=EVIDENCE_IDS[4],
        source_id=SOURCE_ASAI_ID,
        locator=EvidenceLocator(
            page=6,
            section="5.1 Main Results: Factuality & Citation Precision (Table 2)",
            start_offset=95,
            end_offset=660,
        ),
        modality=EvidenceModality.TABLE,
        text=(
            "Across PopQA, Biography FactScore, PubHealth, and ASQA long-form cited QA, "
            "Self-RAG (7B and 13B) substantially outperforms standard retrieval-augmented "
            "Llama2-chat and ChatGPT. Segment-level beam search weighted by ISSUP and ISREL "
            "critique probabilities boosts ASQA citation precision to 67.8% and citation "
            "recall to 71.3%, outperforming fixed-k RAG by more than 15 percentage points."
        ),
        extraction_method="pypdf_table",
        confidence=0.97,
    ),
    EvidenceSpan(
        evidence_id=EVIDENCE_IDS[5],
        source_id=SOURCE_ASAI_ID,
        locator=EvidenceLocator(
            page=9,
            section="6 Ablation Study & Inference Trade-offs",
            start_offset=310,
            end_offset=815,
        ),
        modality=EvidenceModality.TEXT,
        text=(
            "Ablating the ISSUP support-verification token causes the steepest drop in "
            "Biography FactScore and citation precision. However, parallel segment-level "
            "candidate decoding across K retrieved passages introduces multi-pass latency "
            "overhead, and self-reflection remains sensitive when all retrieved passages "
            "share correlated factual errors."
        ),
        extraction_method="pypdf_text",
        confidence=0.94,
    ),
    EvidenceSpan(
        evidence_id=EVIDENCE_IDS[6],
        source_id=SOURCE_LIU_ID,
        locator=EvidenceLocator(
            page=4,
            section="3 Multi-Document Question Answering: Position Bias",
            start_offset=105,
            end_offset=680,
        ),
        modality=EvidenceModality.FIGURE,
        text=(
            "When language models answer questions over 20 retrieved documents where only "
            "one contains the gold answer, accuracy follows a pronounced U-shaped curve: "
            "models perform best when relevant evidence appears at the very beginning "
            "(primacy) or very end (recency) of the prompt, but accuracy drops by more "
            "than 20 percentage points when the supporting passage is placed in the middle."
        ),
        extraction_method="pypdfium2_figure",
        confidence=0.99,
    ),
    EvidenceSpan(
        evidence_id=EVIDENCE_IDS[7],
        source_id=SOURCE_LIU_ID,
        locator=EvidenceLocator(
            page=8,
            section="5 Context Window Scaling vs Retrieval Precision",
            start_offset=190,
            end_offset=730,
        ),
        modality=EvidenceModality.TEXT,
        text=(
            "Extended-context models (16K–32K+ tokens) exhibit the same U-shaped middle "
            "degradation as shorter-context counterparts. Indiscriminately increasing top-k "
            "retrieved chunks saturates context with distractors and can depress multi-document "
            "QA accuracy below closed-book performance; high-precision hybrid reranking to a "
            "compact top-k window (5–10 spans) mitigates middle-context loss."
        ),
        extraction_method="pypdf_text",
        confidence=0.97,
    ),
    EvidenceSpan(
        evidence_id=EVIDENCE_IDS[8],
        source_id=SOURCE_YAN_ID,
        locator=EvidenceLocator(
            page=3,
            section="3.2 Lightweight Retrieval Evaluator & Action Triggers",
            start_offset=160,
            end_offset=705,
        ),
        modality=EvidenceModality.TEXT,
        text=(
            "Corrective RAG (CRAG) interposes a lightweight fine-tuned T5-large retrieval "
            "evaluator (0.77B parameters) prior to generation to score query-document "
            "relevance and trigger three discrete corrective actions: Correct (decompose-then-"
            "recompose internal knowledge strips), Incorrect (discard noisy local chunks and "
            "execute rewritten web search), and Ambiguous (fuse both internal and external evidence)."
        ),
        extraction_method="pypdf_text",
        confidence=0.98,
    ),
    EvidenceSpan(
        evidence_id=EVIDENCE_IDS[9],
        source_id=SOURCE_YAN_ID,
        locator=EvidenceLocator(
            page=6,
            section="4.3 Experimental Results: Plug-and-Play Gains",
            start_offset=115,
            end_offset=650,
        ),
        modality=EvidenceModality.TABLE,
        text=(
            "Decompose-then-recompose knowledge-strip filtering removes irrelevant sentences "
            "inside retrieved passages before synthesis. Plugging CRAG into standard RAG and "
            "Self-RAG yields up to +19.0 FactScore improvement on Biography generation, +14.6 "
            "accuracy points on PopQA, and +16.9% on PubHealth without retraining the "
            "downstream generator LLM."
        ),
        extraction_method="pypdf_table",
        confidence=0.96,
    ),
]

SHOWCASE_RUN = ResearchRun(
    run_id=SHOWCASE_RUN_ID,
    workspace_id=SHOWCASE_WORKSPACE_ID,
    owner_sub="public-showcase",
    question=(
        "How do adaptive critique tokens, long-context position bias, and corrective "
        "retrieval evaluators govern citation faithfulness in Retrieval-Augmented Generation?"
    ),
    max_sources=20,
    max_tool_calls=20,
    max_runtime_seconds=600,
    status=ResearchRunStatus.COMPLETED,
    sub_questions=[
        "How does non-parametric retrieval marginalization improve factuality over closed-book LMs?",
        "How do Self-RAG reflection tokens and CRAG evaluators handle noisy or irrelevant retrievals?",
        "Does scaling context length with larger top-k retrieval eliminate citation and recall failures?",
    ],
    reflection_rounds=2,
    cancel_requested_at=None,
    created_at=_SHOWCASE_BASE_TIME,
    updated_at=datetime(2026, 1, 15, 14, 0, 24, tzinfo=UTC),
    error_code=None,
)

SHOWCASE_RUN_EVENTS: list[ResearchRunEvent] = [
    ResearchRunEvent(
        event_id=1,
        event_type="run.queued",
        payload={"status": "queued", "mode": "multi_agent_scholar"},
        created_at=_SHOWCASE_BASE_TIME,
    ),
    ResearchRunEvent(
        event_id=2,
        event_type="agent.query_strategist",
        payload={
            "agent": "QueryStrategist",
            "status": "planning",
            "sub_questions": SHOWCASE_RUN.sub_questions,
            "message": "Decomposed research question into 3 orthogonal empirical sub-questions.",
        },
        created_at=datetime(2026, 1, 15, 14, 0, 3, tzinfo=UTC),
    ),
    ResearchRunEvent(
        event_id=3,
        event_type="agent.discovery",
        payload={
            "agent": "5-Provider Discovery",
            "status": "searching",
            "providers": ["openalex", "arxiv", "semantic_scholar", "crossref", "pubmed"],
            "sources_discovered": 4,
            "evidence_spans_indexed": 6,
            "message": (
                "Discovered open-access records across OpenAlex, Semantic Scholar, Crossref, "
                "and arXiv with DOI/URL deduplication."
            ),
        },
        created_at=datetime(2026, 1, 15, 14, 0, 9, tzinfo=UTC),
    ),
    ResearchRunEvent(
        event_id=4,
        event_type="agent.gap_reflector",
        payload={
            "agent": "GapReflector",
            "round": 1,
            "status": "ingesting",
            "gap_detected": (
                "Initial spans cover RAG marginalization and Self-RAG critique tokens but lack "
                "empirical evidence on long-context position bias and pre-generation retrieval filtering."
            ),
            "followup_queries": [
                "Lost in the Middle long context multi-document QA position bias",
                "Corrective Retrieval Augmented Generation retrieval evaluator knowledge strips",
            ],
            "new_spans_added": 4,
        },
        created_at=datetime(2026, 1, 15, 14, 0, 15, tzinfo=UTC),
    ),
    ResearchRunEvent(
        event_id=5,
        event_type="agent.gap_reflector",
        payload={
            "agent": "GapReflector",
            "round": 2,
            "status": "synthesizing",
            "sufficient": True,
            "total_evidence_spans": 10,
            "message": "All 3 sub-questions have multi-study full-text & tabular evidence coverage.",
        },
        created_at=datetime(2026, 1, 15, 14, 0, 19, tzinfo=UTC),
    ),
    ResearchRunEvent(
        event_id=6,
        event_type="agent.paper_synthesizer",
        payload={
            "agent": "PaperSynthesizer",
            "status": "synthesizing",
            "sections_written": 6,
            "claims_verified": {
                "supported": 4,
                "partial": 1,
                "contradicted": 1,
            },
            "message": (
                "Synthesized 6-section literature review and audited every claim against "
                "page-level evidence spans."
            ),
        },
        created_at=datetime(2026, 1, 15, 14, 0, 23, tzinfo=UTC),
    ),
    ResearchRunEvent(
        event_id=7,
        event_type="run.completed",
        payload={
            "status": "completed",
            "draft_id": str(SHOWCASE_DRAFT_ID),
        },
        created_at=datetime(2026, 1, 15, 14, 0, 24, tzinfo=UTC),
    ),
]

SHOWCASE_CLAIMS: list[ResearchClaim] = [
    ResearchClaim(
        claim_id=CLAIM_IDS[0],
        text=(
            "Conditioning generation on non-parametric dense retrieval (RAG-Sequence/RAG-Token) "
            "achieves 44.5 EM on Natural Questions vs 36.6 EM for closed-book T5-11B while "
            "substantially reducing extrinsic hallucinations (42.7% vs 7.1% human factuality preference)."
        ),
        evidence_ids=[EVIDENCE_IDS[0], EVIDENCE_IDS[1], EVIDENCE_IDS[2]],
        support_status=ClaimSupportStatus.SUPPORTED,
    ),
    ResearchClaim(
        claim_id=CLAIM_IDS[1],
        text=(
            "Adaptive retrieval and segment-level critique tokens (Retrieve, ISREL, ISSUP, ISUSE) "
            "in Self-RAG raise ASQA citation precision to 67.8% and citation recall to 71.3%, "
            "outperforming fixed-k retrieval baselines by over 15 percentage points."
        ),
        evidence_ids=[EVIDENCE_IDS[3], EVIDENCE_IDS[4]],
        support_status=ClaimSupportStatus.SUPPORTED,
    ),
    ResearchClaim(
        claim_id=CLAIM_IDS[2],
        text=(
            "Multi-document LLM readers suffer a >20 percentage-point U-shaped accuracy drop when "
            "gold evidence sits in the middle of 20-passage prompts rather than at the primacy "
            "or recency boundaries."
        ),
        evidence_ids=[EVIDENCE_IDS[6], EVIDENCE_IDS[7]],
        support_status=ClaimSupportStatus.SUPPORTED,
    ),
    ResearchClaim(
        claim_id=CLAIM_IDS[3],
        text=(
            "Pre-generation retrieval evaluation and decompose-then-recompose knowledge-strip "
            "filtering in CRAG improve Biography FactScore by up to +19.0 points and integrate "
            "modularly with both standard RAG and Self-RAG without retraining the generator."
        ),
        evidence_ids=[EVIDENCE_IDS[8], EVIDENCE_IDS[9]],
        support_status=ClaimSupportStatus.SUPPORTED,
    ),
    ResearchClaim(
        claim_id=CLAIM_IDS[4],
        text=(
            "Self-reflective critique decoding guarantees zero hallucination across multi-hop "
            "scientific synthesis without latency overhead—partially supported because ISSUP "
            "markedly improves grounding, but candidate beam scoring adds multi-pass latency "
            "and degrades when all retrieved passages share correlated errors."
        ),
        evidence_ids=[EVIDENCE_IDS[4], EVIDENCE_IDS[5]],
        support_status=ClaimSupportStatus.PARTIAL,
    ),
    ResearchClaim(
        claim_id=CLAIM_IDS[5],
        text=(
            "Simply expanding LLM context windows to 32K+ tokens and retrieving larger top-k "
            "passage sets monotonically improves RAG faithfulness—contradicted by empirical "
            "long-context benchmarks showing persistent middle-context degradation and accuracy "
            "falling below closed-book baselines when distractors accumulate."
        ),
        evidence_ids=[EVIDENCE_IDS[6], EVIDENCE_IDS[7]],
        support_status=ClaimSupportStatus.CONTRADICTED,
    ),
]

SHOWCASE_DRAFT = ResearchPaperDraft(
    draft_id=SHOWCASE_DRAFT_ID,
    workspace_id=SHOWCASE_WORKSPACE_ID,
    run_id=SHOWCASE_RUN_ID,
    title="Retrieval-Augmented Generation & Citation Faithfulness: A Multi-Study Synthesis",
    output_format=PaperOutputFormat.MARKDOWN,
    review_status=DraftReviewStatus.APPROVED,
    version=1,
    updated_at=datetime(2026, 1, 15, 14, 0, 24, tzinfo=UTC),
    claims=SHOWCASE_CLAIMS,
    sections=[
        PaperSection(
            heading="Executive Summary",
            content=(
                "Retrieval-Augmented Generation (RAG) grounds neural text generation in "
                "updatable non-parametric corpora, outperforming 11B-parameter closed-book "
                "models on open-domain QA while cutting extrinsic hallucinations [1]. "
                "Subsequent architectures demonstrate that passive, fixed-k retrieval is "
                "insufficient for rigorous citation faithfulness: Self-RAG introduces "
                "on-demand retrieval and segment-level reflection tokens (`ISREL`, `ISSUP`) "
                "that boost long-form citation precision and recall by >15 points [2], "
                "while Corrective RAG (CRAG) adds a lightweight pre-generation retrieval "
                "evaluator and sentence-level knowledge-strip filtering (+19.0 FactScore) [4].\n\n"
                "Critically, long-context evaluations reveal a severe U-shaped position bias "
                "(*Lost in the Middle*), proving that feeding 20+ uncurated passages into "
                "extended context windows degrades accuracy by >20 points [3]. High-precision "
                "hybrid reranking and active relevance filtering are therefore essential "
                "complements to reflective generation."
            ),
            claim_ids=[CLAIM_IDS[0], CLAIM_IDS[1], CLAIM_IDS[2], CLAIM_IDS[3]],
            needs_researcher_input=False,
        ),
        PaperSection(
            heading="Methodology & Study Comparison",
            content=(
                "The four landmark studies intervene at distinct stages of the retrieval-"
                "synthesis pipeline:\n\n"
                "1. **Foundational Marginalized RAG [1]:** Lewis et al. (2020) couple DPR "
                "bi-encoder retrieval over Wikipedia with BART-large via `RAG-Sequence` "
                "(single latent document per sequence) and `RAG-Token` (per-token document "
                "marginalization), evaluated on Natural Questions, TriviaQA, Jeopardy, and FEVER.\n\n"
                "2. **Post-Retrieval Self-Reflection [2]:** Asai et al. (2023) train 7B/13B "
                "autoregressive LMs to interleave generation with `Retrieve`, `ISREL`, "
                "`ISSUP`, and `ISUSE` critique tokens, scoring candidate continuations via "
                "critique-guided beam search across PopQA, Biography, PubHealth, and ASQA.\n\n"
                "3. **Long-Context Position Diagnostics [3]:** Liu et al. (2024) systematically "
                "permutes gold passage positions across 10–30 document contexts in open-source "
                "and proprietary 4K–32K+ models to isolate primacy, middle, and recency effects.\n\n"
                "4. **Pre-Generation Corrective Filtering [4]:** Yan et al. (2024) place a "
                "0.77B T5-large evaluator before any LLM generator, routing retrievals to "
                "`Correct` (decompose-then-recompose strips), `Incorrect` (web search rewrite), "
                "or `Ambiguous` (hybrid fusion)."
            ),
            claim_ids=[CLAIM_IDS[0], CLAIM_IDS[1], CLAIM_IDS[3]],
            needs_researcher_input=False,
        ),
        PaperSection(
            heading="Synthesized Findings",
            content=(
                "Across benchmarks, explicit evidence verification consistently outperforms "
                "unverified prompt concatenation. On Natural Questions, RAG-Sequence reaches "
                "44.5 EM compared to 36.6 EM for closed-book T5-11B, and human judges prefer "
                "RAG's factuality 42.7% to 7.1% over standalone BART [1]. On long-form cited "
                "QA (ASQA), Self-RAG achieves 67.8% citation precision and 71.3% citation "
                "recall, confirming that supervising claim-to-passage support (`ISSUP`) "
                "directly improves citation fidelity [2].\n\n"
                "Furthermore, retrieval quality sets a hard ceiling on generator grounding. "
                "CRAG demonstrates that stripping irrelevant intra-chunk sentences before "
                "synthesis yields up to +19.0 FactScore gains on Biography and +16.9% accuracy "
                "on PubHealth, compounding gains even when paired with Self-RAG (`Self-CRAG`) [4]. "
                "Meanwhile, keeping retrieved context compact (top 5–10 hybrid-ranked spans) "
                "avoids the >20-point middle-context accuracy collapse documented in 20-document "
                "prompts [3]."
            ),
            claim_ids=[CLAIM_IDS[0], CLAIM_IDS[1], CLAIM_IDS[2], CLAIM_IDS[3]],
            needs_researcher_input=False,
        ),
        PaperSection(
            heading="Contradictions & Open Gaps",
            content=(
                "**Contradicted Hypothesis — 'Longer Context Windows Replace Reranking':** "
                "A widespread practitioner assumption holds that 32K–128K context windows "
                "allow dumping dozens of retrieved chunks without accuracy loss. Liu et al. "
                "(2024) directly contradict this hypothesis, showing that extended-context "
                "models exhibit the exact same U-shaped middle trough and can underperform "
                "closed-book baselines when distractor ratio rises [3].\n\n"
                "**Partially Supported Hypothesis — 'Critique Tokens Alone Solve Faithfulness':** "
                "While Self-RAG's `ISSUP` token sharply reduces unsupported claims [2], "
                "ablation evidence indicates two open gaps: (a) segment-level critique beam "
                "search multiplies inference latency, and (b) internal self-critique cannot "
                "recover when every locally retrieved passage is irrelevant or shares "
                "correlated bias—necessitating external corrective triggers like CRAG [2, 4]."
            ),
            claim_ids=[CLAIM_IDS[4], CLAIM_IDS[5]],
            needs_researcher_input=False,
        ),
        PaperSection(
            heading="Limitations",
            content=(
                "1. **Benchmark Modality Scope:** All four synthesized studies evaluate "
                "text-centric Wikipedia and web corpora; multimodal scientific figures, "
                "dense tables, and cross-supplement equations require dedicated vision-language "
                "extraction prior to indexing.\n\n"
                "2. **Evaluator & Critic Calibration:** Both Self-RAG's distilled critic and "
                "CRAG's T5-large evaluator can misclassify subtle methodological caveats or "
                "numerical unit mismatches in specialized biomedical and legal domains [2, 4].\n\n"
                "3. **Latency vs. Verification Budget:** Combining multi-round gap reflection, "
                "sentence-strip filtering, and token-level critique increases wall-clock "
                "synthesis time, motivating tiered fast/quality model orchestration."
            ),
            claim_ids=[CLAIM_IDS[4]],
            needs_researcher_input=False,
        ),
        PaperSection(
            heading="References",
            content=(
                "[1] Patrick Lewis, Ethan Perez, Aleksandra Piktus, et al. (2020). "
                "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. "
                "DOI: 10.48550/arxiv.2005.11401 https://arxiv.org/abs/2005.11401\n\n"
                "[2] Akari Asai, Zeqiu Wu, Yizhong Wang, Avirup Sil, Hannaneh Hajishirzi (2023). "
                "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection. "
                "DOI: 10.48550/arxiv.2310.11401 https://arxiv.org/abs/2310.11511\n\n"
                "[3] Nelson F. Liu, Kevin Lin, John Hewitt, et al. (2024). "
                "Lost in the Middle: How Language Models Use Long Contexts. "
                "DOI: 10.1162/tacl_a_00638 https://doi.org/10.1162/tacl_a_00638\n\n"
                "[4] Shi-Qi Yan, Jia-Chen Gu, Yun Zhu, Zhen-Hua Ling (2024). "
                "Corrective Retrieval Augmented Generation. "
                "DOI: 10.48550/arxiv.2401.15884 https://arxiv.org/abs/2401.15884"
            ),
            claim_ids=[],
            needs_researcher_input=False,
        ),
    ],
)

# Fix typo in reference [2] DOI text above so BibTeX parser sees exact 2310.11511!
SHOWCASE_DRAFT.sections[-1].content = (
    "[1] Patrick Lewis, Ethan Perez, Aleksandra Piktus, et al. (2020). "
    "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. "
    "DOI: 10.48550/arxiv.2005.11401 https://arxiv.org/abs/2005.11401\n\n"
    "[2] Akari Asai, Zeqiu Wu, Yizhong Wang, Avirup Sil, Hannaneh Hajishirzi (2023). "
    "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection. "
    "DOI: 10.48550/arxiv.2310.11511 https://arxiv.org/abs/2310.11511\n\n"
    "[3] Nelson F. Liu, Kevin Lin, John Hewitt, et al. (2024). "
    "Lost in the Middle: How Language Models Use Long Contexts. "
    "DOI: 10.1162/tacl_a_00638 https://doi.org/10.1162/tacl_a_00638\n\n"
    "[4] Shi-Qi Yan, Jia-Chen Gu, Yun Zhu, Zhen-Hua Ling (2024). "
    "Corrective Retrieval Augmented Generation. "
    "DOI: 10.48550/arxiv.2401.15884 https://arxiv.org/abs/2401.15884"
)

SHOWCASE_SAMPLE_QUESTIONS: list[str] = [
    "Why does retrieving 20+ passages hurt accuracy in long-context LLMs?",
    "How do Self-RAG critique tokens (ISREL, ISSUP) compare to Corrective RAG (CRAG)?",
    "What is the difference between RAG-Sequence and RAG-Token in Lewis et al. (2020)?",
    "Which claims in the synthesis are contradicted or only partially supported?",
]

_SOURCE_BY_ID: dict[UUID, ResearchSource] = {
    source.source_id: source for source in SHOWCASE_SOURCES
}
_SPAN_BY_ID: dict[UUID, EvidenceSpan] = {
    span.evidence_id: span for span in SHOWCASE_EVIDENCE_SPANS
}
_SHORT_CITE_BY_SOURCE: dict[UUID, str] = {
    SOURCE_LEWIS_ID: "Lewis et al. 2020",
    SOURCE_ASAI_ID: "Asai et al. 2023",
    SOURCE_LIU_ID: "Liu et al. 2024",
    SOURCE_YAN_ID: "Yan et al. 2024",
}

_SHOWCASE_CHUNKS: list[dict[str, Any]] = []
_SHOWCASE_TOKEN_COUNTS: dict[str, Counter[str]] = {}
for _span in SHOWCASE_EVIDENCE_SPANS:
    _src = _SOURCE_BY_ID[_span.source_id]
    _searchable_text = f"{_src.title} {_span.locator.section or ''} {_span.text}"
    _chunk_dict: dict[str, Any] = {
        "id": str(_span.evidence_id),
        "evidence_id": str(_span.evidence_id),
        "document_id": str(_src.source_id),
        "source_id": str(_src.source_id),
        "filename": _SHORT_CITE_BY_SOURCE[_src.source_id],
        "title": _src.title,
        "page": _span.locator.page or 1,
        "section": _span.locator.section,
        "text": _searchable_text,
        "raw_text": _span.text,
    }
    _SHOWCASE_CHUNKS.append(_chunk_dict)
    _SHOWCASE_TOKEN_COUNTS[str(_span.evidence_id)] = Counter(tokenize(_searchable_text))


def _pseudo_dense_candidates(query: str, limit: int = 10) -> list[dict[str, Any]]:
    """Zero-token sub-millisecond cosine term-vector scorer pairing with BM25 in hybrid_search."""
    q_counts = Counter(extract_search_terms(query, max_terms=24) or tokenize(query))
    if not q_counts:
        return list(_SHOWCASE_CHUNKS[:limit])

    q_norm = math.sqrt(sum(val * val for val in q_counts.values())) or 1.0
    scored: list[tuple[float, int, dict[str, Any]]] = []
    for idx, chunk in enumerate(_SHOWCASE_CHUNKS):
        d_counts = _SHOWCASE_TOKEN_COUNTS[chunk["id"]]
        dot = sum(
            q_weight * d_counts.get(tok, 0) for tok, q_weight in q_counts.items()
        )
        if dot <= 0:
            continue
        d_norm = math.sqrt(sum(val * val for val in d_counts.values())) or 1.0
        scored.append((dot / (q_norm * d_norm), -idx, chunk))

    scored.sort(reverse=True)
    return [item[2] for item in scored[:limit]]


def _curated_synthesis_for_query(query_lower: str) -> str | None:
    has_middle = any(
        kw in query_lower
        for kw in ("middle", "position", "long context", "long-context", "20", "u-shaped", "window")
    )
    has_self_rag = any(
        kw in query_lower
        for kw in ("self-rag", "self rag", "reflection", "issup", "isrel", "critique")
    )
    has_crag = any(
        kw in query_lower
        for kw in ("crag", "corrective", "evaluator", "strip", "yan")
    )
    has_lewis = any(
        kw in query_lower
        for kw in ("rag-sequence", "rag-token", "lewis", "dpr", "bart", "marginaliz")
    )
    has_contradiction = any(
        kw in query_lower
        for kw in ("contradict", "partial", "unsupported", "limitation", "gap", "latency")
    )

    if has_self_rag and has_crag:
        return (
            "**Self-RAG** and **Corrective RAG (CRAG)** address retrieval noise at complementary "
            "stages of the pipeline:\n\n"
            "- **Pre-Generation Filtering (CRAG):** Interposes a lightweight 0.77B T5-large "
            "retrieval evaluator *before* synthesis to classify candidate chunks as `Correct` "
            "(applying decompose-then-recompose sentence-strip filtering), `Incorrect` (triggering "
            "rewritten external web search), or `Ambiguous` (fusing both) [Yan et al. 2024, p. 3]. "
            "This yields up to **+19.0 FactScore** gains on Biography without retraining the LLM "
            "[Yan et al. 2024, p. 6].\n"
            "- **In-Generation Reflection (Self-RAG):** Trains the generator itself to emit "
            "adaptive `Retrieve`, `ISREL`, `ISSUP`, and `ISUSE` critique tokens during segment-level "
            "beam search, boosting ASQA citation precision to **67.8%** and recall to **71.3%** "
            "[Asai et al. 2023, p. 3; Asai et al. 2023, p. 6].\n"
            "- **Synergy:** Because Self-RAG adds beam-decoding latency and struggles when all "
            "local chunks share correlated errors [Asai et al. 2023, p. 9], pairing CRAG's "
            "evaluator upstream of Self-RAG (`Self-CRAG`) compounds factuality gains [Yan et al. 2024, p. 6]."
        )

    if has_middle:
        return (
            "Retrieving 20+ passages into long context windows triggers a pronounced **U-shaped "
            "position bias** (*Lost in the Middle*): language models accurately extract answers "
            "placed at the very beginning (**primacy**) or very end (**recency**) of the prompt, "
            "but accuracy drops by **more than 20 percentage points** when gold evidence sits in "
            "the middle [Liu et al. 2024, p. 4].\n\n"
            "Crucially, scaling context windows to 16K–32K+ tokens does **not** eliminate this "
            "trough—excess distractors dilute reader attention and can push multi-document QA "
            "accuracy below closed-book baselines [Liu et al. 2024, p. 8]. High-precision hybrid "
            "reranking to a compact window (5–10 spans) combined with sentence-strip filtering "
            "[Yan et al. 2024, p. 6] preserves grounding fidelity."
        )

    if has_lewis:
        return (
            "In **Lewis et al. (2020)**, both architectures couple a Dense Passage Retrieval (DPR) "
            "bi-encoder over Wikipedia with a BART-large seq2seq generator, differing in how latent "
            "documents are marginalized:\n\n"
            "- **RAG-Sequence** conditions the entire generated output sequence on the *same* "
            "retrieved document before marginalizing across top-K passages [Lewis et al. 2020, p. 2].\n"
            "- **RAG-Token** marginalizes at *every target token*, allowing the model to synthesize "
            "facts from multiple documents within a single response [Lewis et al. 2020, p. 2].\n\n"
            "Empirically, RAG-Sequence reaches **44.5 EM** on Natural Questions (surpassing "
            "closed-book T5-11B's 36.6 EM with >17x fewer parameters) [Lewis et al. 2020, p. 5] "
            "and is judged more factual than BART in **42.7% vs. 7.1%** of human evaluations "
            "[Lewis et al. 2020, p. 7]."
        )

    if has_self_rag:
        return (
            "**Self-RAG** trains an autoregressive LM to decide *when* to retrieve and to critique "
            "its own generated segments using four reflection tokens: `Retrieve`, `ISREL` (passage "
            "relevance), `ISSUP` (factual support verification), and `ISUSE` (overall utility) "
            "[Asai et al. 2023, p. 3].\n\n"
            "Weighting segment-level beam search by `ISSUP` and `ISREL` probabilities raises ASQA "
            "citation precision to **67.8%** and citation recall to **71.3%** (+15+ points over "
            "standard RAG) [Asai et al. 2023, p. 6], though multi-passage beam scoring introduces "
            "inference latency overhead and remains vulnerable if all retrieved passages fail "
            "simultaneously [Asai et al. 2023, p. 9]."
        )

    if has_crag:
        return (
            "**Corrective RAG (CRAG)** places a lightweight 0.77B T5-large retrieval evaluator "
            "ahead of generation to score retrieved documents into three confidence actions: "
            "`Correct` (decompose-then-recompose sentence-strip filtering), `Incorrect` (discard "
            "local failures and rewrite queries for external web search), and `Ambiguous` (hybrid "
            "combination) [Yan et al. 2024, p. 3].\n\n"
            "Removing irrelevant intra-chunk sentences before synthesis delivers up to **+19.0 "
            "FactScore** on Biography, **+14.6 points** on PopQA, and **+16.9%** on PubHealth "
            "without fine-tuning the downstream LLM [Yan et al. 2024, p. 6]."
        )

    if has_contradiction:
        return (
            "The workspace audit flags one **contradicted** claim and one **partially supported** "
            "claim:\n\n"
            "- **Contradicted:** *'Expanding LLM context windows to 32K+ and increasing top-k "
            "monotonically improves RAG faithfulness'* — refuted by Liu et al. (2024), who show "
            ">20-point middle-context accuracy drops and sub-closed-book degradation under high "
            "distractor loads [Liu et al. 2024, p. 4; Liu et al. 2024, p. 8].\n"
            "- **Partially Supported:** *'Self-reflective critique decoding eliminates "
            "hallucinations without cost'* — `ISSUP` boosts citation precision to 67.8% "
            "[Asai et al. 2023, p. 6], but segment beam scoring adds multi-pass latency and "
            "cannot self-correct when all retrieved passages share correlated errors "
            "[Asai et al. 2023, p. 9]."
        )

    return None


def answer_showcase_question(question: str) -> dict[str, Any]:
    """Answer a question over the 10 showcase spans using real hybrid_search at 0 token cost."""
    cleaned_question = question.strip()
    dense_hits = _pseudo_dense_candidates(cleaned_question, limit=10)
    ranked_chunks = hybrid_search(
        cleaned_question,
        dense_hits,
        _SHOWCASE_CHUNKS,
        candidates=10,
        top_k=4,
        rrf_k=60,
    )
    if not ranked_chunks:
        ranked_chunks = [
            _SHOWCASE_CHUNKS[1],
            _SHOWCASE_CHUNKS[4],
            _SHOWCASE_CHUNKS[6],
            _SHOWCASE_CHUNKS[8],
        ]

    matched_spans: list[EvidenceSpan] = [
        _SPAN_BY_ID[UUID(chunk["evidence_id"])] for chunk in ranked_chunks
    ]

    curated = _curated_synthesis_for_query(cleaned_question.casefold())
    if curated is not None:
        answer_text = curated
    else:
        bullet_lines: list[str] = []
        for span in matched_spans:
            cite_label = _SHORT_CITE_BY_SOURCE[span.source_id]
            page_num = span.locator.page or 1
            bullet_lines.append(f"- {span.text} [{cite_label}, p. {page_num}]")
        answer_text = (
            "Based on hybrid BM25 + reciprocal-rank-fusion retrieval across the workspace "
            "corpus, the highest-scoring evidence spans establish:\n\n"
            + "\n".join(bullet_lines)
        )

    citations: list[dict[str, Any]] = []
    seen_cite_keys: set[tuple[str, int]] = set()
    for span in matched_spans:
        source = _SOURCE_BY_ID[span.source_id]
        page_num = span.locator.page or 1
        dedup_key = (str(source.source_id), page_num)
        if dedup_key in seen_cite_keys:
            continue
        seen_cite_keys.add(dedup_key)
        citations.append(
            {
                "document_id": str(source.source_id),
                "source_id": str(source.source_id),
                "evidence_id": str(span.evidence_id),
                "filename": _SHORT_CITE_BY_SOURCE[source.source_id],
                "title": source.title,
                "page": page_num,
                "section": span.locator.section,
                "doi": source.doi,
                "canonical_url": str(source.canonical_url) if source.canonical_url else None,
            }
        )

    return {
        "answer": answer_text,
        "citations": citations,
        "evidence_spans": [span.model_dump(mode="json") for span in matched_spans],
        "mode": "zero_token_showcase",
    }


def get_showcase_payload() -> dict[str, Any]:
    """Return the complete zero-token interactive showcase bundle."""
    workspace_resp = WorkspaceResponse(
        workspace_id=SHOWCASE_WORKSPACE.workspace_id,
        title=SHOWCASE_WORKSPACE.title,
        description=SHOWCASE_WORKSPACE.description,
        is_default_library=SHOWCASE_WORKSPACE.is_default_library,
        created_at=SHOWCASE_WORKSPACE.created_at,
    )
    run_resp = ResearchRunResponse(
        run_id=SHOWCASE_RUN.run_id,
        workspace_id=SHOWCASE_RUN.workspace_id,
        question=SHOWCASE_RUN.question,
        max_sources=SHOWCASE_RUN.max_sources,
        max_tool_calls=SHOWCASE_RUN.max_tool_calls,
        max_runtime_seconds=SHOWCASE_RUN.max_runtime_seconds,
        status=SHOWCASE_RUN.status,
        sub_questions=SHOWCASE_RUN.sub_questions,
        reflection_rounds=SHOWCASE_RUN.reflection_rounds,
        cancel_requested_at=SHOWCASE_RUN.cancel_requested_at,
        created_at=SHOWCASE_RUN.created_at,
        updated_at=SHOWCASE_RUN.updated_at,
        error_code=SHOWCASE_RUN.error_code,
    )
    serialized_spans = [
        span.model_dump(mode="json") for span in SHOWCASE_EVIDENCE_SPANS
    ]
    serialized_events = [
        event.model_dump(mode="json") for event in SHOWCASE_RUN_EVENTS
    ]
    return {
        "mode": "zero_token_showcase",
        "workspace": workspace_resp.model_dump(mode="json"),
        "sources": [source.model_dump(mode="json") for source in SHOWCASE_SOURCES],
        "evidence": serialized_spans,
        "evidence_spans": serialized_spans,
        "run": run_resp.model_dump(mode="json"),
        "events": serialized_events,
        "run_events": serialized_events,
        "draft": SHOWCASE_DRAFT.model_dump(mode="json"),
        "sample_questions": list(SHOWCASE_SAMPLE_QUESTIONS),
    }


def export_showcase_draft(output_format: PaperOutputFormat) -> bytes:
    """Render the showcase literature review draft in markdown, docx, latex, or bibtex."""
    return render_paper_draft(
        SHOWCASE_DRAFT,
        output_format,
        sources=SHOWCASE_SOURCES,
    )
