import React, { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  Check,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Copy,
  Download,
  ExternalLink,
  FileCode2,
  FileSpreadsheet,
  FileText,
  Filter,
  GitBranch,
  Layers,
  MessageSquareQuote,
  Pause,
  Play,
  Send,
  Sparkles,
  XCircle,
} from "lucide-react";
import PublicNavbar from "../components/PublicNavbar";
import PublicFooter from "../components/PublicFooter";
import { api } from "../lib/api";
import { playForensicTone } from "../lib/sound";
import type {
  CitationItem,
  EvidenceSpan,
  ExportFormat,
  ResearchClaim,
  ResearchRunEvent,
  ResearchSource,
  ShowcaseAskResponse,
  ShowcasePayload,
} from "../types";

type DemoTab = "verifier" | "replay" | "qa" | "export";
type ClaimFilter = "all" | "supported" | "partial" | "contradicted";

const SOURCE_IDS = {
  LEWIS: "20000000-0000-4000-8000-000000000001",
  ASAI: "20000000-0000-4000-8000-000000000002",
  LIU: "20000000-0000-4000-8000-000000000003",
  YAN: "20000000-0000-4000-8000-000000000004",
} as const;

const E_IDS = Array.from(
  { length: 10 },
  (_, i) => `30000000-0000-4000-8000-${String(i + 1).padStart(12, "0")}`,
);
const C_IDS = Array.from(
  { length: 6 },
  (_, i) => `40000000-0000-4000-8000-${String(i + 1).padStart(12, "0")}`,
);

const SHORT_CITE_BY_SOURCE_ID: Record<string, string> = {
  [SOURCE_IDS.LEWIS]: "Lewis et al. 2020",
  [SOURCE_IDS.ASAI]: "Asai et al. 2023",
  [SOURCE_IDS.LIU]: "Liu et al. 2024",
  [SOURCE_IDS.YAN]: "Yan et al. 2024",
};

const FALLBACK_SHOWCASE_PAYLOAD: ShowcasePayload = {
  workspace: {
    workspace_id: "10000000-0000-4000-8000-000000000001",
    title: "Retrieval-Augmented Generation & Citation Faithfulness",
    description:
      "Zero-token interactive SYNQRA Scholar showcase analyzing foundational RAG, Self-RAG critique tokens, long-context position bias (Lost in the Middle), and Corrective RAG (CRAG) evaluator architectures.",
    is_default_library: false,
    created_at: "2026-01-15T14:00:00Z",
  },
  sources: [
    {
      source_id: SOURCE_IDS.LEWIS,
      workspace_id: "10000000-0000-4000-8000-000000000001",
      kind: "scholarly_record",
      title: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
      canonical_url: "https://arxiv.org/abs/2005.11401",
      open_access_url: "https://arxiv.org/pdf/2005.11401",
      doi: "10.48550/arxiv.2005.11401",
      provider: "openalex",
      external_id: "W3035557042",
      authors: [
        { name: "Patrick Lewis" },
        { name: "Ethan Perez" },
        { name: "Aleksandra Piktus" },
        { name: "Fabio Petroni" },
        { name: "Vladimir Karpukhin" },
        { name: "Sebastian Riedel" },
        { name: "Douwe Kiela" },
      ],
      publisher: "Advances in Neural Information Processing Systems (NeurIPS)",
      published_at: "2020-05-22",
      retrieved_at: "2026-01-15T14:00:00Z",
      access_level: "full_text",
      license: "CC-BY-4.0",
      ingestion_status: "completed",
      chunk_count: 3,
    },
    {
      source_id: SOURCE_IDS.ASAI,
      workspace_id: "10000000-0000-4000-8000-000000000001",
      kind: "scholarly_record",
      title: "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
      canonical_url: "https://arxiv.org/abs/2310.11511",
      open_access_url: "https://arxiv.org/pdf/2310.11511",
      doi: "10.48550/arxiv.2310.11511",
      provider: "semantic_scholar",
      external_id: "df5b0d2c0b7a8c92e711f07b6e989a2c4f679210",
      authors: [
        { name: "Akari Asai" },
        { name: "Zeqiu Wu" },
        { name: "Yizhong Wang" },
        { name: "Avirup Sil" },
        { name: "Hannaneh Hajishirzi" },
      ],
      publisher: "International Conference on Learning Representations (ICLR)",
      published_at: "2023-10-17",
      retrieved_at: "2026-01-15T14:00:00Z",
      access_level: "full_text",
      license: "CC-BY-4.0",
      ingestion_status: "completed",
      chunk_count: 3,
    },
    {
      source_id: SOURCE_IDS.LIU,
      workspace_id: "10000000-0000-4000-8000-000000000001",
      kind: "scholarly_record",
      title: "Lost in the Middle: How Language Models Use Long Contexts",
      canonical_url: "https://doi.org/10.1162/tacl_a_00638",
      open_access_url: "https://arxiv.org/pdf/2307.03172",
      doi: "10.1162/tacl_a_00638",
      provider: "crossref",
      external_id: "10.1162/tacl_a_00638",
      authors: [
        { name: "Nelson F. Liu" },
        { name: "Kevin Lin" },
        { name: "John Hewitt" },
        { name: "Ashwin Paranjape" },
        { name: "Michele Bevilacqua" },
        { name: "Fabio Petroni" },
        { name: "Percy Liang" },
      ],
      publisher: "Transactions of the Association for Computational Linguistics (TACL)",
      published_at: "2024-02-23",
      retrieved_at: "2026-01-15T14:00:00Z",
      access_level: "full_text",
      license: "CC-BY-4.0",
      ingestion_status: "completed",
      chunk_count: 2,
    },
    {
      source_id: SOURCE_IDS.YAN,
      workspace_id: "10000000-0000-4000-8000-000000000001",
      kind: "scholarly_record",
      title: "Corrective Retrieval Augmented Generation",
      canonical_url: "https://arxiv.org/abs/2401.15884",
      open_access_url: "https://arxiv.org/pdf/2401.15884",
      doi: "10.48550/arxiv.2401.15884",
      provider: "arxiv",
      external_id: "2401.15884",
      authors: [
        { name: "Shi-Qi Yan" },
        { name: "Jia-Chen Gu" },
        { name: "Yun Zhu" },
        { name: "Zhen-Hua Ling" },
      ],
      publisher: "arXiv",
      published_at: "2024-01-29",
      retrieved_at: "2026-01-15T14:00:00Z",
      access_level: "full_text",
      license: "CC-BY-4.0",
      ingestion_status: "completed",
      chunk_count: 2,
    },
  ],
  evidence: [
    {
      evidence_id: E_IDS[0],
      source_id: SOURCE_IDS.LEWIS,
      locator: {
        page: 2,
        section: "2 Methods: RAG-Sequence and RAG-Token",
        start_offset: 120,
        end_offset: 645,
      },
      modality: "text",
      text: "RAG combines a pre-trained parametric seq2seq generator (BART-large) with a non-parametric dense vector index of Wikipedia accessed via Dense Passage Retrieval (DPR). RAG-Sequence conditions the entire generated output on the same retrieved top-K latent documents, whereas RAG-Token allows the generator to marginalize over different retrieved documents per target token.",
      extraction_method: "pypdf_text",
      confidence: 0.98,
    },
    {
      evidence_id: E_IDS[1],
      source_id: SOURCE_IDS.LEWIS,
      locator: {
        page: 5,
        section: "4.1 Open-Domain Question Answering (Table 1)",
        start_offset: 80,
        end_offset: 590,
      },
      modality: "table",
      text: "On Natural Questions and TriviaQA, RAG-Sequence establishes state-of-the-art open-domain exact match scores of 44.5 EM and 56.8/68.0 EM, outperforming closed-book T5-11B (36.6 EM) with over 17x fewer trainable parameters while enabling hot-swappable knowledge updates by replacing the non-parametric document index without model retraining.",
      extraction_method: "pypdf_table",
      confidence: 0.97,
    },
    {
      evidence_id: E_IDS[2],
      source_id: SOURCE_IDS.LEWIS,
      locator: {
        page: 7,
        section: "4.2 Abstractive Generation & Fact Verification",
        start_offset: 210,
        end_offset: 715,
      },
      modality: "text",
      text: "Human evaluators rated RAG Jeopardy generations as more factual than standalone BART in 42.7% of cases versus only 7.1% for BART, confirming a substantial reduction in extrinsic hallucination. On FEVER 3-way claim verification, RAG reaches within 4.3% of complex domain-specific pipeline systems without requiring gold retrieval supervision.",
      extraction_method: "pypdf_text",
      confidence: 0.96,
    },
    {
      evidence_id: E_IDS[3],
      source_id: SOURCE_IDS.ASAI,
      locator: {
        page: 3,
        section: "3 Self-RAG: Adaptive Retrieval & Critique Tokens",
        start_offset: 140,
        end_offset: 690,
      },
      modality: "text",
      text: "Self-RAG trains a single arbitrary language model to adaptively trigger on-demand retrieval and critique its own generations using four structured reflection tokens: Retrieve (whether external passages are needed), ISREL (passage relevance), ISSUP (whether claims are fully or partially supported by cited evidence), and ISUSE (overall response utility).",
      extraction_method: "pypdf_text",
      confidence: 0.98,
    },
    {
      evidence_id: E_IDS[4],
      source_id: SOURCE_IDS.ASAI,
      locator: {
        page: 6,
        section: "5.1 Main Results: Factuality & Citation Precision (Table 2)",
        start_offset: 95,
        end_offset: 660,
      },
      modality: "table",
      text: "Across PopQA, Biography FactScore, PubHealth, and ASQA long-form cited QA, Self-RAG (7B and 13B) substantially outperforms standard retrieval-augmented Llama2-chat and ChatGPT. Segment-level beam search weighted by ISSUP and ISREL critique probabilities boosts ASQA citation precision to 67.8% and citation recall to 71.3%, outperforming fixed-k RAG by more than 15 percentage points.",
      extraction_method: "pypdf_table",
      confidence: 0.97,
    },
    {
      evidence_id: E_IDS[5],
      source_id: SOURCE_IDS.ASAI,
      locator: {
        page: 9,
        section: "6 Ablation Study & Inference Trade-offs",
        start_offset: 310,
        end_offset: 815,
      },
      modality: "text",
      text: "Ablating the ISSUP support-verification token causes the steepest drop in Biography FactScore and citation precision. However, parallel segment-level candidate decoding across K retrieved passages introduces multi-pass latency overhead, and self-reflection remains sensitive when all retrieved passages share correlated factual errors.",
      extraction_method: "pypdf_text",
      confidence: 0.94,
    },
    {
      evidence_id: E_IDS[6],
      source_id: SOURCE_IDS.LIU,
      locator: {
        page: 4,
        section: "3 Multi-Document Question Answering: Position Bias",
        start_offset: 105,
        end_offset: 680,
      },
      modality: "figure",
      text: "When language models answer questions over 20 retrieved documents where only one contains the gold answer, accuracy follows a pronounced U-shaped curve: models perform best when relevant evidence appears at the very beginning (primacy) or very end (recency) of the prompt, but accuracy drops by more than 20 percentage points when the supporting passage is placed in the middle.",
      extraction_method: "pypdfium2_figure",
      confidence: 0.99,
    },
    {
      evidence_id: E_IDS[7],
      source_id: SOURCE_IDS.LIU,
      locator: {
        page: 8,
        section: "5 Context Window Scaling vs Retrieval Precision",
        start_offset: 190,
        end_offset: 730,
      },
      modality: "text",
      text: "Extended-context models (16K–32K+ tokens) exhibit the same U-shaped middle degradation as shorter-context counterparts. Indiscriminately increasing top-k retrieved chunks saturates context with distractors and can depress multi-document QA accuracy below closed-book performance; high-precision hybrid reranking to a compact top-k window (5–10 spans) mitigates middle-context loss.",
      extraction_method: "pypdf_text",
      confidence: 0.97,
    },
    {
      evidence_id: E_IDS[8],
      source_id: SOURCE_IDS.YAN,
      locator: {
        page: 3,
        section: "3.2 Lightweight Retrieval Evaluator & Action Triggers",
        start_offset: 160,
        end_offset: 705,
      },
      modality: "text",
      text: "Corrective RAG (CRAG) interposes a lightweight fine-tuned T5-large retrieval evaluator (0.77B parameters) prior to generation to score query-document relevance and trigger three discrete corrective actions: Correct (decompose-then-recompose internal knowledge strips), Incorrect (discard noisy local chunks and execute rewritten web search), and Ambiguous (fuse both internal and external evidence).",
      extraction_method: "pypdf_text",
      confidence: 0.98,
    },
    {
      evidence_id: E_IDS[9],
      source_id: SOURCE_IDS.YAN,
      locator: {
        page: 6,
        section: "4.3 Experimental Results: Plug-and-Play Gains",
        start_offset: 115,
        end_offset: 650,
      },
      modality: "table",
      text: "Decompose-then-recompose knowledge-strip filtering removes irrelevant sentences inside retrieved passages before synthesis. Plugging CRAG into standard RAG and Self-RAG yields up to +19.0 FactScore improvement on Biography generation, +14.6 accuracy points on PopQA, and +16.9% on PubHealth without retraining the downstream generator LLM.",
      extraction_method: "pypdf_table",
      confidence: 0.96,
    },
  ],
  run: {
    run_id: "10000000-0000-4000-8000-000000000002",
    workspace_id: "10000000-0000-4000-8000-000000000001",
    question:
      "How do adaptive critique tokens, long-context position bias, and corrective retrieval evaluators govern citation faithfulness in Retrieval-Augmented Generation?",
    max_sources: 20,
    max_tool_calls: 20,
    max_runtime_seconds: 600,
    status: "completed",
    sub_questions: [
      "How does non-parametric retrieval marginalization improve factuality over closed-book LMs?",
      "How do Self-RAG reflection tokens and CRAG evaluators handle noisy or irrelevant retrievals?",
      "Does scaling context length with larger top-k retrieval eliminate citation and recall failures?",
    ],
    reflection_rounds: 2,
    cancel_requested_at: null,
    created_at: "2026-01-15T14:00:00Z",
    updated_at: "2026-01-15T14:00:24Z",
    error_code: null,
  },
  events: [
    {
      event_id: 1,
      event_type: "run.queued",
      payload: {
        status: "queued",
        mode: "multi_agent_scholar",
        message: "Run accepted with Idempotency-Key lock and bounded budget (20 sources, 20 tool calls).",
      },
      created_at: "2026-01-15T14:00:00Z",
    },
    {
      event_id: 2,
      event_type: "agent.query_strategist",
      payload: {
        agent: "QueryStrategist",
        slot_used: "gemini-slot-1 (gemini-2.5-flash)",
        status: "planning",
        sub_questions: [
          "How does non-parametric retrieval marginalization improve factuality over closed-book LMs?",
          "How do Self-RAG reflection tokens and CRAG evaluators handle noisy or irrelevant retrievals?",
          "Does scaling context length with larger top-k retrieval eliminate citation and recall failures?",
        ],
        message: "Decomposed research question into 3 orthogonal empirical sub-questions.",
      },
      created_at: "2026-01-15T14:00:03Z",
    },
    {
      event_id: 3,
      event_type: "agent.discovery",
      payload: {
        agent: "5-Provider Discovery",
        status: "searching",
        providers: ["openalex", "arxiv", "semantic_scholar", "crossref", "pubmed"],
        sources_discovered: 4,
        evidence_spans_indexed: 6,
        message:
          "Discovered open-access records across OpenAlex, Semantic Scholar, Crossref, and arXiv with DOI/URL deduplication and SSRF-safe PDF ingestion.",
      },
      created_at: "2026-01-15T14:00:09Z",
    },
    {
      event_id: 4,
      event_type: "agent.gap_reflector",
      payload: {
        agent: "GapReflector",
        slot_used: "groq-slot-1 (llama-3.3-70b-versatile)",
        round: 1,
        status: "ingesting",
        gap_detected:
          "Initial spans cover RAG marginalization and Self-RAG critique tokens but lack empirical evidence on long-context position bias and pre-generation retrieval filtering.",
        followup_queries: [
          "Lost in the Middle long context multi-document QA position bias",
          "Corrective Retrieval Augmented Generation retrieval evaluator knowledge strips",
        ],
        new_spans_added: 4,
      },
      created_at: "2026-01-15T14:00:15Z",
    },
    {
      event_id: 5,
      event_type: "agent.gap_reflector",
      payload: {
        agent: "GapReflector",
        slot_used: "groq-slot-1 (llama-3.3-70b-versatile)",
        round: 2,
        status: "synthesizing",
        sufficient: true,
        total_evidence_spans: 10,
        message: "All 3 sub-questions have multi-study full-text & tabular evidence coverage.",
      },
      created_at: "2026-01-15T14:00:19Z",
    },
    {
      event_id: 6,
      event_type: "agent.paper_synthesizer",
      payload: {
        agent: "PaperSynthesizer",
        slot_used: "gemini-slot-2 (gemini-2.5-flash)",
        status: "synthesizing",
        sections_written: 6,
        claims_verified: {
          supported: 4,
          partial: 1,
          contradicted: 1,
        },
        message:
          "Synthesized 6-section literature review and deterministically verified every claim UUID against page-level evidence spans.",
      },
      created_at: "2026-01-15T14:00:23Z",
    },
    {
      event_id: 7,
      event_type: "run.completed",
      payload: {
        status: "completed",
        draft_id: "10000000-0000-4000-8000-000000000003",
        wall_clock_seconds: 24,
      },
      created_at: "2026-01-15T14:00:24Z",
    },
  ],
  draft: {
    draft_id: "10000000-0000-4000-8000-000000000003",
    workspace_id: "10000000-0000-4000-8000-000000000001",
    run_id: "10000000-0000-4000-8000-000000000002",
    title: "Retrieval-Augmented Generation & Citation Faithfulness: A Multi-Study Synthesis",
    output_format: "markdown",
    version: 1,
    review_status: "approved",
    updated_at: "2026-01-15T14:00:24Z",
    claims: [
      {
        claim_id: C_IDS[0],
        text: "Conditioning generation on non-parametric dense retrieval (RAG-Sequence/RAG-Token) achieves 44.5 EM on Natural Questions vs 36.6 EM for closed-book T5-11B while substantially reducing extrinsic hallucinations (42.7% vs 7.1% human factuality preference).",
        evidence_ids: [E_IDS[0], E_IDS[1], E_IDS[2]],
        support_status: "supported",
      },
      {
        claim_id: C_IDS[1],
        text: "Adaptive retrieval and segment-level critique tokens (Retrieve, ISREL, ISSUP, ISUSE) in Self-RAG raise ASQA citation precision to 67.8% and citation recall to 71.3%, outperforming fixed-k retrieval baselines by over 15 percentage points.",
        evidence_ids: [E_IDS[3], E_IDS[4]],
        support_status: "supported",
      },
      {
        claim_id: C_IDS[2],
        text: "Multi-document LLM readers suffer a >20 percentage-point U-shaped accuracy drop when gold evidence sits in the middle of 20-passage prompts rather than at the primacy or recency boundaries.",
        evidence_ids: [E_IDS[6], E_IDS[7]],
        support_status: "supported",
      },
      {
        claim_id: C_IDS[3],
        text: "Pre-generation retrieval evaluation and decompose-then-recompose knowledge-strip filtering in CRAG improve Biography FactScore by up to +19.0 points and integrate modularly with both standard RAG and Self-RAG without retraining the generator.",
        evidence_ids: [E_IDS[8], E_IDS[9]],
        support_status: "supported",
      },
      {
        claim_id: C_IDS[4],
        text: "Self-reflective critique decoding guarantees zero hallucination across multi-hop scientific synthesis without latency overhead—partially supported because ISSUP markedly improves grounding, but candidate beam scoring adds multi-pass latency and degrades when all retrieved passages share correlated errors.",
        evidence_ids: [E_IDS[4], E_IDS[5]],
        support_status: "partial",
      },
      {
        claim_id: C_IDS[5],
        text: "Simply expanding LLM context windows to 32K+ tokens and retrieving larger top-k passage sets monotonically improves RAG faithfulness—contradicted by empirical long-context benchmarks showing persistent middle-context degradation and accuracy falling below closed-book baselines when distractors accumulate.",
        evidence_ids: [E_IDS[6], E_IDS[7]],
        support_status: "contradicted",
      },
    ],
    sections: [
      {
        heading: "Executive Summary",
        content:
          "Retrieval-Augmented Generation (RAG) grounds neural text generation in updatable non-parametric corpora, outperforming 11B-parameter closed-book models on open-domain QA while cutting extrinsic hallucinations [1]. Subsequent architectures demonstrate that passive, fixed-k retrieval is insufficient for rigorous citation faithfulness: Self-RAG introduces on-demand retrieval and segment-level reflection tokens (ISREL, ISSUP) that boost long-form citation precision and recall by >15 points [2], while Corrective RAG (CRAG) adds a lightweight pre-generation retrieval evaluator and sentence-level knowledge-strip filtering (+19.0 FactScore) [4].\n\nCritically, long-context evaluations reveal a severe U-shaped position bias (Lost in the Middle), proving that feeding 20+ uncurated passages into extended context windows degrades accuracy by >20 points [3]. High-precision hybrid reranking and active relevance filtering are therefore essential complements to reflective generation.",
        claim_ids: [C_IDS[0], C_IDS[1], C_IDS[2], C_IDS[3]],
        needs_researcher_input: false,
      },
      {
        heading: "Methodology & Study Comparison",
        content:
          "The four landmark studies intervene at distinct stages of the retrieval-synthesis pipeline:\n\n1. Foundational Marginalized RAG [1]: Lewis et al. (2020) couple DPR bi-encoder retrieval over Wikipedia with BART-large via RAG-Sequence (single latent document per sequence) and RAG-Token (per-token document marginalization), evaluated on Natural Questions, TriviaQA, Jeopardy, and FEVER.\n\n2. Post-Retrieval Self-Reflection [2]: Asai et al. (2023) train 7B/13B autoregressive LMs to interleave generation with Retrieve, ISREL, ISSUP, and ISUSE critique tokens, scoring candidate continuations via critique-guided beam search across PopQA, Biography, PubHealth, and ASQA.\n\n3. Long-Context Position Diagnostics [3]: Liu et al. (2024) systematically permutes gold passage positions across 10–30 document contexts in open-source and proprietary 4K–32K+ models to isolate primacy, middle, and recency effects.\n\n4. Pre-Generation Corrective Filtering [4]: Yan et al. (2024) place a 0.77B T5-large evaluator before any LLM generator, routing retrievals to Correct (decompose-then-recompose strips), Incorrect (web search rewrite), or Ambiguous (hybrid fusion).",
        claim_ids: [C_IDS[0], C_IDS[1], C_IDS[3]],
        needs_researcher_input: false,
      },
      {
        heading: "Synthesized Findings",
        content:
          "Across benchmarks, explicit evidence verification consistently outperforms unverified prompt concatenation. On Natural Questions, RAG-Sequence reaches 44.5 EM compared to 36.6 EM for closed-book T5-11B, and human judges prefer RAG's factuality 42.7% to 7.1% over standalone BART [1]. On long-form cited QA (ASQA), Self-RAG achieves 67.8% citation precision and 71.3% citation recall, confirming that supervising claim-to-passage support (ISSUP) directly improves citation fidelity [2].\n\nFurthermore, retrieval quality sets a hard ceiling on generator grounding. CRAG demonstrates that stripping irrelevant intra-chunk sentences before synthesis yields up to +19.0 FactScore gains on Biography and +16.9% accuracy on PubHealth, compounding gains even when paired with Self-RAG (Self-CRAG) [4]. Meanwhile, keeping retrieved context compact (top 5–10 hybrid-ranked spans) avoids the >20-point middle-context accuracy collapse documented in 20-document prompts [3].",
        claim_ids: [C_IDS[0], C_IDS[1], C_IDS[2], C_IDS[3]],
        needs_researcher_input: false,
      },
      {
        heading: "Contradictions & Open Gaps",
        content:
          "Contradicted Hypothesis — 'Longer Context Windows Replace Reranking': A widespread practitioner assumption holds that 32K–128K context windows allow dumping dozens of retrieved chunks without accuracy loss. Liu et al. (2024) directly contradict this hypothesis, showing that extended-context models exhibit the exact same U-shaped middle trough and can underperform closed-book baselines when distractor ratio rises [3].\n\nPartially Supported Hypothesis — 'Critique Tokens Alone Solve Faithfulness': While Self-RAG's ISSUP token sharply reduces unsupported claims [2], ablation evidence indicates two open gaps: (a) segment-level critique beam search multiplies inference latency, and (b) internal self-critique cannot recover when every locally retrieved passage is irrelevant or shares correlated bias—necessitating external corrective triggers like CRAG [2, 4].",
        claim_ids: [C_IDS[4], C_IDS[5]],
        needs_researcher_input: false,
      },
      {
        heading: "Limitations",
        content:
          "1. Benchmark Modality Scope: All four synthesized studies evaluate text-centric Wikipedia and web corpora; multimodal scientific figures, dense tables, and cross-supplement equations require dedicated vision-language extraction prior to indexing.\n\n2. Evaluator & Critic Calibration: Both Self-RAG's distilled critic and CRAG's T5-large evaluator can misclassify subtle methodological caveats or numerical unit mismatches in specialized biomedical and legal domains [2, 4].\n\n3. Latency vs. Verification Budget: Combining multi-round gap reflection, sentence-strip filtering, and token-level critique increases wall-clock synthesis time, motivating tiered fast/quality model orchestration.",
        claim_ids: [C_IDS[4]],
        needs_researcher_input: false,
      },
      {
        heading: "References",
        content:
          "[1] Patrick Lewis, Ethan Perez, Aleksandra Piktus, et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. DOI: 10.48550/arxiv.2005.11401 https://arxiv.org/abs/2005.11401\n\n[2] Akari Asai, Zeqiu Wu, Yizhong Wang, Avirup Sil, Hannaneh Hajishirzi (2023). Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection. DOI: 10.48550/arxiv.2310.11511 https://arxiv.org/abs/2310.11511\n\n[3] Nelson F. Liu, Kevin Lin, John Hewitt, et al. (2024). Lost in the Middle: How Language Models Use Long Contexts. DOI: 10.1162/tacl_a_00638 https://doi.org/10.1162/tacl_a_00638\n\n[4] Shi-Qi Yan, Jia-Chen Gu, Yun Zhu, Zhen-Hua Ling (2024). Corrective Retrieval Augmented Generation. DOI: 10.48550/arxiv.2401.15884 https://arxiv.org/abs/2401.15884",
        claim_ids: [],
        needs_researcher_input: false,
      },
    ],
  },
  sample_questions: [
    "Why does retrieving 20+ passages hurt accuracy in long-context LLMs?",
    "How do Self-RAG critique tokens (ISREL, ISSUP) compare to Corrective RAG (CRAG)?",
    "What is the difference between RAG-Sequence and RAG-Token in Lewis et al. (2020)?",
    "Which claims in the synthesis are contradicted or only partially supported?",
  ],
};

function normalizeShowcasePayload(raw: unknown): ShowcasePayload {
  if (!raw || typeof raw !== "object") return FALLBACK_SHOWCASE_PAYLOAD;
  const obj = raw as Record<string, unknown>;
  const evidence = Array.isArray(obj.evidence)
    ? (obj.evidence as EvidenceSpan[])
    : Array.isArray(obj.evidence_spans)
      ? (obj.evidence_spans as EvidenceSpan[])
      : FALLBACK_SHOWCASE_PAYLOAD.evidence;
  const events = Array.isArray(obj.events)
    ? (obj.events as ResearchRunEvent[])
    : Array.isArray(obj.run_events)
      ? (obj.run_events as ResearchRunEvent[])
      : FALLBACK_SHOWCASE_PAYLOAD.events;
  const sources = Array.isArray(obj.sources)
    ? (obj.sources as ResearchSource[])
    : FALLBACK_SHOWCASE_PAYLOAD.sources;
  const sampleQuestions = Array.isArray(obj.sample_questions)
    ? (obj.sample_questions as string[])
    : FALLBACK_SHOWCASE_PAYLOAD.sample_questions;

  return {
    workspace: (obj.workspace as ShowcasePayload["workspace"]) || FALLBACK_SHOWCASE_PAYLOAD.workspace,
    sources,
    evidence,
    run: (obj.run as ShowcasePayload["run"]) || FALLBACK_SHOWCASE_PAYLOAD.run,
    events,
    draft: (obj.draft as ShowcasePayload["draft"]) || FALLBACK_SHOWCASE_PAYLOAD.draft,
    sample_questions: sampleQuestions,
  };
}

function buildShortCite(source?: ResearchSource): string {
  if (!source) return "Source";
  if (SHORT_CITE_BY_SOURCE_ID[source.source_id]) {
    return SHORT_CITE_BY_SOURCE_ID[source.source_id];
  }
  const firstAuthor = source.authors?.[0]?.name?.split(" ").pop() || "Author";
  const year = source.published_at ? source.published_at.slice(0, 4) : "n.d.";
  return source.authors.length > 1 ? `${firstAuthor} et al. ${year}` : `${firstAuthor} ${year}`;
}

function clientSideAskFallback(
  question: string,
  payload: ShowcasePayload,
): ShowcaseAskResponse {
  const q = question.toLowerCase().trim();
  const terms = q
    .replace(/[^a-z0-9\s-]/g, " ")
    .split(/\s+/)
    .filter((w) => w.length > 2);

  const sourceMap = new Map(payload.sources.map((s) => [s.source_id, s]));

  // Score spans via lexical + term overlap RRF
  const scored = payload.evidence.map((span, idx) => {
    const src = sourceMap.get(span.source_id);
    const hay = `${src?.title || ""} ${span.locator.section || ""} ${span.text}`.toLowerCase();
    let score = 0;
    for (const t of terms) {
      if (hay.includes(t)) score += 2.5;
    }
    return { span, score, idx };
  });

  scored.sort((a, b) => b.score - a.score || a.idx - b.idx);
  const topSpans =
    scored[0]?.score > 0
      ? scored.slice(0, 4).map((s) => s.span)
      : [payload.evidence[6], payload.evidence[4], payload.evidence[8], payload.evidence[1]].filter(
          Boolean,
        );

  const hasMiddle = /(middle|position|long context|long-context|20|u-shaped|window)/.test(q);
  const hasSelfRag = /(self-rag|self rag|reflection|issup|isrel|critique)/.test(q);
  const hasCrag = /(crag|corrective|evaluator|strip|yan)/.test(q);
  const hasLewis = /(rag-sequence|rag-token|lewis|dpr|bart|marginaliz)/.test(q);
  const hasContradiction = /(contradict|partial|unsupported|limitation|gap|latency)/.test(q);

  let answer = "";
  let focusSpanIds: string[] | null = null;

  if (hasSelfRag && hasCrag) {
    focusSpanIds = [E_IDS[8], E_IDS[9], E_IDS[3], E_IDS[4]];
    answer =
      "Self-RAG and Corrective RAG (CRAG) address retrieval noise at complementary stages of the pipeline:\n\n" +
      "• Pre-Generation Filtering (CRAG): Interposes a lightweight 0.77B T5-large retrieval evaluator before synthesis to classify chunks as Correct (sentence-strip filtering), Incorrect (rewritten web search), or Ambiguous [Yan et al. 2024, p. 3], yielding up to +19.0 FactScore gains on Biography without retraining the LLM [Yan et al. 2024, p. 6].\n\n" +
      "• In-Generation Reflection (Self-RAG): Trains the generator to emit Retrieve, ISREL, ISSUP, and ISUSE critique tokens during segment-level beam search, raising ASQA citation precision to 67.8% and recall to 71.3% [Asai et al. 2023, p. 3] [Asai et al. 2023, p. 6].";
  } else if (hasMiddle) {
    focusSpanIds = [E_IDS[6], E_IDS[7], E_IDS[9]];
    answer =
      "Retrieving 20+ passages into long context windows triggers a pronounced U-shaped position bias (Lost in the Middle): language models accurately extract answers at the primacy or recency boundaries, but accuracy drops by more than 20 percentage points when gold evidence sits in the middle [Liu et al. 2024, p. 4].\n\n" +
      "Scaling context windows to 16K–32K+ tokens does not eliminate this trough—excess distractors dilute reader attention and can depress multi-document QA below closed-book baselines [Liu et al. 2024, p. 8]. Compact hybrid RRF reranking (5–10 spans) paired with sentence-strip filtering [Yan et al. 2024, p. 6] preserves citation fidelity.";
  } else if (hasLewis) {
    focusSpanIds = [E_IDS[0], E_IDS[1], E_IDS[2]];
    answer =
      "In Lewis et al. (2020), both architectures couple a Dense Passage Retrieval (DPR) bi-encoder over Wikipedia with a BART-large generator, differing in latent document marginalization:\n\n" +
      "• RAG-Sequence conditions the entire generated output sequence on the same retrieved document across top-K passages [Lewis et al. 2020, p. 2].\n" +
      "• RAG-Token marginalizes per target token, allowing facts from distinct documents to combine within one response [Lewis et al. 2020, p. 2].\n\n" +
      "RAG-Sequence achieves 44.5 EM on Natural Questions vs 36.6 EM for closed-book T5-11B [Lewis et al. 2020, p. 5] and is preferred for factuality in 42.7% vs 7.1% of human evaluations [Lewis et al. 2020, p. 7].";
  } else if (hasContradiction) {
    focusSpanIds = [E_IDS[6], E_IDS[7], E_IDS[4], E_IDS[5]];
    answer =
      "The deterministic claim audit flags one contradicted claim and one partially supported claim:\n\n" +
      "• Contradicted: 'Expanding context windows to 32K+ and increasing top-k monotonically improves RAG faithfulness' — refuted by Liu et al. (2024), showing >20-point middle-context drops and sub-closed-book accuracy under high distractor loads [Liu et al. 2024, p. 4] [Liu et al. 2024, p. 8].\n\n" +
      "• Partially Supported: 'Self-reflective critique decoding eliminates hallucinations without cost' — ISSUP lifts citation precision to 67.8% [Asai et al. 2023, p. 6], but candidate beam search adds multi-pass latency and degrades when all retrieved passages share correlated errors [Asai et al. 2023, p. 9].";
  } else if (hasSelfRag) {
    focusSpanIds = [E_IDS[3], E_IDS[4], E_IDS[5]];
    answer =
      "Self-RAG trains an autoregressive LM to adaptively retrieve and critique generated segments using Retrieve, ISREL, ISSUP, and ISUSE reflection tokens [Asai et al. 2023, p. 3]. Weighting beam search by ISSUP and ISREL boosts ASQA citation precision to 67.8% and recall to 71.3% [Asai et al. 2023, p. 6], though multi-passage beam scoring adds latency overhead [Asai et al. 2023, p. 9].";
  } else if (hasCrag) {
    focusSpanIds = [E_IDS[8], E_IDS[9]];
    answer =
      "Corrective RAG (CRAG) places a 0.77B T5-large retrieval evaluator ahead of generation to trigger Correct, Incorrect, or Ambiguous routing actions [Yan et al. 2024, p. 3]. Decompose-then-recompose sentence-strip filtering delivers +19.0 FactScore on Biography and +16.9% on PubHealth without fine-tuning the generator [Yan et al. 2024, p. 6].";
  }

  const chosenSpans = focusSpanIds
    ? focusSpanIds
        .map((id) => payload.evidence.find((e) => e.evidence_id === id))
        .filter((x): x is EvidenceSpan => Boolean(x))
    : topSpans;

  if (!answer) {
    answer =
      "Based on hybrid lexical + Reciprocal Rank Fusion retrieval across the 4-study corpus:\n\n" +
      chosenSpans
        .map((sp) => {
          const cite = buildShortCite(sourceMap.get(sp.source_id));
          return `• ${sp.text} [${cite}, p. ${sp.locator.page || 1}]`;
        })
        .join("\n\n");
  }

  const seen = new Set<string>();
  const citations: CitationItem[] = [];
  for (const sp of chosenSpans) {
    const src = sourceMap.get(sp.source_id);
    const page = sp.locator.page || 1;
    const key = `${sp.source_id}:${page}`;
    if (seen.has(key)) continue;
    seen.add(key);
    citations.push({
      document_id: sp.source_id,
      source_id: sp.source_id,
      filename: buildShortCite(src),
      page,
      section: sp.locator.section || null,
      text: sp.text,
    });
  }

  return {
    answer,
    citations,
    evidence_spans: chosenSpans,
    mode: "client_hybrid_rrf_zero_token",
  };
}

function buildExportPreviewText(payload: ShowcasePayload, format: ExportFormat): string {
  const { draft, sources } = payload;
  if (format === "markdown") {
    const lines: string[] = [
      `# ${draft.title}`,
      "",
      `> **SYNQRA Scholar Verified Synthesis** · Version ${draft.version} · Status: \`${draft.review_status}\` · Claims Audited: ${draft.claims.length}`,
      "",
    ];
    for (const sec of draft.sections) {
      lines.push(`## ${sec.heading}`, "", sec.content, "");
    }
    return lines.join("\n");
  }

  if (format === "bibtex") {
    return sources
      .map((src, idx) => {
        const firstAuthorLast =
          src.authors?.[0]?.name?.split(" ").pop()?.toLowerCase() || `ref${idx + 1}`;
        const year = src.published_at ? src.published_at.slice(0, 4) : "2024";
        const key = `${firstAuthorLast}${year}rag${idx + 1}`;
        const authorsStr = src.authors.map((a) => a.name).join(" and ");
        return [
          `@article{${key},`,
          `  title     = {${src.title}},`,
          `  author    = {${authorsStr}},`,
          `  journal   = {${src.publisher || "arXiv preprint"}},`,
          `  year      = {${year}},`,
          src.doi ? `  doi       = {${src.doi}},` : null,
          src.canonical_url ? `  url       = {${src.canonical_url}}` : null,
          `}`,
        ]
          .filter(Boolean)
          .join("\n");
      })
      .join("\n\n");
  }

  if (format === "latex") {
    const bodySections = draft.sections
      .filter((s) => s.heading !== "References")
      .map(
        (s) =>
          `\\section{${s.heading}}\n${s.content
            .replace(/%/g, "\\%")
            .replace(/&/g, "\\&")
            .replace(/>/g, "$>$")}`,
      )
      .join("\n\n");

    return [
      "\\documentclass[11pt,a4paper]{article}",
      "\\usepackage[utf8]{inputenc}",
      "\\usepackage[margin=1in]{geometry}",
      "\\usepackage{hyperref}",
      "\\usepackage{booktabs}",
      "",
      `\\title{${draft.title.replace(/&/g, "\\&")}}`,
      "\\author{Generated \\& Deterministically Audited via SYNQRA Scholar}",
      "\\date{January 2026}",
      "",
      "\\begin{document}",
      "\\maketitle",
      "",
      bodySections,
      "",
      "\\begin{thebibliography}{9}",
      ...sources.map((src, idx) => {
        const year = src.published_at ? src.published_at.slice(0, 4) : "2024";
        const authors = src.authors.map((a) => a.name).join(", ");
        return `\\bibitem{ref${idx + 1}} ${authors} (${year}). \\textit{${src.title.replace(/&/g, "\\&")}}. DOI: \\href{https://doi.org/${src.doi}}{${src.doi}}.`;
      }),
      "\\end{thebibliography}",
      "\\end{document}",
    ].join("\n");
  }

  // DOCX structured preview summary
  return [
    "DOCX Publication Package Structure (OpenXML .docx)",
    "==================================================",
    `Title Style:       ${draft.title}`,
    `Review Gate:       APPROVED (6/6 Claims Deterministically Bound)`,
    `Embedded Sections: ${draft.sections.map((s) => s.heading).join(" · ")}`,
    `Bibliography:      4 DOI-linked scholarly records`,
    "",
    "Click 'Download File' above to stream the compiled binary .docx manuscript",
    "from GET /api/v1/public/showcase/export?output_format=docx.",
  ].join("\n");
}

export default function ShowcaseDemoPage() {
  const [payload, setPayload] = useState<ShowcasePayload>(FALLBACK_SHOWCASE_PAYLOAD);
  const [backendLive, setBackendLive] = useState<boolean>(false);
  const [activeTab, setActiveTab] = useState<DemoTab>("verifier");

  // Tab 1: Claim <-> Evidence Verifier state
  const [claimFilter, setClaimFilter] = useState<ClaimFilter>("all");
  const [selectedClaimId, setSelectedClaimId] = useState<string>(C_IDS[0]);
  const [showAllSpans, setShowAllSpans] = useState<boolean>(false);

  // Tab 2: Agentic Run Replay state
  const [activeEventIdx, setActiveEventIdx] = useState<number>(3); // Start on GapReflector Round 1!
  const [autoReplaying, setAutoReplaying] = useState<boolean>(false);

  // Tab 3: Instant Cited Q&A state
  const [questionInput, setQuestionInput] = useState<string>("");
  const [qaLoading, setQaLoading] = useState<boolean>(false);
  const [qaResult, setQaResult] = useState<ShowcaseAskResponse>(() =>
    clientSideAskFallback(FALLBACK_SHOWCASE_PAYLOAD.sample_questions[0], FALLBACK_SHOWCASE_PAYLOAD),
  );
  const [activeAskedQuestion, setActiveAskedQuestion] = useState<string>(
    FALLBACK_SHOWCASE_PAYLOAD.sample_questions[0],
  );
  const [highlightedQaSpanKey, setHighlightedQaSpanKey] = useState<string | null>(null);

  // Tab 4: Export state
  const [exportFormat, setExportFormat] = useState<ExportFormat>("latex");
  const [copiedExport, setCopiedExport] = useState<boolean>(false);
  const [exportNotice, setExportNotice] = useState<string | null>(null);

  // Background hydrate from live backend (instant 0ms render already active)
  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const liveData = await api.getShowcase();
        if (!mounted) return;
        const normalized = normalizeShowcasePayload(liveData);
        setPayload(normalized);
        setBackendLive(true);
        if (normalized.draft.claims[0]) {
          setSelectedClaimId((prev) =>
            normalized.draft.claims.some((c) => c.claim_id === prev)
              ? prev
              : normalized.draft.claims[0].claim_id,
          );
        }
      } catch {
        if (mounted) setBackendLive(false);
      }
    })();
    return () => {
      mounted = false;
    };
  }, []);

  // Auto-replay timer for Tab 2
  useEffect(() => {
    if (!autoReplaying || activeTab !== "replay") return;
    const timer = window.setInterval(() => {
      setActiveEventIdx((prev) => {
        if (prev + 1 >= payload.events.length) {
          setAutoReplaying(false);
          return 0;
        }
        playForensicTone("tick");
        return prev + 1;
      });
    }, 1850);
    return () => window.clearInterval(timer);
  }, [autoReplaying, activeTab, payload.events.length]);

  const sourceById = useMemo(
    () => new Map(payload.sources.map((s) => [s.source_id, s])),
    [payload.sources],
  );

  const claimCounts = useMemo(() => {
    const claims = payload.draft.claims;
    return {
      all: claims.length,
      supported: claims.filter((c) => c.support_status === "supported").length,
      partial: claims.filter((c) => c.support_status === "partial").length,
      contradicted: claims.filter((c) => c.support_status === "contradicted").length,
    };
  }, [payload.draft.claims]);

  const filteredClaims = useMemo(() => {
    if (claimFilter === "all") return payload.draft.claims;
    return payload.draft.claims.filter((c) => c.support_status === claimFilter);
  }, [payload.draft.claims, claimFilter]);

  const selectedClaim: ResearchClaim | undefined = useMemo(
    () =>
      payload.draft.claims.find((c) => c.claim_id === selectedClaimId) ||
      filteredClaims[0] ||
      payload.draft.claims[0],
    [payload.draft.claims, selectedClaimId, filteredClaims],
  );

  const displayedEvidenceSpans = useMemo(() => {
    if (showAllSpans || !selectedClaim) return payload.evidence;
    const idSet = new Set(selectedClaim.evidence_ids);
    return payload.evidence.filter((e) => idSet.has(e.evidence_id));
  }, [payload.evidence, selectedClaim, showAllSpans]);

  const handleAskQuestion = async (qText: string) => {
    const trimmed = qText.trim();
    if (!trimmed) return;
    setActiveAskedQuestion(trimmed);
    setHighlightedQaSpanKey(null);
    setQaLoading(true);
    try {
      const liveResp = await api.askShowcase(trimmed);
      setQaResult(liveResp);
      setBackendLive(true);
    } catch {
      const localResp = clientSideAskFallback(trimmed, payload);
      setQaResult(localResp);
    } finally {
      setQaLoading(false);
    }
  };

  const exportPreviewCode = useMemo(
    () => buildExportPreviewText(payload, exportFormat),
    [payload, exportFormat],
  );

  const handleCopyExport = async () => {
    try {
      await navigator.clipboard.writeText(exportPreviewCode);
      setCopiedExport(true);
      window.setTimeout(() => setCopiedExport(false), 2000);
    } catch {
      setExportNotice("Clipboard permission denied by browser.");
    }
  };

  const handleDownloadExport = async (fmt: ExportFormat) => {
    setExportNotice(null);
    const url = api.getShowcaseExportUrl(fmt);
    try {
      const resp = await fetch(url);
      if (resp.ok) {
        const blob = await resp.blob();
        const ext = { markdown: "md", latex: "tex", bibtex: "bib", docx: "docx" }[fmt];
        const dlUrl = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = dlUrl;
        a.download = `synqra-rag-faithfulness-synthesis.${ext}`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(dlUrl);
        return;
      }
    } catch {
      // Fall through to client-side zero-dependency download
    }

    if (fmt === "docx") {
      // Fallback: download clean Rich Text / Word-compatible document when backend is offline
      const mdContent = buildExportPreviewText(payload, "markdown");
      const blob = new Blob([mdContent], { type: "text/markdown;charset=utf-8" });
      const dlUrl = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = dlUrl;
      a.download = "synqra-rag-faithfulness-synthesis.md";
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(dlUrl);
      setExportNotice(
        "Backend API is currently offline; downloaded the full Markdown manuscript locally (connect API for binary OpenXML .docx).",
      );
      return;
    }

    const extMap = { markdown: "md", latex: "tex", bibtex: "bib" } as const;
    const textContent = buildExportPreviewText(payload, fmt);
    const blob = new Blob([textContent], { type: "text/plain;charset=utf-8" });
    const dlUrl = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = dlUrl;
    a.download = `synqra-rag-faithfulness-synthesis.${extMap[fmt]}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(dlUrl);
  };

  const renderInlineMarkdown = (segment: string) => {
    const tokens = segment.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g);
    return tokens.map((tok, i) => {
      if (tok.startsWith("**") && tok.endsWith("**") && tok.length > 4) {
        return (
          <strong key={i} className="font-semibold text-slate-50">
            {tok.slice(2, -2)}
          </strong>
        );
      }
      if (tok.startsWith("`") && tok.endsWith("`") && tok.length > 2) {
        return (
          <code
            key={i}
            className="rounded border border-slate-700/80 bg-slate-900 px-1 py-0.5 font-mono text-[11px] text-sky-300"
          >
            {tok.slice(1, -1)}
          </code>
        );
      }
      if (tok.startsWith("*") && tok.endsWith("*") && tok.length > 2) {
        return (
          <em key={i} className="italic text-slate-200">
            {tok.slice(1, -1)}
          </em>
        );
      }
      return <React.Fragment key={i}>{tok}</React.Fragment>;
    });
  };

  const renderAnswerWithClickablePills = (text: string) => {
    // Match citations like [Liu et al. 2024, p. 4] or [Asai et al. 2023, p. 3; Asai et al. 2023, p. 6]
    const parts = text.split(/(\[[A-Z][^\]]*?p\.\s*\d+[^\]]*\])/g);
    return parts.map((part, idx) => {
      if (part.startsWith("[") && part.endsWith("]") && part.includes("p.")) {
        const inner = part.slice(1, -1);
        const segments = inner.split(";").map((s) => s.trim());
        return (
          <span key={idx} className="inline-flex flex-wrap gap-1 mx-1 align-baseline">
            {segments.map((seg, sIdx) => (
              <button
                key={sIdx}
                type="button"
                onClick={() => setHighlightedQaSpanKey(seg)}
                className="inline-flex items-center rounded border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[11px] font-medium text-emerald-300 hover:bg-emerald-500/25 cursor-pointer"
              >
                [{seg}]
              </button>
            ))}
          </span>
        );
      }
      return <React.Fragment key={idx}>{renderInlineMarkdown(part)}</React.Fragment>;
    });
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      <PublicNavbar />

      <main className="flex-1">
        {/* ==================== SHOWCASE HEADER ==================== */}
        <section className="relative overflow-hidden border-b border-slate-800/80 bg-slate-900/35">
          <div
            aria-hidden="true"
            className={`pointer-events-none absolute inset-0 transition-all duration-700 ${
              selectedClaim?.support_status === "contradicted" && activeTab === "verifier"
                ? "synqra-crown-crimson"
                : "synqra-crown-emerald"
            }`}
          />
          <div className="relative mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
            <div className="flex flex-col justify-between gap-6 lg:flex-row lg:items-end">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center gap-1.5 rounded border border-emerald-500/35 bg-emerald-500/10 px-2.5 py-0.5 font-mono text-xs text-emerald-300">
                    <Sparkles className="h-3 w-3" />
                    Zero-Token Interactive Showcase
                  </span>
                  <span className="rounded border border-slate-800 bg-slate-900 px-2.5 py-0.5 font-mono text-xs text-slate-300">
                    {backendLive ? "Live API Connected · 0 Tokens" : "Instant Local Corpus · 0ms"}
                  </span>
                </div>

                <h1 className="mt-3 font-display text-3xl text-slate-50 sm:text-4xl">
                  {payload.draft.title}
                </h1>
                <p className="mt-2 max-w-3xl text-sm text-slate-400">
                  Research Question:{" "}
                  <span className="italic text-slate-200">&ldquo;{payload.run.question}&rdquo;</span>
                </p>
              </div>

              {/* Corpus Summary Badges */}
              <div className="flex flex-wrap items-center gap-3">
                <div className="rounded-lg border border-slate-800 bg-slate-950/80 px-3.5 py-2 text-center">
                  <div className="font-mono text-base font-semibold text-slate-100">
                    {payload.sources.length}
                  </div>
                  <div className="text-[11px] text-slate-400">OA Papers</div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/80 px-3.5 py-2 text-center">
                  <div className="font-mono text-base font-semibold text-emerald-300">
                    {payload.evidence.length}
                  </div>
                  <div className="text-[11px] text-slate-400">Page Spans</div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/80 px-3.5 py-2 text-center">
                  <div className="font-mono text-base font-semibold text-sky-300">
                    {payload.draft.claims.length}
                  </div>
                  <div className="text-[11px] text-slate-400">Verified Claims</div>
                </div>
                <Link
                  to="/app"
                  className="inline-flex items-center gap-1.5 rounded-md bg-emerald-500 px-4 py-2.5 text-xs font-semibold text-slate-950 hover:bg-emerald-400"
                >
                  <span>Run on Your Own Topic</span>
                  <ArrowUpRight className="h-3.5 w-3.5" />
                </Link>
              </div>
            </div>

            {/* 4-Panel Interactive Switcher */}
            <div
              role="tablist"
              aria-label="Interactive showcase panels"
              className="mt-7 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4"
            >
              {[
                {
                  id: "verifier" as DemoTab,
                  label: "1. Claim ↔ Evidence Verifier",
                  sub: "Audit supported, partial & contradicted claims",
                  icon: CheckCircle2,
                },
                {
                  id: "replay" as DemoTab,
                  label: "2. Agentic Run Replay Trace",
                  sub: "7-step multi-agent timeline & GapReflector",
                  icon: GitBranch,
                },
                {
                  id: "qa" as DemoTab,
                  label: "3. Cited Q&A Sandbox (0 Tokens)",
                  sub: "Hybrid RRF search with [Author, p. N] pills",
                  icon: MessageSquareQuote,
                },
                {
                  id: "export" as DemoTab,
                  label: "4. 1-Click Export Preview",
                  sub: "LaTeX, BibTeX, Markdown & DOCX output",
                  icon: FileCode2,
                },
              ].map((tab) => {
                const Icon = tab.icon;
                const active = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    role="tab"
                    aria-selected={active}
                    type="button"
                    onClick={() => {
                      setActiveTab(tab.id);
                      playForensicTone("tick");
                    }}
                    className={`flex items-start gap-3 rounded-lg border p-3.5 text-left transition-colors cursor-pointer ${
                      active
                        ? "border-emerald-500/60 bg-slate-900 text-slate-50 shadow-sm"
                        : "border-slate-800/90 bg-slate-950/60 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                    }`}
                  >
                    <Icon
                      className={`mt-0.5 h-4 w-4 shrink-0 ${
                        active ? "text-emerald-400" : "text-slate-500"
                      }`}
                    />
                    <div>
                      <div className="text-xs font-semibold">{tab.label}</div>
                      <div className="mt-0.5 text-[11px] text-slate-400">{tab.sub}</div>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        </section>

        {/* ==================== PANEL CONTENT ==================== */}
        <section className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
          {/* -------------------- TAB 1: CLAIM <-> EVIDENCE VERIFIER -------------------- */}
          {activeTab === "verifier" && (
            <div className="space-y-6">
              {/* Filter Bar */}
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-800/90 bg-slate-900/50 px-4 py-3">
                <div className="flex items-center gap-2 text-xs text-slate-300">
                  <Filter className="h-3.5 w-3.5 text-emerald-400" />
                  <span>
                    Click any synthesized claim card to inspect its exact primary-source page spans
                    and character offsets.
                  </span>
                </div>

                <div className="flex flex-wrap items-center gap-1.5">
                  {(
                    [
                      { id: "all", label: `All (${claimCounts.all})`, tone: "slate" },
                      {
                        id: "supported",
                        label: `Supported (${claimCounts.supported})`,
                        tone: "emerald",
                      },
                      { id: "partial", label: `Partial (${claimCounts.partial})`, tone: "amber" },
                      {
                        id: "contradicted",
                        label: `Contradicted (${claimCounts.contradicted})`,
                        tone: "rose",
                      },
                    ] as const
                  ).map((f) => {
                    const active = claimFilter === f.id;
                    const activeStyles = {
                      slate: "border-slate-500 bg-slate-800 text-slate-100",
                      emerald: "border-emerald-500/50 bg-emerald-500/20 text-emerald-200",
                      amber: "border-amber-500/50 bg-amber-500/20 text-amber-200",
                      rose: "border-rose-500/50 bg-rose-500/20 text-rose-200",
                    }[f.tone];

                    return (
                      <button
                        key={f.id}
                        type="button"
                        onClick={() => {
                          setClaimFilter(f.id);
                          setShowAllSpans(false);
                          const nextList =
                            f.id === "all"
                              ? payload.draft.claims
                              : payload.draft.claims.filter((c) => c.support_status === f.id);
                          if (nextList[0]) {
                            setSelectedClaimId(nextList[0].claim_id);
                          }
                        }}
                        className={`rounded-md border px-2.5 py-1 font-mono text-xs transition-colors cursor-pointer ${
                          active
                            ? activeStyles
                            : "border-slate-800 bg-slate-950 text-slate-400 hover:text-slate-200"
                        }`}
                      >
                        {f.label}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-12">
                {/* Left 7 Cols: Filtered Claims + Full Literature Review Manuscript */}
                <div className="lg:col-span-7 space-y-6">
                  {/* Filtered Interactive Claim Audit Cards */}
                  <div className="rounded-xl border border-slate-800/90 bg-slate-900/45 overflow-hidden">
                    <div className="flex items-center justify-between border-b border-slate-800/80 bg-slate-950/60 px-5 py-3">
                      <h2 className="text-xs font-semibold text-slate-200">
                        Deterministic Claim Verification Ledger ({filteredClaims.length})
                      </h2>
                      <span className="font-mono text-[11px] text-slate-400">
                        Select a claim &rarr;
                      </span>
                    </div>

                    <div className="divide-y divide-slate-800/70">
                      {filteredClaims.map((claim) => {
                        const isSelected = selectedClaim?.claim_id === claim.claim_id;
                        const claimIndex =
                          payload.draft.claims.findIndex((c) => c.claim_id === claim.claim_id) + 1;
                        return (
                          <button
                            key={claim.claim_id}
                            type="button"
                            onClick={() => {
                              setSelectedClaimId(claim.claim_id);
                              setShowAllSpans(false);
                            }}
                            className={`w-full p-4 text-left transition-colors cursor-pointer ${
                              isSelected
                                ? "bg-slate-800/65 border-l-2 border-l-emerald-400"
                                : "hover:bg-slate-900/70"
                            }`}
                          >
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <div className="flex items-center gap-2">
                                <span className="font-mono text-xs text-slate-400">
                                  Claim #{claimIndex}
                                </span>
                                <ClaimStatusBadge status={claim.support_status} />
                              </div>
                              <span className="font-mono text-[11px] text-slate-400">
                                {claim.evidence_ids.length} bound{" "}
                                {claim.evidence_ids.length === 1 ? "span" : "spans"}
                              </span>
                            </div>
                            <p className="mt-2 text-sm leading-relaxed text-slate-200">
                              {claim.text}
                            </p>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {/* Multi-Section Manuscript Folio */}
                  <article className="rounded-xl border border-slate-800/90 bg-slate-900/40 p-6 sm:p-8 space-y-7">
                    <div className="flex items-center justify-between border-b border-slate-800 pb-4">
                      <div>
                        <span className="font-mono text-xs text-emerald-400">
                          Synthesized Manuscript · v{payload.draft.version}
                        </span>
                        <h2 className="mt-1 font-display text-2xl text-slate-50">
                          {payload.draft.title}
                        </h2>
                      </div>
                      <span className="rounded border border-emerald-500/35 bg-emerald-500/10 px-2.5 py-1 font-mono text-xs text-emerald-300">
                        review_status: {payload.draft.review_status}
                      </span>
                    </div>

                    {payload.draft.sections.map((section) => (
                      <div
                        key={section.heading}
                        className="space-y-3 border-b border-slate-800/60 pb-6 last:border-b-0 last:pb-0"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <h3 className="font-display text-2xl text-slate-100">
                            {section.heading}
                          </h3>
                          {section.claim_ids.length > 0 && (
                            <div className="flex flex-wrap gap-1">
                              {section.claim_ids.map((cid) => {
                                const cObj = payload.draft.claims.find((c) => c.claim_id === cid);
                                if (!cObj) return null;
                                const cNum =
                                  payload.draft.claims.findIndex((c) => c.claim_id === cid) + 1;
                                const active = selectedClaim?.claim_id === cid;
                                return (
                                  <button
                                    key={cid}
                                    type="button"
                                    onClick={() => {
                                      setSelectedClaimId(cid);
                                      setShowAllSpans(false);
                                    }}
                                    className={`rounded border px-2 py-0.5 font-mono text-[11px] transition-colors cursor-pointer ${
                                      active
                                        ? "border-emerald-400 bg-emerald-500/20 text-emerald-200"
                                        : "border-slate-700 bg-slate-950 text-slate-300 hover:border-slate-600"
                                    }`}
                                  >
                                    Claim #{cNum}
                                  </button>
                                );
                              })}
                            </div>
                          )}
                        </div>

                        <div className="space-y-3 text-sm leading-relaxed text-slate-300 whitespace-pre-line">
                          {section.content}
                        </div>
                      </div>
                    ))}
                  </article>
                </div>

                {/* Right 5 Cols: Sticky Bound EvidenceSpan Cards */}
                <div className="lg:col-span-5 lg:sticky lg:top-20 space-y-4">
                  <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 p-4 sm:p-5">
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
                      <div>
                        <span className="font-mono text-[11px] text-emerald-400">
                          Primary-Source Span Inspector
                        </span>
                        <h3 className="text-sm font-semibold text-slate-100">
                          {showAllSpans
                            ? `All Workspace Evidence Spans (${payload.evidence.length})`
                            : `Spans Bound to Selected Claim (${displayedEvidenceSpans.length})`}
                        </h3>
                      </div>
                      <button
                        type="button"
                        onClick={() => setShowAllSpans((prev) => !prev)}
                        className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1 font-mono text-[11px] text-slate-300 hover:border-slate-600 cursor-pointer"
                      >
                        {showAllSpans ? "Filter by Claim" : `View All (${payload.evidence.length})`}
                      </button>
                    </div>

                    {selectedClaim && !showAllSpans && (
                      <div className="mt-3 rounded-lg border border-slate-800 bg-slate-950/80 p-3">
                        <div className="flex items-center justify-between">
                          <ClaimStatusBadge status={selectedClaim.support_status} />
                          <span className="font-mono text-[10px] text-slate-500">
                            {selectedClaim.claim_id}
                          </span>
                        </div>
                        <p className="mt-2 text-xs leading-relaxed text-slate-300">
                          {selectedClaim.text}
                        </p>
                      </div>
                    )}

                    <div className="mt-4 space-y-3 max-h-[68vh] overflow-y-auto pr-1">
                      {displayedEvidenceSpans.map((span) => {
                        const source = sourceById.get(span.source_id);
                        const shortCite = buildShortCite(source);
                        const start = span.locator.start_offset ?? 0;
                        const end = span.locator.end_offset ?? 600;
                        const barLeft = Math.min(75, Math.round((start / 1000) * 100));
                        const barWidth = Math.max(15, Math.min(100 - barLeft, Math.round(((end - start) / 1000) * 100)));

                        return (
                          <div
                            key={span.evidence_id}
                            className="rounded-lg border border-emerald-500/35 bg-slate-950/90 p-4 shadow-sm"
                          >
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="font-mono text-xs font-semibold text-emerald-300">
                                {shortCite}
                              </span>
                              <span className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-[11px] text-slate-200">
                                [p. {span.locator.page ?? 1} · {start}–{end}]
                              </span>
                            </div>

                            {span.locator.section && (
                              <div className="mt-1.5 font-mono text-[11px] text-sky-300">
                                § {span.locator.section}
                              </div>
                            )}

                            <blockquote className="mt-2.5 border-l-2 border-emerald-500/60 pl-3 text-xs leading-relaxed text-slate-200">
                              &ldquo;{span.text}&rdquo;
                            </blockquote>

                            {/* Page Character Offset Indicator */}
                            <div className="mt-3">
                              <div className="flex items-center justify-between font-mono text-[10px] text-slate-500 mb-1">
                                <span>Page {span.locator.page ?? 1} char offset</span>
                                <span>
                                  {span.modality.toUpperCase()} ·{" "}
                                  {Math.round((span.confidence ?? 0.96) * 100)}% conf
                                </span>
                              </div>
                              <div className="relative h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
                                <div
                                  className="absolute top-0 bottom-0 rounded-full bg-emerald-400/80"
                                  style={{ left: `${barLeft}%`, width: `${barWidth}%` }}
                                />
                              </div>
                            </div>

                            {/* Source Metadata & DOI Link */}
                            {source && (
                              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-2.5 text-[11px] text-slate-400">
                                <span className="truncate max-w-[230px]" title={source.title}>
                                  {source.title}
                                </span>
                                <div className="flex items-center gap-2">
                                  {source.doi && (
                                    <a
                                      href={`https://doi.org/${source.doi}`}
                                      target="_blank"
                                      rel="noopener noreferrer"
                                      className="inline-flex items-center gap-1 font-mono text-[10px] text-emerald-300 hover:underline"
                                    >
                                      <span>DOI:{source.doi}</span>
                                      <ExternalLink className="h-2.5 w-2.5" />
                                    </a>
                                  )}
                                  {source.open_access_url && (
                                    <a
                                      href={source.open_access_url}
                                      target="_blank"
                                      rel="noopener noreferrer"
                                      className="inline-flex items-center gap-1 rounded bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-slate-300 hover:text-white border border-slate-800"
                                    >
                                      <span>PDF</span>
                                      <ArrowUpRight className="h-2.5 w-2.5" />
                                    </a>
                                  )}
                                </div>
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* -------------------- TAB 2: AGENTIC RUN REPLAY TRACE -------------------- */}
          {activeTab === "replay" && (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
              {/* Left 5 Cols: Stepper Rail */}
              <div className="lg:col-span-5 rounded-xl border border-slate-800/90 bg-slate-900/50 p-5">
                <div className="flex items-center justify-between border-b border-slate-800 pb-3.5">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-100">
                      Recorded Multi-Agent Timeline
                    </h2>
                    <p className="text-xs text-slate-400">
                      24.0s total runtime · {payload.run.reflection_rounds} reflection rounds
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => setAutoReplaying((prev) => !prev)}
                    className={`inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-xs font-medium cursor-pointer ${
                      autoReplaying
                        ? "border-amber-500/40 bg-amber-500/15 text-amber-200"
                        : "border-emerald-500/40 bg-emerald-500/15 text-emerald-200"
                    }`}
                  >
                    {autoReplaying ? (
                      <>
                        <Pause className="h-3.5 w-3.5" />
                        <span>Pause</span>
                      </>
                    ) : (
                      <>
                        <Play className="h-3.5 w-3.5" />
                        <span>Auto-Step</span>
                      </>
                    )}
                  </button>
                </div>

                <ol className="mt-4 space-y-2">
                  {payload.events.map((ev, idx) => {
                    const active = idx === activeEventIdx;
                    const agentName =
                      typeof ev.payload.agent === "string" ? ev.payload.agent : ev.event_type;
                    const secondsOffset = idx === 0 ? "+0s" : `+${[0, 3, 9, 15, 19, 23, 24][idx] ?? idx * 4}s`;
                    return (
                      <li key={ev.event_id}>
                        <button
                          type="button"
                          onClick={() => {
                            setAutoReplaying(false);
                            setActiveEventIdx(idx);
                          }}
                          className={`w-full rounded-lg border p-3 text-left transition-colors cursor-pointer ${
                            active
                              ? "border-sky-500/60 bg-sky-950/25 text-slate-50"
                              : "border-slate-800/80 bg-slate-950/60 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                          }`}
                        >
                          <div className="flex items-center justify-between font-mono text-xs">
                            <span className={active ? "text-sky-300 font-semibold" : "text-slate-300"}>
                              {idx + 1}. {agentName}
                            </span>
                            <span className="text-[11px] text-slate-500">{secondsOffset}</span>
                          </div>
                          <div className="mt-1 font-mono text-[11px] text-slate-400">
                            event: {ev.event_type}
                          </div>
                        </button>
                      </li>
                    );
                  })}
                </ol>
              </div>

              {/* Right 7 Cols: Active Event Deep Inspector */}
              <div className="lg:col-span-7 space-y-4">
                {(() => {
                  const ev = payload.events[activeEventIdx] || payload.events[0];
                  const p = ev.payload as Record<string, unknown>;
                  return (
                    <div className="rounded-xl border border-slate-800/90 bg-slate-900/65 p-6">
                      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
                        <div>
                          <span className="font-mono text-xs text-sky-400">
                            Step {activeEventIdx + 1} of {payload.events.length} · {ev.event_type}
                          </span>
                          <h3 className="mt-1 font-display text-3xl text-slate-50">
                            {typeof p.agent === "string" ? p.agent : "Run Lifecycle State"}
                          </h3>
                        </div>

                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            disabled={activeEventIdx === 0}
                            onClick={() => setActiveEventIdx((i) => Math.max(0, i - 1))}
                            className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 disabled:opacity-40 cursor-pointer"
                          >
                            <ChevronLeft className="h-3.5 w-3.5" />
                            <span>Prev</span>
                          </button>
                          <button
                            type="button"
                            disabled={activeEventIdx >= payload.events.length - 1}
                            onClick={() =>
                              setActiveEventIdx((i) => Math.min(payload.events.length - 1, i + 1))
                            }
                            className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 disabled:opacity-40 cursor-pointer"
                          >
                            <span>Next</span>
                            <ChevronRight className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>

                      {/* Structured Event Highlights */}
                      <div className="mt-5 space-y-4">
                        {typeof p.message === "string" && (
                          <div className="rounded-lg border border-slate-800 bg-slate-950/75 p-4 text-sm text-slate-200">
                            {p.message}
                          </div>
                        )}

                        {Array.isArray(p.sub_questions) && (
                          <div className="rounded-lg border border-emerald-500/30 bg-emerald-950/15 p-4">
                            <div className="font-mono text-xs text-emerald-300 mb-2">
                              Generated Sub-Questions ({p.sub_questions.length})
                            </div>
                            <ul className="list-disc pl-5 space-y-1.5 text-xs text-slate-200">
                              {(p.sub_questions as string[]).map((sq) => (
                                <li key={sq}>{sq}</li>
                              ))}
                            </ul>
                          </div>
                        )}

                        {typeof p.gap_detected === "string" && (
                          <div className="rounded-lg border border-amber-500/35 bg-amber-950/20 p-4 space-y-2.5">
                            <div className="flex items-center gap-2 font-mono text-xs text-amber-300">
                              <AlertTriangle className="h-3.5 w-3.5" />
                              <span>Coverage Gap Detected by GapReflector (Round {String(p.round ?? 1)})</span>
                            </div>
                            <p className="text-xs leading-relaxed text-slate-200">
                              {p.gap_detected}
                            </p>
                            {Array.isArray(p.followup_queries) && (
                              <div className="pt-1">
                                <div className="font-mono text-[11px] text-sky-300 mb-1">
                                  Autonomous Follow-up Discovery Queries Dispatched:
                                </div>
                                <ul className="space-y-1 font-mono text-xs text-slate-300">
                                  {(p.followup_queries as string[]).map((fq) => (
                                    <li key={fq} className="rounded bg-slate-950/80 px-2.5 py-1 border border-slate-800">
                                      &rarr; &ldquo;{fq}&rdquo;
                                    </li>
                                  ))}
                                </ul>
                              </div>
                            )}
                          </div>
                        )}

                        {Array.isArray(p.providers) && (
                          <div className="flex flex-wrap gap-2">
                            {(p.providers as string[]).map((prov) => (
                              <span
                                key={prov}
                                className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1 font-mono text-xs text-emerald-300"
                              >
                                {prov}
                              </span>
                            ))}
                          </div>
                        )}

                        {/* Raw Telemetry Payload */}
                        <div>
                          <div className="font-mono text-[11px] text-slate-400 mb-1.5">
                            Persisted Event Telemetry JSON (`research_run_events` row #{ev.event_id})
                          </div>
                          <pre className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-950 p-4 font-mono text-xs text-slate-300">
                            {JSON.stringify(ev, null, 2)}
                          </pre>
                        </div>
                      </div>
                    </div>
                  );
                })()}
              </div>
            </div>
          )}

          {/* -------------------- TAB 3: INSTANT CITED Q&A SANDBOX -------------------- */}
          {activeTab === "qa" && (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
              {/* Left 7 Cols: Question Box + Sample Pills + Cited Synthesis */}
              <div className="lg:col-span-7 space-y-5">
                <div className="rounded-xl border border-slate-800/90 bg-slate-900/55 p-5">
                  <div className="flex items-center justify-between mb-3">
                    <h2 className="text-sm font-semibold text-slate-100">
                      Ask the 4-Study RAG Corpus (Zero LLM Token Cost)
                    </h2>
                    <span className="font-mono text-[11px] text-emerald-400">
                      BM25 + Dense Vector RRF (k=60)
                    </span>
                  </div>

                  {/* Sample Question Pills */}
                  <div className="flex flex-wrap gap-2 mb-4">
                    {payload.sample_questions.map((sq) => {
                      const active = activeAskedQuestion === sq;
                      return (
                        <button
                          key={sq}
                          type="button"
                          onClick={() => {
                            setQuestionInput(sq);
                            handleAskQuestion(sq);
                          }}
                          className={`rounded-md border px-3 py-1.5 text-left text-xs transition-colors cursor-pointer ${
                            active
                              ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-200"
                              : "border-slate-800 bg-slate-950/70 text-slate-300 hover:border-slate-700"
                          }`}
                        >
                          {sq}
                        </button>
                      );
                    })}
                  </div>

                  {/* Custom Question Form */}
                  <form
                    onSubmit={(e) => {
                      e.preventDefault();
                      handleAskQuestion(questionInput || activeAskedQuestion);
                    }}
                    className="flex flex-col gap-2 sm:flex-row"
                  >
                    <input
                      type="text"
                      value={questionInput}
                      onChange={(e) => setQuestionInput(e.target.value)}
                      placeholder="Ask any question about RAG-Sequence, Self-RAG ISSUP, Lost in the Middle, or CRAG..."
                      className="flex-1 rounded-md border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-slate-100 placeholder:text-slate-500 focus:border-emerald-400 focus:outline-none"
                    />
                    <button
                      type="submit"
                      disabled={qaLoading}
                      className="inline-flex items-center justify-center gap-1.5 rounded-md bg-emerald-500 px-4 py-2.5 text-xs font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-50 cursor-pointer"
                    >
                      <Send className="h-3.5 w-3.5" />
                      <span>{qaLoading ? "Retrieving..." : "Ask (0 Tokens)"}</span>
                    </button>
                  </form>
                </div>

                {/* Grounded Answer Card */}
                <div className="rounded-xl border border-slate-800/90 bg-slate-900/45 p-6">
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
                    <div>
                      <span className="font-mono text-[11px] text-slate-400">Active Query</span>
                      <h3 className="text-sm font-semibold text-slate-100">
                        {activeAskedQuestion}
                      </h3>
                    </div>
                    <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
                      {qaResult.mode}
                    </span>
                  </div>

                  <div className="mt-4 text-sm leading-relaxed text-slate-200 whitespace-pre-line">
                    {renderAnswerWithClickablePills(qaResult.answer)}
                  </div>

                  {/* Citation Pills Footer */}
                  <div className="mt-5 border-t border-slate-800 pt-3.5">
                    <div className="text-xs font-medium text-slate-400 mb-2">
                      Click any citation pill to spotlight the exact page span:
                    </div>
                    <div className="flex flex-wrap gap-2">
                      {qaResult.citations.map((cit, idx) => {
                        const label = `${cit.filename}, p. ${cit.page}`;
                        const active = highlightedQaSpanKey === label;
                        return (
                          <button
                            key={`${cit.filename}-${cit.page}-${idx}`}
                            type="button"
                            onClick={() => setHighlightedQaSpanKey(label)}
                            className={`rounded border px-2.5 py-1 font-mono text-xs transition-colors cursor-pointer ${
                              active
                                ? "border-emerald-400 bg-emerald-500/25 text-emerald-100"
                                : "border-slate-700 bg-slate-950 text-emerald-300 hover:border-emerald-500/50"
                            }`}
                          >
                            [{label}]
                          </button>
                        );
                      })}
                    </div>
                  </div>
                </div>
              </div>

              {/* Right 5 Cols: Retrieved Evidence Spans for Q&A */}
              <div className="lg:col-span-5 space-y-3">
                <div className="rounded-xl border border-slate-800/90 bg-slate-900/70 p-4 sm:p-5">
                  <div className="flex items-center justify-between border-b border-slate-800 pb-3">
                    <h3 className="text-sm font-semibold text-slate-100">
                      Top RRF Retrieved Evidence Spans ({qaResult.evidence_spans.length})
                    </h3>
                    {highlightedQaSpanKey && (
                      <button
                        type="button"
                        onClick={() => setHighlightedQaSpanKey(null)}
                        className="font-mono text-[11px] text-slate-400 hover:text-slate-200 cursor-pointer"
                      >
                        Clear highlight
                      </button>
                    )}
                  </div>

                  <div className="mt-3 space-y-3">
                    {qaResult.evidence_spans.map((span) => {
                      const src = sourceById.get(span.source_id);
                      const label = `${buildShortCite(src)}, p. ${span.locator.page ?? 1}`;
                      const isHighlighted =
                        highlightedQaSpanKey !== null &&
                        highlightedQaSpanKey.toLowerCase().includes(label.toLowerCase());

                      return (
                        <div
                          key={span.evidence_id}
                          className={`rounded-lg border p-3.5 transition-colors ${
                            isHighlighted
                              ? "border-emerald-400 bg-emerald-950/30 ring-1 ring-emerald-400/50"
                              : "border-slate-800 bg-slate-950/85"
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-mono text-xs font-semibold text-emerald-300">
                              [{label}]
                            </span>
                            <span className="font-mono text-[10px] text-slate-400">
                              [p. {span.locator.page ?? 1} · {span.locator.start_offset ?? 0}–
                              {span.locator.end_offset ?? 600}]
                            </span>
                          </div>
                          {span.locator.section && (
                            <div className="mt-1 font-mono text-[11px] text-sky-300">
                              § {span.locator.section}
                            </div>
                          )}
                          <p className="mt-2 text-xs leading-relaxed text-slate-200">
                            &ldquo;{span.text}&rdquo;
                          </p>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* -------------------- TAB 4: 1-CLICK EXPORT PREVIEW -------------------- */}
          {activeTab === "export" && (
            <div className="rounded-xl border border-slate-800/90 bg-slate-900/55 overflow-hidden">
              <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 bg-slate-950/80 px-5 py-4">
                <div className="flex flex-wrap items-center gap-2">
                  {(
                    [
                      { id: "latex", label: "LaTeX (.tex)", icon: FileCode2 },
                      { id: "bibtex", label: "BibTeX (.bib)", icon: BookOpen },
                      { id: "markdown", label: "Markdown (.md)", icon: FileText },
                      { id: "docx", label: "Word Manuscript (.docx)", icon: FileSpreadsheet },
                    ] as const
                  ).map((fmt) => {
                    const Icon = fmt.icon;
                    const active = exportFormat === fmt.id;
                    return (
                      <button
                        key={fmt.id}
                        type="button"
                        onClick={() => {
                          setExportFormat(fmt.id);
                          setExportNotice(null);
                        }}
                        className={`inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer ${
                          active
                            ? "border-emerald-500/60 bg-emerald-500/15 text-emerald-200"
                            : "border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200"
                        }`}
                      >
                        <Icon className="h-3.5 w-3.5" />
                        <span>{fmt.label}</span>
                      </button>
                    );
                  })}
                </div>

                <div className="flex items-center gap-2">
                  {exportFormat !== "docx" && (
                    <button
                      type="button"
                      onClick={handleCopyExport}
                      className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800 cursor-pointer"
                    >
                      {copiedExport ? (
                        <>
                          <Check className="h-3.5 w-3.5 text-emerald-400" />
                          <span>Copied</span>
                        </>
                      ) : (
                        <>
                          <Copy className="h-3.5 w-3.5" />
                          <span>Copy Source</span>
                        </>
                      )}
                    </button>
                  )}

                  <button
                    type="button"
                    onClick={() => handleDownloadExport(exportFormat)}
                    className="inline-flex items-center gap-1.5 rounded-md bg-emerald-500 px-4 py-1.5 text-xs font-semibold text-slate-950 hover:bg-emerald-400 cursor-pointer"
                  >
                    <Download className="h-3.5 w-3.5" />
                    <span>Download {exportFormat.toUpperCase()}</span>
                  </button>
                </div>
              </div>

              {exportNotice && (
                <div className="border-b border-slate-800 bg-amber-950/30 px-5 py-2.5 text-xs text-amber-200">
                  {exportNotice}
                </div>
              )}

              <div className="p-5">
                <div className="mb-2 flex items-center justify-between font-mono text-[11px] text-slate-400">
                  <span>Endpoint: {api.getShowcaseExportUrl(exportFormat)}</span>
                  <span>Deterministic Citation Gate: PASSED (6/6 Claims)</span>
                </div>
                <pre className="max-h-[540px] overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-4 font-mono text-xs leading-relaxed text-slate-200">
                  {exportPreviewCode}
                </pre>
              </div>
            </div>
          )}
        </section>
      </main>

      <PublicFooter />
    </div>
  );
}

function ClaimStatusBadge({ status }: { status: ResearchClaim["support_status"] }) {
  if (status === "supported") {
    return (
      <span className="inline-flex items-center gap-1 rounded border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 font-mono text-[11px] font-medium text-emerald-300">
        <CheckCircle2 className="h-3 w-3" />
        SUPPORTED
      </span>
    );
  }
  if (status === "partial") {
    return (
      <span className="inline-flex items-center gap-1 rounded border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 font-mono text-[11px] font-medium text-amber-300">
        <AlertTriangle className="h-3 w-3" />
        PARTIAL
      </span>
    );
  }
  if (status === "contradicted") {
    return (
      <span className="inline-flex items-center gap-1 rounded border border-rose-500/40 bg-rose-500/15 px-2 py-0.5 font-mono text-[11px] font-medium text-rose-300">
        <XCircle className="h-3 w-3" />
        CONTRADICTED
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-300">
      <Layers className="h-3 w-3" />
      UNSUPPORTED
    </span>
  );
}
