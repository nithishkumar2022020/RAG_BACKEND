import React, { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  Eye,
  FileLock2,
  FlaskConical,
  KeyRound,
  Layers,
  Lock,
  Network,
  RefreshCw,
  Server,
  ShieldAlert,
  ShieldCheck,
  Terminal,
  Zap,
} from "lucide-react";
import PublicNavbar from "../components/PublicNavbar";
import PublicFooter from "../components/PublicFooter";
import { api } from "../lib/api";
import type { OrchestratorHealthSnapshot, OrchestratorSlotStatus } from "../types";

const SAMPLE_ORCHESTRATOR_SNAPSHOT: OrchestratorHealthSnapshot = {
  total_slots: 6,
  total_healthy_slots: 5,
  healthy_slots: 5,
  warming_slots: 0,
  near_limit_slots: 1,
  cooldown_slots: 0,
  active_providers: ["gemini", "groq", "cerebras", "openrouter"],
  healthy_providers: ["gemini", "groq", "cerebras", "openrouter"],
  headroom_threshold: 0.85,
  summary: {
    total_slots: 6,
    total_healthy_slots: 5,
    warming_slots: 0,
    near_limit_slots: 1,
    cooldown_slots: 0,
    total_calls: 418,
    total_429s: 0,
    total_errors: 0,
  },
  slots: [
    {
      slot_id: "gemini-slot-01",
      provider: "gemini",
      model: "gemini-2.5-flash",
      tier: "quality",
      masked_key: "AIzaS••••8kQ1",
      supports_vision: true,
      supports_json: true,
      rpm_used: 6,
      rpm_limit: 15,
      tpm_used: 94000,
      tpm_limit: 250000,
      rpd_used: 142,
      rpd_limit: 1500,
      utilization_pct: 40,
      status: "healthy",
      cooldown_remaining_seconds: 0,
      ewma_latency_ms: 428,
      total_calls: 112,
      total_429s: 0,
      total_errors: 0,
    },
    {
      slot_id: "gemini-slot-02",
      provider: "gemini",
      model: "gemini-2.5-flash",
      tier: "vision",
      masked_key: "AIzaS••••3mP9",
      supports_vision: true,
      supports_json: true,
      rpm_used: 13,
      rpm_limit: 15,
      tpm_used: 198000,
      tpm_limit: 250000,
      rpd_used: 189,
      rpd_limit: 1500,
      utilization_pct: 86.7,
      status: "near_limit",
      cooldown_remaining_seconds: 0,
      ewma_latency_ms: 590,
      total_calls: 94,
      total_429s: 0,
      total_errors: 0,
    },
    {
      slot_id: "groq-lpu-01",
      provider: "groq",
      model: "llama-3.3-70b-versatile",
      tier: "fast",
      masked_key: "gsk_9••••4xW2",
      supports_vision: false,
      supports_json: true,
      rpm_used: 11,
      rpm_limit: 30,
      tpm_used: 42000,
      tpm_limit: 120000,
      rpd_used: 210,
      rpd_limit: 14400,
      utilization_pct: 36.7,
      status: "healthy",
      cooldown_remaining_seconds: 0,
      ewma_latency_ms: 174,
      total_calls: 108,
      total_429s: 0,
      total_errors: 0,
    },
    {
      slot_id: "cerebras-cs3-01",
      provider: "cerebras",
      model: "llama-3.3-70b",
      tier: "fast",
      masked_key: "csk-f••••7nL4",
      supports_vision: false,
      supports_json: true,
      rpm_used: 7,
      rpm_limit: 30,
      tpm_used: 28500,
      tpm_limit: 60000,
      rpd_used: 64,
      rpd_limit: 14400,
      utilization_pct: 47.5,
      status: "healthy",
      cooldown_remaining_seconds: 0,
      ewma_latency_ms: 138,
      total_calls: 49,
      total_429s: 0,
      total_errors: 0,
    },
    {
      slot_id: "openrouter-free-01",
      provider: "openrouter",
      model: "meta-llama/llama-3.3-70b-instruct:free",
      tier: "quality",
      masked_key: "sk-or••••2vR8",
      supports_vision: false,
      supports_json: true,
      rpm_used: 4,
      rpm_limit: 20,
      tpm_used: 19000,
      tpm_limit: 80000,
      rpd_used: 28,
      rpd_limit: 200,
      utilization_pct: 23.8,
      status: "healthy",
      cooldown_remaining_seconds: 0,
      ewma_latency_ms: 685,
      total_calls: 28,
      total_429s: 0,
      total_errors: 0,
    },
    {
      slot_id: "gemini-embed-01",
      provider: "gemini",
      model: "gemini-embedding-001",
      tier: "embedding",
      masked_key: "AIzaS••••8kQ1",
      supports_vision: false,
      supports_json: false,
      rpm_used: 18,
      rpm_limit: 100,
      tpm_used: 31000,
      tpm_limit: 300000,
      rpd_used: 27,
      rpd_limit: 1500,
      utilization_pct: 18.0,
      status: "healthy",
      cooldown_remaining_seconds: 0,
      ewma_latency_ms: 96,
      total_calls: 27,
      total_429s: 0,
      total_errors: 0,
    },
  ],
};

const BURST_SIMULATION_SNAPSHOT: OrchestratorHealthSnapshot = {
  ...SAMPLE_ORCHESTRATOR_SNAPSHOT,
  total_healthy_slots: 4,
  healthy_slots: 4,
  near_limit_slots: 1,
  cooldown_slots: 1,
  summary: {
    ...SAMPLE_ORCHESTRATOR_SNAPSHOT.summary,
    total_healthy_slots: 4,
    near_limit_slots: 1,
    cooldown_slots: 1,
    total_calls: 446,
    total_429s: 1,
  },
  slots: SAMPLE_ORCHESTRATOR_SNAPSHOT.slots.map((s) => {
    if (s.slot_id === "gemini-slot-02") {
      return {
        ...s,
        rpm_used: 15,
        utilization_pct: 100,
        status: "cooldown",
        cooldown_remaining_seconds: 18,
        total_429s: 1,
      };
    }
    if (s.slot_id === "groq-lpu-01") {
      return {
        ...s,
        rpm_used: 22,
        utilization_pct: 73.3,
        total_calls: 132,
        ewma_latency_ms: 168,
      };
    }
    return s;
  }),
};

interface PipelineStageSpec {
  step: number;
  name: string;
  agentOrModule: string;
  budgetInvariant: string;
  summary: string;
  mechanics: string[];
  codeArtifact: string;
}

const PIPELINE_STAGES: PipelineStageSpec[] = [
  {
    step: 1,
    name: "Orthogonal Query Decomposition",
    agentOrModule: "QueryStrategist (Fast/Quality Tier)",
    budgetInvariant: "Idempotency-Key lock · max_sub_questions = 4",
    summary:
      "Transforms an open-ended research question into orthogonal empirical sub-questions covering competing hypotheses, evaluation benchmarks, and failure modes.",
    mechanics: [
      "Validates workspace ownership (`owner_sub`) and deduplicates submissions via HTTP `Idempotency-Key`.",
      "Emits structured `agent.query_strategist` telemetry event to `research_run_events`.",
      "Selects lowest-latency healthy LLM slot below 85% RPM/TPM headroom.",
    ],
    codeArtifact:
      'POST /api/v1/research/workspaces/{id}/runs\nHeaders: Idempotency-Key: run-1736949600-k8x2\n-> sub_questions: [\n  "Non-parametric marginalization vs closed-book EM?",\n  "Self-RAG reflection tokens vs CRAG evaluators?",\n  "Long-context U-shaped position bias at top-k > 20?"\n]',
  },
  {
    step: 2,
    name: "5-Provider Parallel Discovery & Snowballing",
    agentOrModule: "ResearchDiscoveryService",
    budgetInvariant: "limit_per_provider <= 10 · DOI + SHA-256 dedup",
    summary:
      "Queries OpenAlex, Crossref, arXiv, Semantic Scholar, and PubMed/Europe PMC concurrently, normalizing authorship, license, and open-access PDF URLs.",
    mechanics: [
      "Canonicalizes DOIs (`10.xxxx/...`) and arXiv IDs so duplicate records across OpenAlex and Crossref merge cleanly.",
      "Expands high-citation seed papers via forward/backward citation snowballing within `max_sources` budget.",
      "Gracefully tolerates individual external API timeouts (`provider_errors`) without aborting the run.",
    ],
    codeArtifact:
      "Providers: openalex | crossref | arxiv | semantic_scholar | pubmed\nDeduplication: canonical_doi -> normalized_url -> title_year_fingerprint\nAccess Waterfall: open_access_url -> arXiv PDF -> EuropePMC fulltext -> abstract",
  },
  {
    step: 3,
    name: "SSRF-Safe Fetching & Permissive PDF Extraction",
    agentOrModule: "SafePageFetcher + pypdf / pypdfium2",
    budgetInvariant: "MAX_UPLOAD_BYTES = 20MB · MAX_PDF_PAGES = 1000",
    summary:
      "Streams open-access PDFs and web pages through strict network and decompression guardrails, extracting page-indexed spans and optional Gemini multimodal figure descriptions.",
    mechanics: [
      "Resolves DNS prior to connect and blocks RFC1918 private networks, loopback (`127.0.0.0/8`), link-local, and cloud IMDS (`169.254.169.254`).",
      "Re-validates every HTTP redirect hop manually and aborts streams exceeding 20 MB.",
      "Uses 100% permissive BSD/Apache `pypdf` + `pypdfium2` (zero AGPL-3.0 `PyMuPDF` copyleft taint).",
    ],
    codeArtifact:
      "EvidenceLocator {\n  page: 4,\n  section: \"3 Multi-Document QA: Position Bias\",\n  start_offset: 105,\n  end_offset: 680\n}",
  },
  {
    step: 4,
    name: "Single-Query Hybrid RRF & GapReflector Loop",
    agentOrModule: "PostgreSQL 16 (pgvector + tsvector) + GapReflector",
    budgetInvariant: "RRF(k = 60) · max_reflection_rounds = 2",
    summary:
      "Fuses 768-d dense cosine similarity (`pgvector` HNSW) with exact lexical rank (`tsvector` GIN) in PostgreSQL, then audits whether every sub-question has multi-study evidence.",
    mechanics: [
      "Captures exact DOIs, theorem names, acronyms (`ISSUP`, `CRAG`), and numeric metrics alongside semantic meaning.",
      "If `GapReflector` detects uncovered sub-questions, it dispatches targeted follow-up discovery queries automatically.",
      "Bounded strictly by `max_tool_calls` and `max_runtime_seconds` so loops can never run away.",
    ],
    codeArtifact:
      "WITH vec AS (\n  SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> $1) AS r_vec\n  FROM chunks WHERE owner_id = $2 LIMIT 40\n), lex AS (\n  SELECT id, ROW_NUMBER() OVER (ORDER BY ts_rank_cd(fts, websearch_to_tsquery($3)) DESC) AS r_lex\n  FROM chunks WHERE owner_id = $2 AND fts @@ websearch_to_tsquery($3) LIMIT 40\n)\nSELECT COALESCE(1.0/(60+vec.r_vec),0) + COALESCE(1.0/(60+lex.r_lex),0) AS rrf_score ...",
  },
  {
    step: 5,
    name: "Deterministic UUID Synthesis & Human Review Gate",
    agentOrModule: "PaperSynthesizer + Rendering Engine",
    budgetInvariant: "review_status = needs_review -> approved",
    summary:
      "Synthesizes structured academic sections where every claim must reference real `EvidenceSpan` UUIDs, locking export behind researcher verification.",
    mechanics: [
      "Rejects or strips any hallucinated UUID not present in the workspace's indexed `EvidenceSpan` set.",
      "Classifies each claim as `supported`, `partial`, `contradicted`, or `unsupported`.",
      "Researchers edit sections in-place, approve the draft, and export to Markdown, DOCX, LaTeX, or BibTeX.",
    ],
    codeArtifact:
      'POST /api/v1/research/paper-drafts/{draft_id}/review\n{ "review_status": "approved" }\nGET  /api/v1/research/paper-drafts/{draft_id}/export?output_format=latex',
  },
];

interface ApiEndpointRow {
  category: "public" | "workspaces" | "chat" | "runs" | "byok";
  method: "GET" | "POST" | "PATCH" | "PUT" | "DELETE";
  path: string;
  auth: string;
  description: string;
}

const API_ENDPOINTS: ApiEndpointRow[] = [
  {
    category: "public",
    method: "GET",
    path: "/api/v1/public/config",
    auth: "Public",
    description: "Runtime auth mode (Entra ID vs local dev), visitor BYOK policy, and enabled providers.",
  },
  {
    category: "public",
    method: "GET",
    path: "/api/v1/public/orchestrator-health",
    auth: "Public",
    description: "Sanitized real-time multi-key slot telemetry (masked keys, RPM/TPM %, EWMA latency, 429s).",
  },
  {
    category: "public",
    method: "GET",
    path: "/api/v1/public/showcase",
    auth: "Public · 0 Tokens",
    description: "Complete 4-paper, 10-span, 6-claim interactive literature review bundle.",
  },
  {
    category: "public",
    method: "POST",
    path: "/api/v1/public/showcase/ask",
    auth: "Public · 0 Tokens",
    description: "Sub-millisecond hybrid BM25 + cosine RRF cited Q&A over the showcase corpus.",
  },
  {
    category: "public",
    method: "GET",
    path: "/api/v1/public/showcase/export",
    auth: "Public · 0 Tokens",
    description: "Download showcase draft in `markdown`, `docx`, `latex`, or `bibtex`.",
  },
  {
    category: "workspaces",
    method: "POST",
    path: "/api/v1/research/workspaces/{id}/discover",
    auth: "Bearer / BYOK",
    description: "Parallel scholarly discovery across OpenAlex, Crossref, arXiv, Semantic Scholar, and PubMed.",
  },
  {
    category: "workspaces",
    method: "POST",
    path: "/api/v1/research/workspaces/{id}/sources/pdf",
    auth: "Bearer / BYOK",
    description: "20 MB validated PDF upload with `pypdf` extraction + optional `pypdfium2` Gemini vision.",
  },
  {
    category: "workspaces",
    method: "GET",
    path: "/api/v1/research/sources/{id}/evidence",
    auth: "Bearer / BYOK",
    description: "List page-indexed `EvidenceSpan` records with exact section and character offsets.",
  },
  {
    category: "chat",
    method: "POST",
    path: "/api/v1/research/threads/{id}/messages/stream",
    auth: "Bearer / BYOK",
    description: "SSE streaming (`meta`, `answer_chunk`, `citations`, `message_saved`) grounded in workspace PDFs.",
  },
  {
    category: "runs",
    method: "POST",
    path: "/api/v1/research/workspaces/{id}/runs",
    auth: "Bearer + Idempotency-Key",
    description: "Dispatch bounded async multi-agent literature review run (ACA Manual Job or background task).",
  },
  {
    category: "runs",
    method: "GET",
    path: "/api/v1/research/runs/{id}/events",
    auth: "Bearer / BYOK",
    description: "Incremental cursor-paginated agent trace events (`?after_event_id=N`).",
  },
  {
    category: "runs",
    method: "PATCH",
    path: "/api/v1/research/paper-drafts/{id}",
    auth: "Bearer / BYOK",
    description: "In-place researcher section editing prior to human review gate sign-off.",
  },
  {
    category: "runs",
    method: "POST",
    path: "/api/v1/research/paper-drafts/{id}/review",
    auth: "Bearer / BYOK",
    description: "Transition draft from `needs_review` to `approved` or `rejected`.",
  },
  {
    category: "byok",
    method: "POST",
    path: "/api/v1/research/byok/verify",
    auth: "Public / Bearer",
    description: "Live-ping a Gemini, Groq, Cerebras, OpenRouter, or OpenAI key and measure latency.",
  },
  {
    category: "byok",
    method: "POST",
    path: "/api/v1/research/byok/keys",
    auth: "Bearer",
    description: "Encrypt personal key into PostgreSQL Vault using AES-256-GCM + HKDF-SHA256.",
  },
];

function normalizeSnapshot(raw: OrchestratorHealthSnapshot): OrchestratorHealthSnapshot {
  const slots = Array.isArray(raw.slots) && raw.slots.length > 0 ? raw.slots : SAMPLE_ORCHESTRATOR_SNAPSHOT.slots;
  return {
    ...SAMPLE_ORCHESTRATOR_SNAPSHOT,
    ...raw,
    slots,
    summary: raw.summary || {
      total_slots: raw.total_slots ?? slots.length,
      total_healthy_slots: raw.total_healthy_slots ?? raw.healthy_slots ?? slots.length,
      warming_slots: raw.warming_slots ?? 0,
      near_limit_slots: raw.near_limit_slots ?? 0,
      cooldown_slots: raw.cooldown_slots ?? 0,
      total_calls: slots.reduce((s, x) => s + (x.total_calls || 0), 0),
      total_429s: slots.reduce((s, x) => s + (x.total_429s || 0), 0),
      total_errors: slots.reduce((s, x) => s + (x.total_errors || 0), 0),
    },
  };
}

export default function ArchitectureDocsPage() {
  const [snapshot, setSnapshot] = useState<OrchestratorHealthSnapshot>(SAMPLE_ORCHESTRATOR_SNAPSHOT);
  const [telemetryMode, setTelemetryMode] = useState<"live" | "fallback" | "simulated_429">(
    "fallback",
  );
  const [autoPoll, setAutoPoll] = useState<boolean>(true);
  const [lastCheckedAt, setLastCheckedAt] = useState<string>(() =>
    new Date().toLocaleTimeString(),
  );
  const [refreshing, setRefreshing] = useState<boolean>(false);

  const [selectedStageIdx, setSelectedStageIdx] = useState<number>(3); // Default to Stage 4 Hybrid RRF
  const [endpointFilter, setEndpointFilter] = useState<
    "all" | ApiEndpointRow["category"]
  >("all");

  const fetchOrchestratorHealth = useCallback(async () => {
    setRefreshing(true);
    try {
      const live = await api.getPublicOrchestratorHealth();
      if (live && Array.isArray(live.slots) && live.slots.length > 0) {
        setSnapshot(normalizeSnapshot(live));
        setTelemetryMode("live");
      } else {
        // Backend reachable, 0 env keys configured -> show reference slot topology
        setSnapshot(SAMPLE_ORCHESTRATOR_SNAPSHOT);
        setTelemetryMode("fallback");
      }
    } catch {
      setSnapshot(SAMPLE_ORCHESTRATOR_SNAPSHOT);
      setTelemetryMode("fallback");
    } finally {
      setLastCheckedAt(new Date().toLocaleTimeString());
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    fetchOrchestratorHealth();
  }, [fetchOrchestratorHealth]);

  useEffect(() => {
    if (!autoPoll || telemetryMode === "simulated_429") return;
    const id = window.setInterval(() => {
      fetchOrchestratorHealth();
    }, 8000);
    return () => window.clearInterval(id);
  }, [autoPoll, telemetryMode, fetchOrchestratorHealth]);

  const handleToggleBurstSimulation = () => {
    if (telemetryMode === "simulated_429") {
      fetchOrchestratorHealth();
    } else {
      setTelemetryMode("simulated_429");
      setSnapshot(BURST_SIMULATION_SNAPSHOT);
    }
  };

  const filteredEndpoints = useMemo(() => {
    if (endpointFilter === "all") return API_ENDPOINTS;
    return API_ENDPOINTS.filter((e) => e.category === endpointFilter);
  }, [endpointFilter]);

  const headroomPct = Math.round((snapshot.headroom_threshold || 0.85) * 100);
  const activeStage = PIPELINE_STAGES[selectedStageIdx];

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      <PublicNavbar />

      <main className="flex-1">
        {/* ==================== PAGE HEADER ==================== */}
        <section className="border-b border-slate-800/80 bg-slate-900/35">
          <div className="mx-auto max-w-7xl px-4 py-10 sm:px-6 lg:px-8">
            <div className="flex flex-col justify-between gap-6 lg:flex-row lg:items-end">
              <div>
                <div className="inline-flex items-center gap-2 rounded border border-sky-500/35 bg-sky-500/10 px-2.5 py-0.5 font-mono text-xs text-sky-300">
                  <Cpu className="h-3.5 w-3.5" />
                  <span>System Architecture &amp; Live Orchestrator Telemetry</span>
                </div>
                <h1 className="mt-3 font-display text-3xl text-slate-50 sm:text-5xl">
                  Engineered for zero rate-limit stalls and cryptographic provenance.
                </h1>
                <p className="mt-3 max-w-3xl text-sm leading-relaxed text-slate-400">
                  Inspect live multi-key LLM slot utilization, step through the 5-stage bounded
                  agentic research pipeline, and audit our SSRF, permissive PDF, and{" "}
                  <code className="font-mono text-xs text-slate-200">AES-256-GCM</code> BYOK
                  security controls.
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2.5">
                <Link
                  to="/demo"
                  className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800"
                >
                  <FlaskConical className="h-3.5 w-3.5 text-emerald-400" />
                  <span>0-Token Demo</span>
                </Link>
                <Link
                  to="/app"
                  className="inline-flex items-center gap-1.5 rounded-md bg-emerald-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-emerald-400"
                >
                  <span>Open Studio</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </Link>
              </div>
            </div>
          </div>
        </section>

        {/* ==================== 1. LIVE MULTI-KEY ORCHESTRATOR TELEMETRY ==================== */}
        <section className="border-b border-slate-800/80 py-12 sm:py-16">
          <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
            <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="font-display text-2xl text-slate-50 sm:text-3xl">
                    Multi-Key &amp; Multi-Provider LLM Slot Pool
                  </h2>
                  {telemetryMode === "live" && (
                    <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-0.5 font-mono text-[11px] text-emerald-300">
                      <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" />
                      Live Backend Telemetry
                    </span>
                  )}
                  {telemetryMode === "fallback" && (
                    <span className="inline-flex items-center gap-1.5 rounded-full border border-sky-500/40 bg-sky-500/15 px-2.5 py-0.5 font-mono text-[11px] text-sky-300">
                      Reference 6-Slot Topology
                    </span>
                  )}
                  {telemetryMode === "simulated_429" && (
                    <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/40 bg-amber-500/15 px-2.5 py-0.5 font-mono text-[11px] text-amber-300">
                      Simulated 429 Failover Active (&lt;50ms Shift to Groq LPU)
                    </span>
                  )}
                </div>
                <p className="mt-1 text-xs text-slate-400">
                  Endpoint:{" "}
                  <code className="font-mono text-slate-300">
                    GET /api/v1/public/orchestrator-health
                  </code>{" "}
                  · Last checked {lastCheckedAt} · Proactive rotation at{" "}
                  <span className="font-mono text-sky-300">{headroomPct}%</span> sliding-window
                  headroom
                </p>
              </div>

              {/* Telemetry Controls */}
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={handleToggleBurstSimulation}
                  className={`inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer ${
                    telemetryMode === "simulated_429"
                      ? "border-amber-500/50 bg-amber-500/20 text-amber-200"
                      : "border-slate-800 bg-slate-900 text-slate-300 hover:border-slate-700"
                  }`}
                >
                  <Zap className="h-3.5 w-3.5 text-amber-400" />
                  <span>
                    {telemetryMode === "simulated_429"
                      ? "Exit Failover Simulation"
                      : "Simulate 429 Failover"}
                  </span>
                </button>

                <button
                  type="button"
                  onClick={() => setAutoPoll((p) => !p)}
                  className={`rounded-md border px-3 py-1.5 font-mono text-xs cursor-pointer ${
                    autoPoll && telemetryMode !== "simulated_429"
                      ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                      : "border-slate-800 bg-slate-900 text-slate-400"
                  }`}
                >
                  Auto-Poll: {autoPoll && telemetryMode !== "simulated_429" ? "ON (8s)" : "PAUSED"}
                </button>

                <button
                  type="button"
                  onClick={fetchOrchestratorHealth}
                  className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-800 cursor-pointer"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? "animate-spin" : ""}`} />
                  <span>Refresh</span>
                </button>
              </div>
            </div>

            {/* Aggregate Pool KPI Strip */}
            <div className="mt-6 grid grid-cols-2 gap-3 sm:grid-cols-5">
              <div className="rounded-lg border border-slate-800/90 bg-slate-900/55 p-3.5">
                <div className="text-xs text-slate-400">Healthy / Total Slots</div>
                <div className="mt-1 font-mono text-xl font-semibold text-emerald-300">
                  {snapshot.total_healthy_slots ?? snapshot.healthy_slots} / {snapshot.total_slots}
                </div>
              </div>
              <div className="rounded-lg border border-slate-800/90 bg-slate-900/55 p-3.5">
                <div className="text-xs text-slate-400">Active Providers</div>
                <div className="mt-1.5 flex flex-wrap gap-1">
                  {snapshot.active_providers.map((prov) => (
                    <span
                      key={prov}
                      className="rounded border border-sky-500/30 bg-sky-500/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase text-sky-300"
                    >
                      {prov}
                    </span>
                  ))}
                </div>
              </div>
              <div className="rounded-lg border border-slate-800/90 bg-slate-900/55 p-3.5">
                <div className="text-xs text-slate-400">Rotation Threshold</div>
                <div className="mt-1 font-mono text-xl font-semibold text-slate-100">
                  {headroomPct}% RPM/TPM
                </div>
              </div>
              <div className="rounded-lg border border-slate-800/90 bg-slate-900/55 p-3.5">
                <div className="text-xs text-slate-400">Near-Limit / Cooldown</div>
                <div className="mt-1 font-mono text-xl font-semibold text-amber-300">
                  {snapshot.near_limit_slots} / {snapshot.cooldown_slots}
                </div>
              </div>
              <div className="col-span-2 sm:col-span-1 rounded-lg border border-slate-800/90 bg-slate-900/55 p-3.5">
                <div className="text-xs text-slate-400">Total Calls / 429s</div>
                <div className="mt-1 font-mono text-xl font-semibold text-slate-100">
                  {snapshot.summary.total_calls} /{" "}
                  <span
                    className={
                      snapshot.summary.total_429s > 0 ? "text-amber-300" : "text-emerald-400"
                    }
                  >
                    {snapshot.summary.total_429s}
                  </span>
                </div>
              </div>
            </div>

            {/* Individual Slot Telemetry Cards */}
            <div className="mt-6 grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
              {snapshot.slots.map((slot) => (
                <SlotTelemetryCard
                  key={slot.slot_id}
                  slot={slot}
                  headroomPct={headroomPct}
                />
              ))}
            </div>
          </div>
        </section>

        {/* ==================== 2. 5-STAGE BOUNDED AGENTIC LOOP ==================== */}
        <section className="border-b border-slate-800/80 py-14 sm:py-16">
          <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
            <div className="max-w-3xl">
              <span className="font-mono text-xs text-emerald-400">
                Bounded Execution Pipeline
              </span>
              <h2 className="mt-1.5 font-display text-3xl text-slate-50 sm:text-4xl">
                5-Stage Agentic Research &amp; Deterministic Verification Loop
              </h2>
              <p className="mt-2 text-sm text-slate-400">
                Select any stage below to inspect its runtime budget invariants, SQL/API contract,
                and failure-isolation guarantees.
              </p>
            </div>

            <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-12">
              {/* Stage Selector Column */}
              <div className="lg:col-span-5 space-y-2">
                {PIPELINE_STAGES.map((st, idx) => {
                  const active = idx === selectedStageIdx;
                  return (
                    <button
                      key={st.step}
                      type="button"
                      onClick={() => setSelectedStageIdx(idx)}
                      className={`w-full rounded-lg border p-3.5 text-left transition-colors cursor-pointer ${
                        active
                          ? "border-emerald-500/60 bg-slate-900 text-slate-50"
                          : "border-slate-800/90 bg-slate-950/60 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                      }`}
                    >
                      <div className="flex items-center justify-between font-mono text-xs">
                        <span className={active ? "text-emerald-300 font-semibold" : "text-slate-300"}>
                          Stage {st.step} · {st.name}
                        </span>
                      </div>
                      <div className="mt-1 font-mono text-[11px] text-slate-500">
                        {st.agentOrModule}
                      </div>
                    </button>
                  );
                })}
              </div>

              {/* Stage Specification Inspector */}
              <div className="lg:col-span-7 rounded-xl border border-slate-800/90 bg-slate-900/60 p-6 flex flex-col justify-between">
                <div>
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-4">
                    <div>
                      <span className="font-mono text-xs text-emerald-400">
                        Stage {activeStage.step} of 5 · {activeStage.agentOrModule}
                      </span>
                      <h3 className="mt-1 font-display text-2xl text-slate-50 sm:text-3xl">
                        {activeStage.name}
                      </h3>
                    </div>
                    <span className="rounded border border-sky-500/30 bg-sky-500/10 px-2.5 py-1 font-mono text-[11px] text-sky-300">
                      {activeStage.budgetInvariant}
                    </span>
                  </div>

                  <p className="mt-4 text-sm leading-relaxed text-slate-200">
                    {activeStage.summary}
                  </p>

                  <ul className="mt-4 space-y-2">
                    {activeStage.mechanics.map((m) => (
                      <li key={m} className="flex items-start gap-2 text-xs text-slate-300">
                        <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
                        <span>{m}</span>
                      </li>
                    ))}
                  </ul>
                </div>

                <div className="mt-6">
                  <div className="font-mono text-[11px] text-slate-400 mb-1.5">
                    Wire / Query Specification
                  </div>
                  <pre className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-950 p-4 font-mono text-xs leading-relaxed text-emerald-300">
                    {activeStage.codeArtifact}
                  </pre>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* ==================== 3. SECURITY & PRIVACY ARCHITECTURE ==================== */}
        <section className="border-b border-slate-800/80 py-14 sm:py-16 bg-slate-950">
          <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              {/* SafePageFetcher & Permissive PDF Security */}
              <div className="rounded-xl border border-slate-800/90 bg-slate-900/50 p-6 sm:p-7">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 text-rose-300 font-mono text-xs">
                    <ShieldAlert className="h-4 w-4 text-rose-400" />
                    <span>Network &amp; Parser Hardening</span>
                  </div>
                  <span className="font-mono text-[11px] text-slate-400">
                    app/research/fetcher.py
                  </span>
                </div>

                <h3 className="mt-3 font-display text-2xl text-slate-50 sm:text-3xl">
                  SSRF + Zip-Bomb-Safe `SafePageFetcher`
                </h3>
                <p className="mt-2 text-xs leading-relaxed text-slate-400">
                  Fetching external open-access URLs and user PDFs inside cloud containers requires
                  strict defense-in-depth against Server-Side Request Forgery and decompression DoS.
                </p>

                <dl className="mt-5 space-y-3 text-xs">
                  <div className="rounded-lg border border-slate-800 bg-slate-950/75 p-3">
                    <dt className="font-mono font-semibold text-slate-200">
                      1. Pre-Connect DNS Resolution &amp; Private CIDR Denylist
                    </dt>
                    <dd className="mt-1 text-slate-400">
                      Rejects loopback (<code className="font-mono text-slate-300">127.0.0.0/8</code>,{" "}
                      <code className="font-mono text-slate-300">::1</code>), RFC1918 LAN ranges,
                      CGNAT, and cloud instance metadata endpoints (
                      <code className="font-mono text-rose-300">169.254.169.254</code>) before
                      opening sockets.
                    </dd>
                  </div>

                  <div className="rounded-lg border border-slate-800 bg-slate-950/75 p-3">
                    <dt className="font-mono font-semibold text-slate-200">
                      2. Hop-by-Hop Redirect Validation &amp; Streaming Byte Cap
                    </dt>
                    <dd className="mt-1 text-slate-400">
                      Automatic HTTP redirects are disabled; each <code className="font-mono text-slate-300">3xx</code>{" "}
                      target URL is re-parsed and IP-checked. Chunked response streams abort
                      immediately past <code className="font-mono text-slate-300">20 MB</code>.
                    </dd>
                  </div>

                  <div className="rounded-lg border border-slate-800 bg-slate-950/75 p-3">
                    <dt className="font-mono font-semibold text-slate-200">
                      3. Bounded BSD/Apache PDF Pipeline (`pypdf` + `pypdfium2`)
                    </dt>
                    <dd className="mt-1 text-slate-400">
                      Enforces <code className="font-mono text-slate-300">MAX_PDF_PAGES=1000</code>,
                      extracted-character caps, and bounded RGB raster dimensions (
                      <code className="font-mono text-slate-300">1600px</code>) with zero AGPL-3.0{" "}
                      <code className="font-mono text-slate-300">PyMuPDF</code> dependencies.
                    </dd>
                  </div>
                </dl>
              </div>

              {/* Dual-Mode AES-256-GCM BYOK Model */}
              <div className="rounded-xl border border-slate-800/90 bg-slate-900/50 p-6 sm:p-7">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 text-sky-300 font-mono text-xs">
                    <FileLock2 className="h-4 w-4 text-sky-400" />
                    <span>Cryptographic Key Isolation</span>
                  </div>
                  <span className="font-mono text-[11px] text-slate-400">app/core/crypto.py</span>
                </div>

                <h3 className="mt-3 font-display text-2xl text-slate-50 sm:text-3xl">
                  Dual-Mode BYOK Privacy Model
                </h3>
                <p className="mt-2 text-xs leading-relaxed text-slate-400">
                  Researchers choose per-session between zero-persistence browser headers or
                  tenant-isolated authenticated envelope encryption.
                </p>

                <div className="mt-5 space-y-3 text-xs">
                  <div className="rounded-lg border border-emerald-500/30 bg-emerald-950/15 p-3.5">
                    <div className="flex items-center justify-between">
                      <span className="font-mono font-semibold text-emerald-300">
                        Mode A · Ephemeral Browser Header (`X-SYNQRA-BYOK`)
                      </span>
                      <span className="font-mono text-[10px] text-emerald-400">Zero Server Persistence</span>
                    </div>
                    <p className="mt-1.5 text-slate-300 leading-relaxed">
                      Keys live solely in browser storage and ride TLS per request. FastAPI
                      middleware strips <code className="font-mono">X-SYNQRA-BYOK</code> from all
                      exception traces and structured logs; keys are garbage-collected as soon as
                      the HTTP response completes.
                    </p>
                  </div>

                  <div className="rounded-lg border border-sky-500/30 bg-sky-950/15 p-3.5">
                    <div className="flex items-center justify-between">
                      <span className="font-mono font-semibold text-sky-300">
                        Mode B · Server Vault (`AES-256-GCM` + `HKDF-SHA256`)
                      </span>
                      <span className="font-mono text-[10px] text-sky-400">Authenticated Ciphertext</span>
                    </div>
                    <p className="mt-1.5 text-slate-300 leading-relaxed">
                      Derives a unique 256-bit subkey per authenticated <code className="font-mono">owner_sub</code>{" "}
                      using <code className="font-mono">HKDF-SHA256(BYOK_MASTER_KEY, info=owner_sub)</code>{" "}
                      and encrypts each key with a fresh 96-bit random nonce and 128-bit GCM
                      authentication tag—preventing cross-tenant ciphertext substitution.
                    </p>
                  </div>

                  <div className="rounded-lg border border-slate-800 bg-slate-950/75 p-3 font-mono text-[11px] text-slate-300">
                    Strict BYOK Flag (`strict_byok: true`) guarantees zero fallback to shared
                    platform slots for sensitive unpublished manuscripts.
                  </div>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* ==================== 4. REST & SSE API REFERENCE ==================== */}
        <section className="py-14 sm:py-16">
          <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
            <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
              <div>
                <div className="inline-flex items-center gap-1.5 font-mono text-xs text-slate-400">
                  <Terminal className="h-3.5 w-3.5 text-emerald-400" />
                  <span>REST &amp; Server-Sent Events Contract</span>
                </div>
                <h2 className="mt-1 font-display text-3xl text-slate-50">
                  Key `/api/v1/*` Endpoints
                </h2>
              </div>

              <div className="flex flex-wrap gap-1.5">
                {(
                  [
                    { id: "all", label: "All" },
                    { id: "public", label: "Public & 0-Token" },
                    { id: "workspaces", label: "Discovery & PDF" },
                    { id: "chat", label: "SSE Chat" },
                    { id: "runs", label: "Agentic Runs & Gate" },
                    { id: "byok", label: "BYOK Vault" },
                  ] as const
                ).map((cat) => {
                  const active = endpointFilter === cat.id;
                  return (
                    <button
                      key={cat.id}
                      type="button"
                      onClick={() => setEndpointFilter(cat.id)}
                      className={`rounded-md border px-2.5 py-1 font-mono text-xs cursor-pointer ${
                        active
                          ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-200"
                          : "border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      {cat.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="mt-6 overflow-x-auto rounded-xl border border-slate-800/90 bg-slate-900/45">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-800 bg-slate-950/80 text-slate-400">
                    <th className="py-3 px-4 font-medium">Method</th>
                    <th className="py-3 px-4 font-medium">Endpoint Path</th>
                    <th className="py-3 px-4 font-medium">Auth / Guard</th>
                    <th className="py-3 px-4 font-medium">Responsibility</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {filteredEndpoints.map((ep) => {
                    const methodStyle = {
                      GET: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
                      POST: "border-sky-500/40 bg-sky-500/15 text-sky-300",
                      PATCH: "border-amber-500/40 bg-amber-500/15 text-amber-300",
                      PUT: "border-amber-500/40 bg-amber-500/15 text-amber-300",
                      DELETE: "border-rose-500/40 bg-rose-500/15 text-rose-300",
                    }[ep.method];

                    return (
                      <tr key={`${ep.method}-${ep.path}`} className="hover:bg-slate-900/70">
                        <td className="py-3 px-4 whitespace-nowrap">
                          <span
                            className={`inline-block rounded border px-2 py-0.5 font-mono text-[10px] font-semibold ${methodStyle}`}
                          >
                            {ep.method}
                          </span>
                        </td>
                        <td className="py-3 px-4 font-mono text-slate-100 whitespace-nowrap">
                          {ep.path}
                        </td>
                        <td className="py-3 px-4 font-mono text-[11px] text-slate-400 whitespace-nowrap">
                          {ep.auth}
                        </td>
                        <td className="py-3 px-4 text-slate-300">{ep.description}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      </main>

      <PublicFooter />
    </div>
  );
}

function SlotTelemetryCard({
  slot,
  headroomPct,
}: {
  slot: OrchestratorSlotStatus;
  headroomPct: number;
}) {
  const rpmPct =
    slot.rpm_limit > 0 ? Math.min(100, Math.round((slot.rpm_used / slot.rpm_limit) * 100)) : 0;
  const tpmPct =
    slot.tpm_limit > 0 ? Math.min(100, Math.round((slot.tpm_used / slot.tpm_limit) * 100)) : 0;

  const statusConfig = {
    healthy: {
      label: "HEALTHY",
      badge: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
      bar: "bg-emerald-400",
      cardBorder: "border-slate-800/90",
    },
    warming: {
      label: "WARMING",
      badge: "border-sky-500/40 bg-sky-500/15 text-sky-300",
      bar: "bg-sky-400",
      cardBorder: "border-sky-500/35",
    },
    near_limit: {
      label: "NEAR 85% CAP",
      badge: "border-amber-500/40 bg-amber-500/15 text-amber-300",
      bar: "bg-amber-400",
      cardBorder: "border-amber-500/45",
    },
    cooldown: {
      label: `COOLDOWN (${slot.cooldown_remaining_seconds}s)`,
      badge: "border-rose-500/40 bg-rose-500/15 text-rose-300",
      bar: "bg-rose-400",
      cardBorder: "border-rose-500/45",
    },
  }[slot.status];

  return (
    <div
      className={`rounded-xl border ${statusConfig.cardBorder} bg-slate-900/65 p-4 sm:p-5 flex flex-col justify-between`}
    >
      <div>
        {/* Card Top Row */}
        <div className="flex items-start justify-between gap-2">
          <div>
            <div className="flex items-center gap-2">
              <span className="font-mono text-xs font-semibold text-slate-100">
                {slot.slot_id}
              </span>
              <span className="rounded bg-slate-950 px-1.5 py-0.5 font-mono text-[10px] uppercase text-sky-300 border border-slate-800">
                {slot.tier}
              </span>
            </div>
            <div className="mt-1 font-mono text-[11px] text-slate-400">
              {slot.provider} · <span className="text-slate-200">{slot.model}</span>
            </div>
          </div>

          <span
            className={`rounded border px-2 py-0.5 font-mono text-[10px] font-semibold ${statusConfig.badge}`}
          >
            {statusConfig.label}
          </span>
        </div>

        {/* Masked Key & Capability Badges */}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded border border-slate-800/90 bg-slate-950/70 px-2.5 py-1.5 font-mono text-[11px]">
          <span className="text-slate-400">
            Key: <span className="text-slate-200">{slot.masked_key}</span>
          </span>
          <div className="flex items-center gap-1.5 text-[10px]">
            {slot.supports_vision && (
              <span className="inline-flex items-center gap-0.5 text-emerald-300">
                <Eye className="h-3 w-3" />
                Vision
              </span>
            )}
            {slot.supports_json && <span className="text-sky-300">JSON</span>}
          </div>
        </div>

        {/* RPM Gauge with 85% Headroom Marker */}
        <div className="mt-3.5 space-y-2.5">
          <div>
            <div className="flex items-center justify-between font-mono text-[11px] mb-1">
              <span className="text-slate-400">RPM Window</span>
              <span className="text-slate-200">
                {slot.rpm_used} / {slot.rpm_limit} ({rpmPct}%)
              </span>
            </div>
            <div className="relative h-2 w-full rounded-full bg-slate-800 overflow-hidden">
              <div
                className={`h-full rounded-full transition-all ${statusConfig.bar}`}
                style={{ width: `${rpmPct}%` }}
              />
              <div
                title={`${headroomPct}% Proactive Rotation Threshold`}
                className="absolute top-0 bottom-0 w-[2px] bg-slate-200/70"
                style={{ left: `${headroomPct}%` }}
              />
            </div>
          </div>

          <div>
            <div className="flex items-center justify-between font-mono text-[11px] mb-1">
              <span className="text-slate-400">TPM Window</span>
              <span className="text-slate-200">
                {(slot.tpm_used / 1000).toFixed(1)}k / {(slot.tpm_limit / 1000).toFixed(0)}k (
                {tpmPct}%)
              </span>
            </div>
            <div className="relative h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
              <div
                className="h-full rounded-full bg-sky-400/80 transition-all"
                style={{ width: `${tpmPct}%` }}
              />
            </div>
          </div>
        </div>
      </div>

      {/* Latency & 429 Counter Footer */}
      <div className="mt-4 flex items-center justify-between border-t border-slate-800/80 pt-2.5 font-mono text-[11px] text-slate-400">
        <span className="inline-flex items-center gap-1">
          <Clock className="h-3 w-3 text-sky-400" />
          EWMA: <span className="text-slate-200">{Math.round(slot.ewma_latency_ms)}ms</span>
        </span>
        <span>
          Calls: <span className="text-slate-200">{slot.total_calls}</span>
        </span>
        <span>
          429s:{" "}
          <span className={slot.total_429s > 0 ? "text-amber-300" : "text-emerald-400"}>
            {slot.total_429s}
          </span>
        </span>
      </div>
    </div>
  );
}
