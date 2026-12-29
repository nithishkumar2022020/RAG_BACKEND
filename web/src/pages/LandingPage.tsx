import React, { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  Check,
  CheckCircle2,
  Cpu,
  Database,
  ExternalLink,
  FileCheck2,
  FlaskConical,
  KeyRound,
  Layers,
  Lock,
  Plus,
  Search,
  ShieldCheck,
  Trash2,
  Volume2,
  VolumeX,
  X,
  XCircle,
  Zap,
} from "lucide-react";
import PublicNavbar from "../components/PublicNavbar";
import PublicFooter from "../components/PublicFooter";
import { api, loadBrowserBYOK, saveBrowserBYOK } from "../lib/api";
import { useAuth } from "../lib/auth";
import { isSoundEnabled, playForensicTone, setSoundEnabled } from "../lib/sound";
import type { BrowserBYOKStore, BYOKProvider } from "../types";

interface HeroClaimDemo {
  id: string;
  label: string;
  status: "supported" | "partial" | "contradicted";
  claimUuid: string;
  claimText: string;
  spans: {
    id: string;
    citation: string;
    title: string;
    venue: string;
    doi: string;
    url: string;
    locator: string;
    rrfScore: string;
    excerpt: string;
  }[];
}

const HERO_CLAIM_DEMOS: HeroClaimDemo[] = [
  {
    id: "supported-rag",
    label: "Claim #1 · Supported",
    status: "supported",
    claimUuid: "40000000-0000-4000-8000-000000000002",
    claimText:
      "Coupling non-parametric dense retrieval marginalization with adaptive critique tokens (ISREL, ISSUP) cuts extrinsic hallucination while raising long-form ASQA citation precision to 67.8% and recall to 71.3%.",
    spans: [
      {
        id: "lewis-p3",
        citation: "Lewis et al. 2020, p. 3",
        title: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        venue: "NeurIPS 2020",
        doi: "10.48550/arxiv.2005.11401",
        url: "https://arxiv.org/abs/2005.11401",
        locator: "[p. 3 · 120–645]",
        rrfScore: "RRF 0.0328",
        excerpt:
          "RAG-Sequence conditions the entire generated output on the same retrieved top-K latent documents, whereas RAG-Token allows the generator to marginalize over different retrieved documents per target token, substantially reducing extrinsic hallucination (42.7% vs. 7.1% human preference).",
      },
      {
        id: "asai-p6",
        citation: "Asai et al. 2023, p. 6",
        title: "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
        venue: "ICLR 2024",
        doi: "10.48550/arxiv.2310.11511",
        url: "https://arxiv.org/abs/2310.11511",
        locator: "[p. 6 · 95–660]",
        rrfScore: "RRF 0.0325",
        excerpt:
          "Segment-level beam search weighted by ISSUP and ISREL critique probabilities boosts ASQA citation precision to 67.8% and citation recall to 71.3%, outperforming fixed-k retrieval-augmented baselines by more than 15 percentage points.",
      },
    ],
  },
  {
    id: "contradicted-context",
    label: "Claim #6 · Contradicted",
    status: "contradicted",
    claimUuid: "40000000-0000-4000-8000-000000000006",
    claimText:
      "Hypothesis: Expanding LLM context windows to 32K+ tokens and retrieving 20+ passages monotonically improves multi-document citation accuracy without reranking.",
    spans: [
      {
        id: "liu-p4",
        citation: "Liu et al. 2024, p. 4",
        title: "Lost in the Middle: How Language Models Use Long Contexts",
        venue: "TACL 2024",
        doi: "10.1162/tacl_a_00638",
        url: "https://doi.org/10.1162/tacl_a_00638",
        locator: "[p. 4 · 105–680]",
        rrfScore: "RRF 0.0331",
        excerpt:
          "When language models answer questions over 20 retrieved documents where only one contains the gold answer, accuracy follows a pronounced U-shaped curve: accuracy drops by >20 percentage points when supporting evidence sits in the middle.",
      },
      {
        id: "yan-p6",
        citation: "Yan et al. 2024, p. 6",
        title: "Corrective Retrieval Augmented Generation",
        venue: "arXiv 2024",
        doi: "10.48550/arxiv.2401.15884",
        url: "https://arxiv.org/abs/2401.15884",
        locator: "[p. 6 · 115–650]",
        rrfScore: "RRF 0.0319",
        excerpt:
          "Decompose-then-recompose knowledge-strip filtering removes irrelevant intra-chunk sentences before synthesis, yielding +19.0 FactScore gains on Biography over unfiltered retrieval prompts.",
      },
    ],
  },
];

const AGENT_ROUTING_LANES = [
  {
    agent: "QueryStrategist",
    task: "3 orthogonal sub-queries",
    slot: "Gemini Key #1",
    model: "gemini-2.5-flash",
    rpm: "6 / 15 RPM",
    pct: 40,
    latency: "410ms",
    accent: "emerald",
  },
  {
    agent: "GapReflector",
    task: "Round 1–2 coverage audit",
    slot: "Groq LPU",
    model: "llama-3.3-70b-versatile",
    rpm: "14 / 30 RPM",
    pct: 47,
    latency: "185ms",
    accent: "sky",
  },
  {
    agent: "PaperSynthesizer",
    task: "UUID claim verification",
    slot: "Gemini Key #2",
    model: "gemini-2.5-flash",
    rpm: "5 / 15 RPM",
    pct: 33,
    latency: "620ms",
    accent: "emerald",
  },
];

const BYOK_PROVIDERS: {
  id: BYOKProvider;
  label: string;
  placeholder: string;
  freeTierNote: string;
}[] = [
  {
    id: "gemini",
    label: "Google Gemini",
    placeholder: "AIzaSy...",
    freeTierNote: "Free AI Studio key · gemini-2.5-flash + embeddings + vision",
  },
  {
    id: "groq",
    label: "Groq LPU",
    placeholder: "gsk_...",
    freeTierNote: "Free Developer tier · sub-200ms llama-3.3-70b-versatile",
  },
  {
    id: "github_models",
    label: "GitHub Models",
    placeholder: "ghp_...",
    freeTierNote: "Free GitHub PAT · GPT-4o + GPT-4o-mini Vision + DeepSeek-R1",
  },
  {
    id: "mistral",
    label: "Mistral Free",
    placeholder: "mistral-key...",
    freeTierNote: "La Plateforme Free · Pixtral Vision + Mistral LaTeX/Table OCR",
  },
  {
    id: "cerebras",
    label: "Cerebras",
    placeholder: "csk-...",
    freeTierNote: "Free Wafer-scale inference · ~2,000 tok/s llama-3.3-70b",
  },
  {
    id: "sambanova",
    label: "SambaNova",
    placeholder: "sambanova-key...",
    freeTierNote: "Free RDU Cloud · ultra-fast Llama-3.3-70B-Instruct",
  },
  {
    id: "voyage",
    label: "Voyage AI (200M)",
    placeholder: "pa-...",
    freeTierNote: "200M Free Trial Tokens · SOTA Academic Embeddings + Rerank-2",
  },
  {
    id: "jina",
    label: "Jina AI (10M)",
    placeholder: "jina_...",
    freeTierNote: "10M Free Trial Tokens · Matryoshka 768d + Reranker v2",
  },
  {
    id: "cohere",
    label: "Cohere Rerank",
    placeholder: "cohere-key...",
    freeTierNote: "1,000 Free Reranks/mo · Cross-Encoder Rerank v3.5",
  },
  {
    id: "openrouter",
    label: "OpenRouter",
    placeholder: "sk-or-v1-...",
    freeTierNote: "Supports :free community models & 200+ providers",
  },
  {
    id: "openai",
    label: "OpenAI",
    placeholder: "sk-proj-...",
    freeTierNote: "Standard OpenAI key for strict enterprise workflows",
  },
];

function highlightEmpiricalMetrics(text: string, isContradicted: boolean): React.ReactNode {
  const parts = text.split(
    /(>20 percentage points|42\.7% vs\. 7\.1%|67\.8%|71\.3%|\+19\.0 FactScore|more than 15 percentage points)/g,
  );
  return parts.map((part, idx) => {
    if (
      /^(>20 percentage points|42\.7% vs\. 7\.1%|67\.8%|71\.3%|\+19\.0 FactScore|more than 15 percentage points)$/.test(
        part,
      )
    ) {
      return (
        <mark
          key={idx}
          className={`rounded px-1 py-0.5 font-mono text-[11px] font-semibold ${
            isContradicted
              ? "bg-rose-500/25 text-rose-200 border border-rose-400/40"
              : "bg-emerald-500/20 text-emerald-200 border border-emerald-400/35"
          }`}
        >
          {part}
        </mark>
      );
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
}

export default function LandingPage() {
  const navigate = useNavigate();
  const { signInAsVisitorBYOK } = useAuth();

  const [selectedHeroClaimIdx, setSelectedHeroClaimIdx] = useState(0);
  const [focusedSpanId, setFocusedSpanId] = useState<string>("lewis-p3");
  const [byokOpen, setByokOpen] = useState(false);
  const [sfxOn, setSfxOn] = useState<boolean>(() => isSoundEnabled());
  const [burstSimActive, setBurstSimActive] = useState<boolean>(false);
  const [latencyTick, setLatencyTick] = useState<number>(0);

  // Browser BYOK Modal state
  const [byokStore, setByokStore] = useState<BrowserBYOKStore>(() => loadBrowserBYOK());
  const [selectedProvider, setSelectedProvider] = useState<BYOKProvider>("gemini");
  const [draftKeyInput, setDraftKeyInput] = useState("");
  const [verifyState, setVerifyState] = useState<{
    status: "idle" | "checking" | "valid" | "invalid";
    detail?: string;
  }>({ status: "idle" });

  const activeClaim = HERO_CLAIM_DEMOS[selectedHeroClaimIdx];
  const isContradictedMode = activeClaim.status === "contradicted";

  useEffect(() => {
    const id = window.setInterval(() => {
      setLatencyTick((t) => (t + 1) % 4);
    }, 2400);
    return () => window.clearInterval(id);
  }, []);

  const trigger429BurstSimulation = () => {
    playForensicTone("failover");
    setBurstSimActive(true);
    window.setTimeout(() => {
      setBurstSimActive(false);
    }, 3600);
  };

  const toggleSoundPref = () => {
    const next = !sfxOn;
    setSfxOn(next);
    setSoundEnabled(next);
    if (next) {
      playForensicTone("tick");
    }
  };

  useEffect(() => {
    if (activeClaim.spans[0]) {
      setFocusedSpanId(activeClaim.spans[0].id);
    }
  }, [selectedHeroClaimIdx, activeClaim]);

  useEffect(() => {
    if (!byokOpen) return;
    setByokStore(loadBrowserBYOK());
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setByokOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [byokOpen]);

  const totalConfiguredKeys = Object.values(byokStore.keys).reduce(
    (sum, arr) => sum + (Array.isArray(arr) ? arr.filter(Boolean).length : 0),
    0,
  );

  const handleAddBrowserKey = () => {
    const tokens = draftKeyInput
      .split(/[\n,]+/)
      .map((k) => k.trim())
      .filter(Boolean);
    if (tokens.length === 0) return;

    const existing = byokStore.keys[selectedProvider] || [];
    const merged = Array.from(new Set([...existing, ...tokens]));
    const updated: BrowserBYOKStore = {
      ...byokStore,
      keys: {
        ...byokStore.keys,
        [selectedProvider]: merged,
      },
    };
    setByokStore(updated);
    saveBrowserBYOK(updated);
    signInAsVisitorBYOK();
    setDraftKeyInput("");
    setVerifyState({
      status: "valid",
      detail: `Saved ${tokens.length} ${selectedProvider.toUpperCase()} key${tokens.length > 1 ? "s" : ""} in Browser-Only storage.`,
    });
  };

  const handleVerifyAndSaveKey = async () => {
    const firstKey = draftKeyInput
      .split(/[\n,]+/)
      .map((k) => k.trim())
      .find(Boolean);
    if (!firstKey) return;

    setVerifyState({ status: "checking", detail: "Pinging provider endpoint..." });
    try {
      const res = await api.verifyKey(selectedProvider, firstKey);
      if (res.valid) {
        handleAddBrowserKey();
        setVerifyState({
          status: "valid",
          detail: `Verified ${res.provider} (${res.model}) in ${Math.round(res.latency_ms)}ms & saved locally.`,
        });
      } else {
        setVerifyState({
          status: "invalid",
          detail: res.error || "Key rejected by provider. Check prefix or quota.",
        });
      }
    } catch {
      // Offline backend: still allow saving to browser-only store cleanly
      handleAddBrowserKey();
      setVerifyState({
        status: "valid",
        detail:
          "Saved directly to Browser-Only storage (X-SYNQRA-BYOK header ready when backend connects).",
      });
    }
  };

  const handleRemoveProviderKey = (provider: BYOKProvider, index: number) => {
    const list = [...(byokStore.keys[provider] || [])];
    list.splice(index, 1);
    const nextKeys = { ...byokStore.keys };
    if (list.length > 0) {
      nextKeys[provider] = list;
    } else {
      delete nextKeys[provider];
    }
    const updated: BrowserBYOKStore = { ...byokStore, keys: nextKeys };
    setByokStore(updated);
    saveBrowserBYOK(updated);
    signInAsVisitorBYOK();
  };

  const handleToggleStrictByok = () => {
    const updated: BrowserBYOKStore = {
      ...byokStore,
      strict_byok: !byokStore.strict_byok,
    };
    setByokStore(updated);
    saveBrowserBYOK(updated);
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      <PublicNavbar onOpenByokModal={() => setByokOpen(true)} />

      <main className="flex-1">
        {/* ==================== EDITORIAL HERO & INTERACTIVE PREVIEW ==================== */}
        <section className="relative overflow-hidden border-b border-slate-800/80">
          {/* Volumetric Top-Horizon Aurora Stage (shifts Emerald -> Crimson on Contradiction) */}
          <div
            aria-hidden="true"
            className={`pointer-events-none absolute inset-0 transition-all duration-700 ${
              isContradictedMode ? "synqra-crown-crimson" : "synqra-crown-emerald"
            }`}
          />
          {/* Precision Optical Grid */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 bg-[linear-gradient(to_right,rgba(51,65,85,0.24)_1px,transparent_1px),linear-gradient(to_bottom,rgba(51,65,85,0.24)_1px,transparent_1px)] bg-[size:56px_56px] [mask-image:radial-gradient(ellipse_85%_72%_at_50%_22%,#000_52%,transparent_100%)]"
          />

          <div className="relative mx-auto max-w-7xl px-4 pt-12 pb-16 sm:px-6 lg:px-8 lg:pt-16 lg:pb-24">
            <div className="grid grid-cols-1 items-start gap-12 lg:grid-cols-12 lg:gap-10">
              {/* Left 5 Columns: Editorial Thesis & CTAs */}
              <div className="lg:col-span-5 lg:pt-2">
                <div
                  className={`inline-flex items-center gap-2 rounded-md border px-3 py-1 font-mono text-[11px] uppercase tracking-wider transition-colors duration-300 ${
                    isContradictedMode
                      ? "border-rose-500/45 bg-rose-500/15 text-rose-200"
                      : "border-emerald-500/35 bg-emerald-500/10 text-emerald-300"
                  }`}
                >
                  <ShieldCheck
                    className={`h-3.5 w-3.5 ${
                      isContradictedMode ? "text-rose-400" : "text-emerald-400"
                    }`}
                  />
                  <span>
                    {isContradictedMode
                      ? "Hallucination Intercept Active · Hard Export Lock"
                      : "Deterministic UUID Evidence Provenance"}
                  </span>
                </div>

                <h1 className="mt-5 font-display text-4xl leading-[1.03] tracking-[-0.02em] text-white sm:text-5xl lg:text-[3.55rem]">
                  Every claim locked to the exact page.{" "}
                  <span
                    className={`italic transition-colors duration-500 ${
                      isContradictedMode ? "text-rose-300" : "text-emerald-300"
                    }`}
                  >
                    Zero fabricated citations.
                  </span>
                </h1>

                <p className="mt-5 max-w-xl text-base leading-relaxed text-slate-300">
                  SYNQRA Scholar fans out across <strong className="text-slate-100">5 live scholarly indices</strong>,
                  fuses 768-d semantic vectors with exact BM25 identifiers via{" "}
                  <span className="font-mono text-xs text-emerald-300">RRF (k=60)</span>, and
                  blocks any sentence whose claim UUID fails byte-offset verification before you
                  export to LaTeX, BibTeX, DOCX, or Markdown.
                </p>

                {/* Primary & Secondary CTAs */}
                <div className="mt-8 flex flex-col gap-3 sm:flex-row sm:flex-wrap">
                  <Link
                    to="/demo"
                    className="inline-flex items-center justify-center gap-2 rounded-md bg-emerald-400 px-5 py-3 text-sm font-semibold text-slate-950 shadow-[0_0_32px_-6px_rgba(52,211,153,0.65)] transition-all hover:bg-emerald-300 hover:shadow-[0_0_40px_-4px_rgba(52,211,153,0.85)] focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400"
                  >
                    <FlaskConical className="h-4 w-4" />
                    <span>Inspect Live Paper Audit (0 Tokens)</span>
                    <ArrowRight className="h-4 w-4" />
                  </Link>

                  <Link
                    to="/app"
                    className="inline-flex items-center justify-center gap-2 rounded-md border border-slate-700 bg-slate-900/95 px-5 py-3 text-sm font-medium text-slate-100 shadow-[inset_0_1px_0_rgba(255,255,255,0.08)] transition-colors hover:border-emerald-400/50 hover:bg-slate-800"
                  >
                    <span>Launch Research Studio</span>
                    <ArrowUpRight className="h-4 w-4 text-emerald-400" />
                  </Link>
                </div>

                {/* Inline Visitor BYOK Quick Trigger */}
                <div className="mt-5 rounded-lg border border-slate-800/90 bg-slate-900/60 p-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <KeyRound className="h-4 w-4 text-sky-400 shrink-0" />
                      <span className="text-xs font-medium text-slate-200">
                        Want live AI immediately without creating an account?
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => setByokOpen(true)}
                      className="inline-flex items-center gap-1.5 rounded border border-sky-500/35 bg-sky-500/10 px-2.5 py-1 font-mono text-xs text-sky-300 transition-colors hover:bg-sky-500/20 cursor-pointer"
                    >
                      <span>
                        {totalConfiguredKeys > 0
                          ? `Manage Browser Keys (${totalConfiguredKeys})`
                          : "Paste Gemini / Groq Key"}
                      </span>
                      <ArrowRight className="h-3 w-3" />
                    </button>
                  </div>
                  <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
                    Browser-Only keys stay in local storage, travel exclusively via TLS{" "}
                    <code className="font-mono text-[11px] text-slate-300">X-SYNQRA-BYOK</code>, and
                    are never persisted to disk or PostgreSQL.
                  </p>
                </div>

                {/* Fact Strip */}
                <dl className="mt-7 grid grid-cols-3 gap-4 border-t border-slate-800/80 pt-5">
                  <div>
                    <dt className="text-xs text-slate-400">Scholarly APIs</dt>
                    <dd className="mt-0.5 font-mono text-sm font-medium text-slate-100">
                      5 Live Indices
                    </dd>
                  </div>
                  <div>
                    <dt className="text-xs text-slate-400">Retrieval Engine</dt>
                    <dd className="mt-0.5 font-mono text-sm font-medium text-emerald-300">
                      HNSW + GIN RRF
                    </dd>
                  </div>
                  <div>
                    <dt className="text-xs text-slate-400">429 Failover</dt>
                    <dd className="mt-0.5 font-mono text-sm font-medium text-sky-300">
                      &lt;50ms @ 85% Cap
                    </dd>
                  </div>
                </dl>
              </div>

              {/* Right 7 Columns: Interactive Claim ↔ Span & Multi-Key Slot Apparatus */}
              <div className="lg:col-span-7">
                <div
                  className={`relative rounded-xl border bg-slate-900/85 backdrop-blur-md overflow-hidden transition-all duration-500 ${
                    isContradictedMode
                      ? "border-rose-500/60 synqra-apparatus-crimson"
                      : "border-emerald-500/35 synqra-apparatus-emerald"
                  }`}
                >
                  {/* Sweeping Optical Laser Scanline */}
                  <div
                    aria-hidden="true"
                    className={`synqra-scanline pointer-events-none absolute inset-x-0 top-0 z-10 h-[2px] ${
                      isContradictedMode
                        ? "bg-gradient-to-r from-transparent via-rose-400/80 to-transparent"
                        : "bg-gradient-to-r from-transparent via-emerald-400/65 to-transparent"
                    }`}
                  />

                  {/* Apparatus Header Bar */}
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/90 bg-slate-950/90 px-4 py-3">
                    <div className="flex items-center gap-2">
                      <FileCheck2
                        className={`h-4 w-4 ${
                          isContradictedMode ? "text-rose-400" : "text-emerald-400"
                        }`}
                      />
                      <span className="text-xs font-semibold tracking-tight text-slate-100">
                        Forensic Claim ↔ Byte-Span Apparatus
                      </span>
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5">
                      {HERO_CLAIM_DEMOS.map((demo, idx) => {
                        const active = idx === selectedHeroClaimIdx;
                        const isSupported = demo.status === "supported";
                        return (
                          <button
                            key={demo.id}
                            type="button"
                            onClick={() => {
                              setSelectedHeroClaimIdx(idx);
                              playForensicTone(
                                demo.status === "contradicted" ? "contradicted" : "supported",
                              );
                            }}
                            className={`rounded px-2.5 py-1 font-mono text-[11px] font-medium transition-all cursor-pointer ${
                              active
                                ? isSupported
                                  ? "bg-emerald-500/25 text-emerald-200 border border-emerald-400/60 shadow-[0_0_18px_-4px_rgba(52,211,153,0.55)]"
                                  : "bg-rose-500/25 text-rose-200 border border-rose-400/70 shadow-[0_0_20px_-4px_rgba(244,63,94,0.65)]"
                                : "border border-slate-800 bg-slate-900 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                            }`}
                          >
                            {demo.label}
                          </button>
                        );
                      })}
                      <button
                        type="button"
                        onClick={toggleSoundPref}
                        title={sfxOn ? "Mute procedural audio cues" : "Enable procedural audio cues"}
                        className="inline-flex items-center gap-1 rounded border border-slate-800 bg-slate-900 px-2 py-1 font-mono text-[10px] text-slate-400 hover:border-slate-700 hover:text-slate-200 cursor-pointer"
                      >
                        {sfxOn ? (
                          <Volume2 className="h-3 w-3 text-emerald-400" />
                        ) : (
                          <VolumeX className="h-3 w-3 text-slate-500" />
                        )}
                        <span>{sfxOn ? "SFX" : "MUTE"}</span>
                      </button>
                    </div>
                  </div>

                  {/* Split Manuscript Claim vs Linked Paper Spans */}
                  <div className="grid grid-cols-1 divide-y divide-slate-800/80 md:grid-cols-12 md:divide-x md:divide-y-0">
                    {/* Synthesized Claim Column */}
                    <div
                      className={`p-4 sm:p-5 md:col-span-5 flex flex-col justify-between transition-colors duration-300 ${
                        isContradictedMode ? "bg-rose-950/20" : "bg-slate-950/45"
                      }`}
                    >
                      <div>
                        <div className="flex items-center justify-between gap-2">
                          {activeClaim.status === "supported" ? (
                            <span className="inline-flex items-center gap-1.5 rounded border border-emerald-400/50 bg-emerald-500/20 px-2 py-0.5 font-mono text-[11px] font-semibold text-emerald-200">
                              <CheckCircle2 className="h-3 w-3 text-emerald-300" />
                              VERIFIED · EXPORT CLEARED
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1.5 rounded border border-rose-400/60 bg-rose-500/25 px-2 py-0.5 font-mono text-[11px] font-semibold text-rose-200">
                              <XCircle className="h-3 w-3 text-rose-300" />
                              CONTRADICTED · BLOCKED
                            </span>
                          )}
                          <span className="font-mono text-[10px] text-slate-400">
                            UUID · {activeClaim.claimUuid.slice(-6)}
                          </span>
                        </div>

                        <p className="mt-3.5 text-sm leading-relaxed text-slate-100">
                          {activeClaim.claimText}
                        </p>

                        {/* Bound Citation Chips */}
                        <div className="mt-4 flex flex-wrap gap-1.5">
                          {activeClaim.spans.map((span) => {
                            const selected = focusedSpanId === span.id;
                            return (
                              <button
                                key={span.id}
                                type="button"
                                onClick={() => {
                                  setFocusedSpanId(span.id);
                                  playForensicTone("tick");
                                }}
                                className={`inline-flex items-center gap-1 rounded px-2 py-1 font-mono text-[11px] transition-all cursor-pointer ${
                                  selected
                                    ? isContradictedMode
                                      ? "bg-rose-500/25 text-rose-100 border border-rose-400/60"
                                      : "bg-emerald-500/25 text-emerald-100 border border-emerald-400/60"
                                    : "bg-slate-900 text-slate-300 border border-slate-800 hover:border-slate-700"
                                }`}
                              >
                                <span>[{span.citation}]</span>
                              </button>
                            );
                          })}
                        </div>
                      </div>

                      <div className="mt-5 border-t border-slate-800/80 pt-3">
                        <div className="flex items-center justify-between text-[11px] text-slate-400">
                          <span>Deterministic Gate</span>
                          <span
                            className={`font-mono font-medium ${
                              isContradictedMode ? "text-rose-300" : "text-emerald-400"
                            }`}
                          >
                            {isContradictedMode
                              ? "2/2 Refuting Spans Locked"
                              : `${activeClaim.spans.length}/${activeClaim.spans.length} UUIDs Verified`}
                          </span>
                        </div>
                      </div>
                    </div>

                    {/* Linked Evidence Spans Column */}
                    <div className="p-4 sm:p-5 md:col-span-7 space-y-3">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-medium text-slate-200">
                          {isContradictedMode
                            ? `Refuting Primary-Source Spans (${activeClaim.spans.length})`
                            : `Bound Primary-Source Spans (${activeClaim.spans.length})`}
                        </span>
                        <Link
                          to="/demo"
                          className="inline-flex items-center gap-1 font-mono text-[11px] text-emerald-400 hover:text-emerald-300"
                        >
                          <span>Audit all 10 spans</span>
                          <ArrowRight className="h-3 w-3" />
                        </Link>
                      </div>

                      {activeClaim.spans.map((span) => {
                        const isFocused = focusedSpanId === span.id;
                        return (
                          <div
                            key={span.id}
                            onClick={() => {
                              setFocusedSpanId(span.id);
                              playForensicTone("tick");
                            }}
                            className={`rounded-lg border p-3.5 transition-all cursor-pointer ${
                              isFocused
                                ? isContradictedMode
                                  ? "border-rose-500/60 bg-rose-950/30 shadow-[0_0_24px_-8px_rgba(244,63,94,0.4)]"
                                  : "border-emerald-500/55 bg-emerald-950/25 shadow-[0_0_24px_-8px_rgba(16,185,129,0.35)]"
                                : "border-slate-800/90 bg-slate-950/60 hover:border-slate-700"
                            }`}
                          >
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <div className="flex items-center gap-2">
                                <span
                                  className={`font-mono text-xs font-semibold ${
                                    isContradictedMode ? "text-rose-300" : "text-emerald-300"
                                  }`}
                                >
                                  {span.citation}
                                </span>
                                <span className="rounded bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-slate-200 border border-slate-700/80">
                                  {span.locator}
                                </span>
                              </div>
                              <span className="font-mono text-[10px] text-sky-300">
                                {span.rrfScore}
                              </span>
                            </div>

                            <p className="mt-2 text-xs leading-relaxed text-slate-200">
                              &ldquo;{highlightEmpiricalMetrics(span.excerpt, isContradictedMode)}&rdquo;
                            </p>

                            <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/70 pt-2 text-[11px] text-slate-400">
                              <span className="truncate max-w-[240px] sm:max-w-xs">
                                {span.venue} · <span className="font-mono">{span.doi}</span>
                              </span>
                              <a
                                href={span.url}
                                target="_blank"
                                rel="noopener noreferrer"
                                onClick={(e) => e.stopPropagation()}
                                className="inline-flex items-center gap-1 font-mono text-[10px] text-slate-300 hover:text-emerald-300"
                              >
                                <span>DOI</span>
                                <ExternalLink className="h-2.5 w-2.5" />
                              </a>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  {/* Multi-Key Orchestrator Slot Balancer Strip + Live 429 Burst Simulator */}
                  <div className="border-t border-slate-800/90 bg-slate-950/90 px-4 py-3.5 sm:px-5">
                    <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <Activity
                          className={`h-3.5 w-3.5 ${
                            burstSimActive ? "text-amber-400 animate-pulse" : "text-sky-400"
                          }`}
                        />
                        <span className="text-xs font-semibold text-slate-100">
                          8-Cloud Multi-Key Slot Balancer
                        </span>
                        <span
                          className={`rounded px-1.5 py-0.5 font-mono text-[10px] border transition-colors ${
                            burstSimActive
                              ? "bg-amber-500/20 text-amber-200 border-amber-400/50"
                              : "bg-sky-500/10 text-sky-300 border-sky-500/25"
                          }`}
                        >
                          {burstSimActive
                            ? "ROTATED @ 93% CAP · 18ms FAILOVER · 0×429"
                            : "85% Headroom Pre-Emption · 0 HTTP 429s"}
                        </span>
                      </div>

                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={trigger429BurstSimulation}
                          className="inline-flex items-center gap-1 rounded border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-amber-200 transition hover:bg-amber-500/25 cursor-pointer"
                        >
                          <Zap className="h-3 w-3 text-amber-300" />
                          <span>{burstSimActive ? "Rotating Live…" : "Simulate 429 Spike"}</span>
                        </button>
                        <Link
                          to="/architecture"
                          className="font-mono text-[11px] text-sky-400 hover:text-sky-300 inline-flex items-center gap-1"
                        >
                          <span>Pool</span>
                          <ArrowUpRight className="h-3 w-3" />
                        </Link>
                      </div>
                    </div>

                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                      {AGENT_ROUTING_LANES.map((lane, idx) => {
                        const baseMs = Number.parseInt(lane.latency, 10) || 400;
                        const jitter = ((latencyTick + idx) % 3 - 1) * 7;
                        const isThrottledSlot = burstSimActive && idx === 0;
                        const isAbsorbingSlot = burstSimActive && idx === 1;
                        const livePct = isThrottledSlot
                          ? 93
                          : isAbsorbingSlot
                            ? 76
                            : lane.pct + ((latencyTick + idx) % 2) * 4;
                        const liveRpm = isThrottledSlot
                          ? "14 / 15 RPM"
                          : isAbsorbingSlot
                            ? "23 / 30 RPM"
                            : lane.rpm;
                        const liveSlot = isThrottledSlot
                          ? "Gemini #1 → Cooldown Guard"
                          : isAbsorbingSlot
                            ? "Groq LPU (Absorbed Spill)"
                            : lane.slot;

                        return (
                          <div
                            key={lane.agent}
                            className={`rounded-md border px-3 py-2 transition-all duration-300 ${
                              isThrottledSlot
                                ? "border-amber-500/55 bg-amber-950/25"
                                : isAbsorbingSlot
                                  ? "border-emerald-400/55 bg-emerald-950/25"
                                  : "border-slate-800/90 bg-slate-900/75"
                            }`}
                          >
                            <div className="flex items-center justify-between gap-1">
                              <span className="font-mono text-[11px] font-medium text-slate-100">
                                {lane.agent}
                              </span>
                              <span
                                className={`font-mono text-[10px] ${
                                  isThrottledSlot ? "text-amber-300" : "text-emerald-400"
                                }`}
                              >
                                {isThrottledSlot ? "18ms hop" : `${baseMs + jitter}ms`}
                              </span>
                            </div>
                            <div className="mt-1 flex items-center gap-1 font-mono text-[10.5px] text-sky-300 truncate">
                              <span>&rarr; {liveSlot}</span>
                            </div>
                            <div className="mt-1.5 flex items-center justify-between gap-2">
                              <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-800">
                                <div
                                  className={`h-full rounded-full transition-all duration-500 ${
                                    isThrottledSlot ? "bg-amber-400" : "bg-emerald-400"
                                  }`}
                                  style={{ width: `${livePct}%` }}
                                />
                              </div>
                              <span className="font-mono text-[10px] text-slate-300">{liveRpm}</span>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* ==================== CORE ARCHITECTURAL PILLARS ==================== */}
        <section className="border-b border-slate-800/80 py-16 sm:py-20">
          <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
            <div className="max-w-3xl">
              <h2 className="font-display text-3xl text-slate-50 sm:text-4xl">
                Built like a peer-reviewed instrument, not a black-box wrapper.
              </h2>
              <p className="mt-3 text-base text-slate-400">
                Every subsystem is engineered to eliminate fabricated references, single-key rate
                limit stalls, and hidden cloud overage charges.
              </p>
            </div>

            <div className="mt-10 grid grid-cols-1 divide-y divide-slate-800/80 rounded-xl border border-slate-800/90 bg-slate-900/40 md:grid-cols-2 md:divide-x md:divide-y-0">
              {/* Pillar 1 */}
              <div className="p-6 sm:p-8 flex flex-col justify-between border-b border-slate-800/80">
                <div>
                  <div className="flex items-center justify-between">
                    <div className="flex h-9 w-9 items-center justify-center rounded-md border border-emerald-500/30 bg-emerald-500/10 text-emerald-400">
                      <Search className="h-4 w-4" />
                    </div>
                    <span className="font-mono text-xs text-slate-400">
                      OpenAlex · Crossref · arXiv · S2 · PubMed
                    </span>
                  </div>

                  <h3 className="mt-5 font-display text-2xl text-slate-100">
                    5-Provider Scholarly Discovery &amp; Citation Snowballing
                  </h3>
                  <p className="mt-2.5 text-sm leading-relaxed text-slate-400">
                    Queries fan out in parallel across OpenAlex, Crossref, arXiv, Semantic Scholar,
                    and PubMed/Europe PMC, deduplicating records by canonical DOI and SHA-256
                    content hash while expanding high-signal reference graphs.
                  </p>
                </div>

                <div className="mt-6 rounded-lg border border-slate-800/90 bg-slate-950/70 p-3.5 font-mono text-xs text-slate-300 space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="text-slate-400">OA Full-Text Waterfall</span>
                    <span className="text-emerald-400">SSRF-Safe Verified</span>
                  </div>
                  <p className="text-[11px] text-slate-400">
                    Blocks RFC1918/loopback/metadata IPs, enforces 20 MB stream ceilings, and
                    extracts pages via permissive BSD/Apache{" "}
                    <span className="text-slate-200">pypdf + pypdfium2</span>.
                  </p>
                </div>
              </div>

              {/* Pillar 2 */}
              <div className="p-6 sm:p-8 flex flex-col justify-between border-b border-slate-800/80">
                <div>
                  <div className="flex items-center justify-between">
                    <div className="flex h-9 w-9 items-center justify-center rounded-md border border-sky-500/30 bg-sky-500/10 text-sky-400">
                      <Database className="h-4 w-4" />
                    </div>
                    <span className="font-mono text-xs text-slate-400">
                      PostgreSQL 16 Unified Engine
                    </span>
                  </div>

                  <h3 className="mt-5 font-display text-2xl text-slate-100">
                    Single-Query Hybrid Vector + Full-Text RRF
                  </h3>
                  <p className="mt-2.5 text-sm leading-relaxed text-slate-400">
                    Dense 768-d semantic embeddings (<code className="font-mono text-xs text-slate-200">pgvector</code>{" "}
                    HNSW cosine) and exact lexical identifiers (<code className="font-mono text-xs text-slate-200">tsvector</code>{" "}
                    GIN) live in the same ACID PostgreSQL table and fuse via Reciprocal Rank Fusion.
                  </p>
                </div>

                <div className="mt-6 rounded-lg border border-slate-800/90 bg-slate-950/70 p-3.5 font-mono text-xs">
                  <div className="flex items-center justify-between text-slate-400">
                    <span>Reciprocal Rank Fusion (k = 60)</span>
                    <span className="text-sky-300">Zero Dual-Write Drift</span>
                  </div>
                  <div className="mt-1.5 text-[11px] text-emerald-300">
                    score(d) = 1/(60 + rank_hnsw(d)) + 1/(60 + rank_fts(d))
                  </div>
                </div>
              </div>

              {/* Pillar 3 */}
              <div className="p-6 sm:p-8 flex flex-col justify-between">
                <div>
                  <div className="flex items-center justify-between">
                    <div className="flex h-9 w-9 items-center justify-center rounded-md border border-amber-500/30 bg-amber-500/10 text-amber-400">
                      <Cpu className="h-4 w-4" />
                    </div>
                    <span className="font-mono text-xs text-slate-400">
                      Gemini · Groq · Cerebras · OpenRouter
                    </span>
                  </div>

                  <h3 className="mt-5 font-display text-2xl text-slate-100">
                    Zero-Downtime Multi-Key Orchestrator &amp; Dual-Mode BYOK
                  </h3>
                  <p className="mt-2.5 text-sm leading-relaxed text-slate-400">
                    Sliding-window RPM, TPM, and RPD gauges proactively rotate sub-agents to the
                    next healthy slot at 85% utilization before hitting rate limits, with{" "}
                    <span className="font-mono text-xs text-slate-200">&lt;50ms</span> failover on
                    transient 429s.
                  </p>
                </div>

                <div className="mt-6 rounded-lg border border-slate-800/90 bg-slate-950/70 p-3.5 font-mono text-xs text-slate-300 space-y-1">
                  <div className="flex items-center justify-between">
                    <span className="text-slate-400">Mode A: Ephemeral TLS Header</span>
                    <span className="text-emerald-400">0 Disk Writes</span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-slate-400">Mode B: Cross-Device Vault</span>
                    <span className="text-sky-300">AES-256-GCM + HKDF</span>
                  </div>
                </div>
              </div>

              {/* Pillar 4 */}
              <div className="p-6 sm:p-8 flex flex-col justify-between">
                <div>
                  <div className="flex items-center justify-between">
                    <div className="flex h-9 w-9 items-center justify-center rounded-md border border-emerald-500/30 bg-emerald-500/10 text-emerald-400">
                      <BookOpen className="h-4 w-4" />
                    </div>
                    <span className="font-mono text-xs text-slate-400">
                      MD · DOCX · LaTeX · BibTeX
                    </span>
                  </div>

                  <h3 className="mt-5 font-display text-2xl text-slate-100">
                    Deterministic UUID Citation Gate &amp; Human Review
                  </h3>
                  <p className="mt-2.5 text-sm leading-relaxed text-slate-400">
                    Every generated claim must bind to real <code className="font-mono text-xs text-slate-200">EvidenceSpan</code>{" "}
                    UUIDs classified as <span className="text-emerald-300">supported</span>,{" "}
                    <span className="text-amber-300">partial</span>, or{" "}
                    <span className="text-rose-300">contradicted</span>. Drafts remain locked in{" "}
                    <code className="font-mono text-xs text-slate-200">needs_review</code> until
                    researcher sign-off.
                  </p>
                </div>

                <div className="mt-6 rounded-lg border border-slate-800/90 bg-slate-950/70 p-3.5 font-mono text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-amber-300">needs_review</span>
                    <span className="text-slate-500">&rarr;</span>
                    <span className="text-slate-200">Side-by-Side Audit</span>
                    <span className="text-slate-500">&rarr;</span>
                    <span className="text-emerald-400">Publication Export</span>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* ==================== FOREVER-$0 & BYOK COMPARISON LEDGER ==================== */}
        <section className="border-b border-slate-800/80 py-16 sm:py-20 bg-slate-950">
          <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
            <div className="grid grid-cols-1 gap-10 lg:grid-cols-12">
              {/* Forever-$0 Cloud Ledger */}
              <div className="lg:col-span-7">
                <span className="font-mono text-xs text-emerald-400">
                  Transparent FinOps Architecture
                </span>
                <h2 className="mt-2 font-display text-3xl text-slate-50 sm:text-4xl">
                  Permanently $0.00/month at idle and steady academic load.
                </h2>
                <p className="mt-3 text-sm leading-relaxed text-slate-400">
                  Reference cloud RAG templates provision dedicated vector clusters, always-on VMs,
                  and uncapped log workspaces that bill $150–$350/month after 30-day trials expire.
                  SYNQRA Scholar runs strictly on permanent Always-Free cloud grants with hard
                  infrastructure billing caps.
                </p>

                <div className="mt-6 overflow-hidden rounded-xl border border-slate-800/90 bg-slate-900/50">
                  <table className="w-full text-left border-collapse text-xs">
                    <thead>
                      <tr className="border-b border-slate-800 bg-slate-950/80 text-slate-400">
                        <th className="py-3 px-4 font-medium">Layer</th>
                        <th className="py-3 px-4 font-medium">SYNQRA Forever-$0 Stack</th>
                        <th className="py-3 px-4 font-medium hidden sm:table-cell">
                          Replaced Paid Trap
                        </th>
                        <th className="py-3 px-4 font-medium text-right">Monthly Cost</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70 text-slate-300">
                      <tr>
                        <td className="py-3 px-4 font-medium text-slate-200">Web Edge CDN</td>
                        <td className="py-3 px-4">Cloudflare Pages (Unlimited static)</td>
                        <td className="py-3 px-4 text-slate-500 hidden sm:table-cell">
                          App Service / Paid SWA
                        </td>
                        <td className="py-3 px-4 text-right font-mono text-emerald-400">$0.00</td>
                      </tr>
                      <tr>
                        <td className="py-3 px-4 font-medium text-slate-200">API + Async Job</td>
                        <td className="py-3 px-4">
                          Azure Container Apps (minReplicas: 0, drain-and-exit worker)
                        </td>
                        <td className="py-3 px-4 text-slate-500 hidden sm:table-cell">
                          24/7 Polling Worker VM
                        </td>
                        <td className="py-3 px-4 text-right font-mono text-emerald-400">$0.00</td>
                      </tr>
                      <tr>
                        <td className="py-3 px-4 font-medium text-slate-200">Vector + FTS + SQL</td>
                        <td className="py-3 px-4">
                          Neon Serverless PG16 (pgvector HNSW + tsvector GIN)
                        </td>
                        <td className="py-3 px-4 text-slate-500 hidden sm:table-cell">
                          Managed Vector DB ($73+/mo)
                        </td>
                        <td className="py-3 px-4 text-right font-mono text-emerald-400">$0.00</td>
                      </tr>
                      <tr>
                        <td className="py-3 px-4 font-medium text-slate-200">PDF Object Store</td>
                        <td className="py-3 px-4">Cloudflare R2 (10 GB, $0 egress fees)</td>
                        <td className="py-3 px-4 text-slate-500 hidden sm:table-cell">
                          Blob Storage + Egress
                        </td>
                        <td className="py-3 px-4 text-right font-mono text-emerald-400">$0.00</td>
                      </tr>
                      <tr>
                        <td className="py-3 px-4 font-medium text-slate-200">Observability</td>
                        <td className="py-3 px-4">
                          Hard 0.15 GB/day cap (&le;4.65 GB/mo of 5 GB free tier)
                        </td>
                        <td className="py-3 px-4 text-slate-500 hidden sm:table-cell">
                          Uncapped Log Ingestion
                        </td>
                        <td className="py-3 px-4 text-right font-mono text-emerald-400">$0.00</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Dual-Mode BYOK & Zero Lock-In Card */}
              <div className="lg:col-span-5 flex flex-col justify-between rounded-xl border border-slate-800/90 bg-slate-900/60 p-6 sm:p-7">
                <div>
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-xs text-sky-400">Zero Vendor Lock-In</span>
                    <Lock className="h-4 w-4 text-sky-400" />
                  </div>
                  <h3 className="mt-2 font-display text-2xl text-slate-50 sm:text-3xl">
                    Three ways to power inference — your choice per session.
                  </h3>

                  <div className="mt-5 space-y-3.5">
                    <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3.5">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold text-slate-100">
                          1. Shared $0 Multi-Key Pool
                        </span>
                        <span className="font-mono text-[10px] text-emerald-400">Default</span>
                      </div>
                      <p className="mt-1 text-xs text-slate-400">
                        Automatic load-balancing across platform Gemini, Groq, Cerebras, and
                        OpenRouter slots—plus zero-token interactive demo access at any time.
                      </p>
                    </div>

                    <div className="rounded-lg border border-sky-500/30 bg-sky-950/15 p-3.5">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold text-slate-100">
                          2. Browser-Only Ephemeral BYOK
                        </span>
                        <span className="font-mono text-[10px] text-sky-300">No Account Needed</span>
                      </div>
                      <p className="mt-1 text-xs text-slate-400">
                        Keys stay in browser storage, pass per-request over TLS{" "}
                        <code className="font-mono text-[11px] text-slate-200">X-SYNQRA-BYOK</code>,
                        are scrubbed from telemetry, and never touch server databases.
                      </p>
                    </div>

                    <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3.5">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold text-slate-100">
                          3. AES-256-GCM Encrypted Server Vault
                        </span>
                        <span className="font-mono text-[10px] text-amber-300">Cross-Device</span>
                      </div>
                      <p className="mt-1 text-xs text-slate-400">
                        Signed-in researchers can store multiple keys per provider encrypted with
                        unique 96-bit nonces and HKDF-SHA256 tenant-isolated subkeys.
                      </p>
                    </div>
                  </div>
                </div>

                <div className="mt-6 flex flex-col gap-2.5 sm:flex-row">
                  <button
                    type="button"
                    onClick={() => setByokOpen(true)}
                    className="inline-flex flex-1 items-center justify-center gap-2 rounded-md border border-sky-500/40 bg-sky-500/15 px-4 py-2.5 text-xs font-semibold text-sky-200 transition-colors hover:bg-sky-500/25 cursor-pointer"
                  >
                    <KeyRound className="h-3.5 w-3.5" />
                    <span>Configure Browser BYOK</span>
                  </button>
                  <Link
                    to="/demo"
                    className="inline-flex flex-1 items-center justify-center gap-2 rounded-md bg-slate-100 px-4 py-2.5 text-xs font-semibold text-slate-950 transition-colors hover:bg-white"
                  >
                    <span>Explore 0-Token Demo</span>
                    <ArrowRight className="h-3.5 w-3.5" />
                  </Link>
                </div>
              </div>
            </div>
          </div>
        </section>
      </main>

      <PublicFooter />

      {/* ==================== QUICK VISITOR BYOK MODAL / DRAWER ==================== */}
      {byokOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="visitor-byok-title"
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm"
          onClick={() => setByokOpen(false)}
        >
          <div
            className="w-full max-w-xl rounded-xl border border-slate-800 bg-slate-900 shadow-2xl overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            {/* Modal Header */}
            <div className="flex items-start justify-between gap-4 border-b border-slate-800 bg-slate-950/80 px-5 py-4">
              <div>
                <div className="flex items-center gap-2">
                  <KeyRound className="h-4 w-4 text-sky-400" />
                  <h2 id="visitor-byok-title" className="font-display text-2xl text-slate-50">
                    Quick Visitor Browser-Only BYOK
                  </h2>
                </div>
                <p className="mt-1 text-xs text-slate-400">
                  Paste one or more free API keys (Gemini AI Studio, Groq, Cerebras, OpenRouter) to
                  unlock dedicated multi-key studio inference immediately—zero account required.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setByokOpen(false)}
                aria-label="Close BYOK modal"
                className="rounded-md p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100 cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {/* Modal Body */}
            <div className="p-5 space-y-4 max-h-[75vh] overflow-y-auto">
              {/* Provider Selector Pills */}
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-2">
                  Select Provider (supports multiple keys per provider for auto-rotation)
                </label>
                <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
                  {BYOK_PROVIDERS.map((p) => {
                    const active = selectedProvider === p.id;
                    const count = (byokStore.keys[p.id] || []).length;
                    return (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() => {
                          setSelectedProvider(p.id);
                          setVerifyState({ status: "idle" });
                        }}
                        className={`flex items-center justify-between rounded-md border px-2.5 py-2 text-xs font-medium transition-colors cursor-pointer ${
                          active
                            ? "border-sky-500/60 bg-sky-500/15 text-sky-200"
                            : "border-slate-800 bg-slate-950/60 text-slate-400 hover:text-slate-200"
                        }`}
                      >
                        <span className="truncate">{p.label.split(" ")[0]}</span>
                        {count > 0 && (
                          <span className="ml-1 rounded-full bg-emerald-500/20 px-1.5 font-mono text-[10px] text-emerald-300">
                            {count}
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>
                <p className="mt-1.5 text-[11px] text-slate-400">
                  {BYOK_PROVIDERS.find((p) => p.id === selectedProvider)?.freeTierNote}
                </p>
              </div>

              {/* Key Input */}
              <div>
                <label
                  htmlFor="visitor-byok-input"
                  className="block text-xs font-medium text-slate-300 mb-1.5"
                >
                  API Key(s) — comma or newline separated for multi-key pool
                </label>
                <div className="flex flex-col gap-2 sm:flex-row">
                  <input
                    id="visitor-byok-input"
                    type="password"
                    value={draftKeyInput}
                    onChange={(e) => setDraftKeyInput(e.target.value)}
                    placeholder={
                      BYOK_PROVIDERS.find((p) => p.id === selectedProvider)?.placeholder ||
                      "Paste API key..."
                    }
                    className="flex-1 rounded-md border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-xs text-slate-100 placeholder:text-slate-600 focus:border-sky-400 focus:outline-none"
                  />
                  <button
                    type="button"
                    disabled={!draftKeyInput.trim() || verifyState.status === "checking"}
                    onClick={handleVerifyAndSaveKey}
                    className="inline-flex items-center justify-center gap-1.5 rounded-md bg-sky-500 px-3.5 py-2 text-xs font-semibold text-slate-950 transition-colors hover:bg-sky-400 disabled:opacity-50 cursor-pointer"
                  >
                    <Plus className="h-3.5 w-3.5" />
                    <span>
                      {verifyState.status === "checking" ? "Verifying..." : "Verify & Add"}
                    </span>
                  </button>
                </div>

                {verifyState.status !== "idle" && verifyState.detail && (
                  <div
                    className={`mt-2 flex items-center gap-2 rounded-md border px-3 py-2 text-xs ${
                      verifyState.status === "valid"
                        ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                        : verifyState.status === "invalid"
                          ? "border-rose-500/30 bg-rose-500/10 text-rose-300"
                          : "border-slate-800 bg-slate-950 text-slate-300"
                    }`}
                  >
                    {verifyState.status === "valid" && <Check className="h-3.5 w-3.5 shrink-0" />}
                    {verifyState.status === "invalid" && (
                      <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                    )}
                    <span>{verifyState.detail}</span>
                  </div>
                )}
              </div>

              {/* Active Browser Keys List */}
              <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3.5">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-medium text-slate-300">
                    Active Browser-Only Slot Pool ({totalConfiguredKeys})
                  </span>
                  <label className="inline-flex items-center gap-2 text-xs text-slate-400 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={byokStore.strict_byok}
                      onChange={handleToggleStrictByok}
                      className="rounded border-slate-700 bg-slate-900 text-emerald-500 focus:ring-emerald-500"
                    />
                    <span>Strict BYOK (never fall back to platform keys)</span>
                  </label>
                </div>

                {totalConfiguredKeys === 0 ? (
                  <p className="text-xs text-slate-500 py-2">
                    No browser keys added yet. You can still explore the full 0-token interactive
                    showcase or use shared platform slots.
                  </p>
                ) : (
                  <ul className="space-y-1.5">
                    {(Object.entries(byokStore.keys) as [BYOKProvider, string[]][]).flatMap(
                      ([prov, list]) =>
                        (list || []).map((rawKey, idx) => {
                          const masked =
                            rawKey.length > 10
                              ? `${rawKey.slice(0, 5)}••••${rawKey.slice(-4)}`
                              : "••••••••";
                          return (
                            <li
                              key={`${prov}-${idx}`}
                              className="flex items-center justify-between rounded border border-slate-800/90 bg-slate-900/90 px-2.5 py-1.5 font-mono text-xs"
                            >
                              <div className="flex items-center gap-2">
                                <span className="uppercase text-sky-300 font-semibold">
                                  {prov}
                                </span>
                                <span className="text-slate-400">Slot #{idx + 1}</span>
                                <span className="text-slate-200">{masked}</span>
                              </div>
                              <button
                                type="button"
                                onClick={() => handleRemoveProviderKey(prov, idx)}
                                aria-label={`Remove ${prov} key ${idx + 1}`}
                                className="text-slate-500 hover:text-rose-400 p-1 cursor-pointer"
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                              </button>
                            </li>
                          );
                        }),
                    )}
                  </ul>
                )}
              </div>
            </div>

            {/* Modal Footer */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-800 bg-slate-950/80 px-5 py-3.5">
              <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
                <Layers className="h-3.5 w-3.5 text-emerald-400" />
                <span>Stored in localStorage (`synqra.browser.byok.v1`) only</span>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setByokOpen(false)}
                  className="rounded-md border border-slate-700 px-3.5 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-800 cursor-pointer"
                >
                  Done
                </button>
                <button
                  type="button"
                  onClick={() => {
                    if (draftKeyInput.trim()) {
                      handleAddBrowserKey();
                    }
                    setByokOpen(false);
                    navigate("/app");
                  }}
                  className="inline-flex items-center gap-1.5 rounded-md bg-emerald-500 px-4 py-1.5 text-xs font-semibold text-slate-950 hover:bg-emerald-400 cursor-pointer"
                >
                  <Zap className="h-3.5 w-3.5" />
                  <span>Launch Studio Now</span>
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
