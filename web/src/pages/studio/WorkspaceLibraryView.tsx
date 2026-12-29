import React, { useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  BookOpen,
  CheckCircle2,
  Download,
  ExternalLink,
  Eye,
  FileText,
  Globe,
  Loader2,
  RefreshCw,
  Search,
  Sparkles,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { api } from "../../lib/api";
import type { DiscoveryProvider, EvidenceSpan, ResearchSource, Workspace } from "../../types";

export interface WorkspaceLibraryViewProps {
  workspace: Workspace;
  sources: ResearchSource[];
  sourcesLoading: boolean;
  onRefreshSources: () => Promise<void>;
}

const DISCOVERY_PROVIDERS: { id: DiscoveryProvider; label: string; hint: string }[] = [
  { id: "openalex", label: "OpenAlex", hint: "250M+ works & OA links" },
  { id: "crossref", label: "Crossref", hint: "DOI metadata registry" },
  { id: "arxiv", label: "arXiv", hint: "CS, Physics, Math preprints" },
  { id: "semantic_scholar", label: "Semantic Scholar", hint: "Citation graph & abstracts" },
  { id: "pubmed", label: "PubMed / Europe PMC", hint: "Biomedical & life sciences" },
];

export default function WorkspaceLibraryView({
  workspace,
  sources,
  sourcesLoading,
  onRefreshSources,
}: WorkspaceLibraryViewProps) {
  // Drag & Drop PDF Upload state
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [analyzeVisuals, setAnalyzeVisuals] = useState(true);
  const [highPrecisionOcr, setHighPrecisionOcr] = useState(false);
  const [uploadingFile, setUploadingFile] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadSuccess, setUploadSuccess] = useState<string | null>(null);

  // 5-Provider Scholarly Discovery state
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedProviders, setSelectedProviders] = useState<DiscoveryProvider[]>(
    DISCOVERY_PROVIDERS.map((p) => p.id),
  );
  const [discovering, setDiscovering] = useState(false);
  const [discoveryError, setDiscoveryError] = useState<string | null>(null);
  const [providerErrors, setProviderErrors] = useState<{ provider: string; message: string }[]>([]);
  const [discoveryBanner, setDiscoveryBanner] = useState<string | null>(null);

  // Source Table / Filter & Actions
  const [filterText, setFilterText] = useState("");
  const [kindFilter, setKindFilter] = useState<"all" | ResearchSource["kind"]>("all");
  const [actionError, setActionError] = useState<string | null>(null);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [confirmDeleteSource, setConfirmDeleteSource] = useState<ResearchSource | null>(null);

  // Evidence Inspector Drawer
  const [inspectingSource, setInspectingSource] = useState<ResearchSource | null>(null);
  const [evidenceSpans, setEvidenceSpans] = useState<EvidenceSpan[]>([]);
  const [evidenceLoading, setEvidenceLoading] = useState(false);
  const [evidenceError, setEvidenceError] = useState<string | null>(null);
  const [evidenceSearch, setEvidenceSearch] = useState("");

  const toggleProvider = (provider: DiscoveryProvider) => {
    setSelectedProviders((prev) =>
      prev.includes(provider) ? prev.filter((p) => p !== provider) : [...prev, provider],
    );
  };

  const handleFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const pdfFiles = Array.from(fileList).filter(
      (f) => f.type === "application/pdf" || f.name.toLowerCase().endsWith(".pdf"),
    );
    if (pdfFiles.length === 0) {
      setUploadError("Please select one or more valid .pdf manuscripts.");
      return;
    }

    setUploadError(null);
    setUploadSuccess(null);

    let uploadedCount = 0;
    for (const file of pdfFiles) {
      setUploadingFile(`${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`);
      try {
        await api.uploadPdfSource(
          workspace.workspace_id,
          file,
          analyzeVisuals,
          highPrecisionOcr,
        );
        uploadedCount += 1;
      } catch (err) {
        setUploadError(
          err instanceof Error ? `Failed on ${file.name}: ${err.message}` : "PDF upload failed.",
        );
      }
    }
    setUploadingFile(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
    if (uploadedCount > 0) {
      setUploadSuccess(
        `Ingested ${uploadedCount} PDF ${uploadedCount === 1 ? "source" : "sources"} into "${workspace.title}".`,
      );
      await onRefreshSources();
    }
  };

  const handleDiscover = async (e?: React.FormEvent) => {
    e?.preventDefault();
    const q = searchQuery.trim();
    if (!q) {
      setDiscoveryError("Enter a scholarly query, topic, or DOI to search.");
      return;
    }
    if (selectedProviders.length === 0) {
      setDiscoveryError("Select at least one scholarly discovery provider.");
      return;
    }

    setDiscovering(true);
    setDiscoveryError(null);
    setDiscoveryBanner(null);
    setProviderErrors([]);

    try {
      const res = await api.discoverSources(workspace.workspace_id, q, selectedProviders, 8);
      setProviderErrors(res.provider_errors || []);
      setDiscoveryBanner(
        `Indexed ${res.sources.length} scholarly ${res.sources.length === 1 ? "work" : "works"} across ${selectedProviders.length} ${selectedProviders.length === 1 ? "provider" : "providers"}.`,
      );
      await onRefreshSources();
    } catch (err) {
      setDiscoveryError(
        err instanceof Error ? err.message : "Scholarly discovery failed. Try refining your query.",
      );
    } finally {
      setDiscovering(false);
    }
  };

  const openEvidenceDrawer = async (source: ResearchSource) => {
    setInspectingSource(source);
    setEvidenceSpans([]);
    setEvidenceError(null);
    setEvidenceSearch("");
    setEvidenceLoading(true);
    try {
      const spans = await api.listSourceEvidence(source.source_id);
      setEvidenceSpans(spans);
    } catch (err) {
      setEvidenceError(
        err instanceof Error ? err.message : "Could not load extracted evidence spans.",
      );
    } finally {
      setEvidenceLoading(false);
    }
  };

  const handleDownloadPdf = async (source: ResearchSource) => {
    setActionError(null);
    setDownloadingId(source.source_id);
    try {
      await api.downloadSourcePdf(source.source_id, source.title || "source.pdf");
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to download PDF.");
    } finally {
      setDownloadingId(null);
    }
  };

  const handleConfirmDelete = async () => {
    if (!confirmDeleteSource) return;
    const target = confirmDeleteSource;
    setActionError(null);
    setDeletingId(target.source_id);
    try {
      await api.deleteSource(target.source_id);
      if (inspectingSource?.source_id === target.source_id) {
        setInspectingSource(null);
      }
      setConfirmDeleteSource(null);
      await onRefreshSources();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Could not delete source.");
    } finally {
      setDeletingId(null);
    }
  };

  const filteredSources = useMemo(() => {
    const q = filterText.trim().toLowerCase();
    return sources.filter((s) => {
      if (kindFilter !== "all" && s.kind !== kindFilter) return false;
      if (!q) return true;
      const authorStr = (s.authors || []).map((a) => a.name).join(" ").toLowerCase();
      return (
        s.title.toLowerCase().includes(q) ||
        authorStr.includes(q) ||
        (s.doi || "").toLowerCase().includes(q) ||
        (s.provider || "").toLowerCase().includes(q)
      );
    });
  }, [sources, filterText, kindFilter]);

  const filteredEvidence = useMemo(() => {
    const q = evidenceSearch.trim().toLowerCase();
    if (!q) return evidenceSpans;
    return evidenceSpans.filter(
      (sp) =>
        sp.text.toLowerCase().includes(q) ||
        (sp.locator.section || "").toLowerCase().includes(q) ||
        String(sp.locator.page ?? "").includes(q),
    );
  }, [evidenceSpans, evidenceSearch]);

  const renderKindBadge = (kind: ResearchSource["kind"]) => {
    if (kind === "uploaded_pdf") {
      return (
        <span className="inline-flex items-center gap-1 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-[11px] text-emerald-300">
          <FileText className="h-3 w-3" /> PDF
        </span>
      );
    }
    if (kind === "scholarly_record") {
      return (
        <span className="inline-flex items-center gap-1 rounded-md border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 font-mono text-[11px] text-sky-300">
          <BookOpen className="h-3 w-3" /> Scholarly
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1 rounded-md border border-violet-500/30 bg-violet-500/10 px-2 py-0.5 font-mono text-[11px] text-violet-300">
        <Globe className="h-3 w-3" /> Web
      </span>
    );
  };

  const renderAccessBadge = (level: ResearchSource["access_level"]) => {
    switch (level) {
      case "full_text":
        return (
          <span className="rounded-md border border-emerald-500/30 bg-emerald-950/60 px-2 py-0.5 font-mono text-[11px] text-emerald-300">
            Open Access Full Text
          </span>
        );
      case "user_provided":
        return (
          <span className="rounded-md border border-teal-500/30 bg-teal-950/60 px-2 py-0.5 font-mono text-[11px] text-teal-300">
            User PDF
          </span>
        );
      case "abstract":
        return (
          <span className="rounded-md border border-amber-500/30 bg-amber-950/50 px-2 py-0.5 font-mono text-[11px] text-amber-300">
            Abstract
          </span>
        );
      default:
        return (
          <span className="rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-[11px] text-slate-400">
            Metadata
          </span>
        );
    }
  };

  const formatYear = (publishedAt?: string | null) => {
    if (!publishedAt) return "n.d.";
    const match = publishedAt.match(/\d{4}/);
    return match ? match[0] : publishedAt.slice(0, 10);
  };

  const formatDoiHref = (doi: string) =>
    doi.startsWith("http") ? doi : `https://doi.org/${doi.replace(/^doi:\s*/i, "")}`;

  return (
    <div className="space-y-6">
      {/* Top Action Grid: Drag-and-Drop PDF Uploader + 5-Provider Scholarly Search */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        {/* PDF Uploader Card */}
        <section className="xl:col-span-5 rounded-2xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
          <div className="mb-3 flex items-start justify-between gap-3">
            <div>
              <span className="font-mono text-[11px] uppercase tracking-wider text-emerald-400">
                Primary Corpus Ingestion
              </span>
              <h2 className="font-display text-2xl text-slate-100">Upload Research PDFs</h2>
            </div>
            <span className="shrink-0 whitespace-nowrap rounded-full border border-slate-800 bg-slate-950 px-2.5 py-1 font-mono text-[10px] text-slate-400">
              Page + Section Anchors
            </span>
          </div>

          <div
            role="button"
            tabIndex={0}
            aria-label="Upload PDF files by clicking or dragging and dropping"
            onClick={() => !uploadingFile && fileInputRef.current?.click()}
            onKeyDown={(e) => {
              if ((e.key === "Enter" || e.key === " ") && !uploadingFile) {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              void handleFiles(e.dataTransfer.files);
            }}
            className={`group relative flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-4 py-7 text-center transition ${
              isDragging
                ? "border-emerald-400 bg-emerald-500/10"
                : "border-slate-700/80 bg-slate-950/60 hover:border-emerald-400/60 hover:bg-slate-950"
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,application/pdf"
              multiple
              className="hidden"
              onChange={(e) => void handleFiles(e.target.files)}
            />
            {uploadingFile ? (
              <div className="flex flex-col items-center gap-2">
                <Loader2 className="h-8 w-8 animate-spin text-emerald-400" />
                <p className="text-sm font-medium text-emerald-300">
                  Chunking & indexing PDF spans...
                </p>
                <p className="font-mono text-xs text-slate-400">{uploadingFile}</p>
              </div>
            ) : (
              <>
                <div className="mb-2.5 flex h-11 w-11 items-center justify-center rounded-xl border border-emerald-500/30 bg-emerald-500/10 text-emerald-400 transition group-hover:scale-105">
                  <Upload className="h-5 w-5" />
                </div>
                <p className="text-sm font-medium text-slate-200">
                  Drop{" "}
                  <code className="rounded border border-slate-700/80 bg-slate-900 px-1.5 py-0.5 font-mono text-xs text-emerald-300">
                    .pdf
                  </code>{" "}
                  papers here or <span className="text-emerald-400 underline">browse</span>
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  Extracts exact page numbers, character offsets, and structural headings
                </p>
              </>
            )}
          </div>

          {/* Multimodal Vision & High-Precision LaTeX/Table OCR Toggles */}
          <div className="mt-3.5 space-y-2.5">
            <label className="flex cursor-pointer items-start gap-3 rounded-xl border border-slate-800/90 bg-slate-950/60 p-3 transition hover:border-slate-700">
              <input
                type="checkbox"
                checked={analyzeVisuals}
                onChange={(e) => setAnalyzeVisuals(e.target.checked)}
                className="mt-0.5 h-4 w-4 rounded border-slate-700 bg-slate-900 text-emerald-500 focus:ring-emerald-500/40"
              />
              <div className="text-xs">
                <div className="flex items-center gap-1.5 font-medium text-slate-200">
                  <Sparkles className="h-3.5 w-3.5 text-emerald-400" />
                  Smart Figure & Scan Visual Analysis (3-Cloud Vision Pool)
                </div>
                <p className="mt-0.5 text-slate-400">
                  Routes chart/figure pages across Gemini Vision, GitHub GPT-4o-mini, & Mistral Pixtral.
                </p>
              </div>
            </label>

            <label className="flex cursor-pointer items-start gap-3 rounded-xl border border-slate-800/90 bg-slate-950/60 p-3 transition hover:border-slate-700">
              <input
                type="checkbox"
                checked={highPrecisionOcr}
                onChange={(e) => setHighPrecisionOcr(e.target.checked)}
                className="mt-0.5 h-4 w-4 rounded border-slate-700 bg-slate-900 text-emerald-500 focus:ring-emerald-500/40"
              />
              <div className="text-xs">
                <div className="flex items-center gap-1.5 font-medium text-slate-200">
                  <FileText className="h-3.5 w-3.5 text-cyan-400" />
                  LaTeX Formula & Dense Table Markdown OCR (Mistral OCR + 2-Col Fallback)
                </div>
                <p className="mt-0.5 text-slate-400">
                  Uses Mistral OCR when a Mistral key is active, with automatic 2-column layout reordering fallback.
                </p>
              </div>
            </label>
          </div>

          {uploadError && (
            <div className="mt-3 flex items-start gap-2 rounded-lg border border-rose-500/30 bg-rose-950/40 px-3 py-2 text-xs text-rose-200">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
              <span>{uploadError}</span>
            </div>
          )}
          {uploadSuccess && (
            <div className="mt-3 flex items-start gap-2 rounded-lg border border-emerald-500/30 bg-emerald-950/40 px-3 py-2 text-xs text-emerald-200">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
              <span>{uploadSuccess}</span>
            </div>
          )}
        </section>

        {/* 5-Provider Scholarly Discovery Card */}
        <section className="xl:col-span-7 rounded-2xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
          <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
            <div>
              <span className="font-mono text-[11px] uppercase tracking-wider text-emerald-400">
                Federated Literature Search
              </span>
              <h2 className="font-display text-2xl text-slate-100">
                5-Provider Scholarly Discovery
              </h2>
            </div>
            <span className="rounded-full border border-emerald-500/20 bg-emerald-500/10 px-2.5 py-1 font-mono text-[11px] text-emerald-300">
              DOI Deduplication + OA Full-Text Harvesting
            </span>
          </div>

          <form onSubmit={handleDiscover} className="space-y-4">
            <div className="flex flex-col gap-2.5 sm:flex-row">
              <div className="relative flex-1">
                <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="e.g. retrieval-augmented generation citation faithfulness evaluation..."
                  aria-label="Scholarly discovery search query"
                  className="w-full rounded-xl border border-slate-700/90 bg-slate-950 py-2.5 pl-10 pr-4 text-sm text-slate-100 placeholder-slate-500 focus:border-emerald-400 focus:outline-none"
                />
              </div>
              <button
                type="submit"
                disabled={discovering}
                className="inline-flex items-center justify-center gap-2 rounded-xl bg-emerald-500 px-5 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {discovering ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Searching...
                  </>
                ) : (
                  <>
                    <Search className="h-4 w-4" />
                    Discover & Ingest
                  </>
                )}
              </button>
            </div>

            <div>
              <div className="mb-2 flex items-center justify-between text-xs text-slate-400">
                <span>Active Academic Indexes ({selectedProviders.length}/5 selected)</span>
                <button
                  type="button"
                  onClick={() =>
                    setSelectedProviders(
                      selectedProviders.length === DISCOVERY_PROVIDERS.length
                        ? ["openalex"]
                        : DISCOVERY_PROVIDERS.map((p) => p.id),
                    )
                  }
                  className="font-mono text-[11px] text-emerald-400 hover:text-emerald-300"
                >
                  {selectedProviders.length === DISCOVERY_PROVIDERS.length
                    ? "Select OpenAlex Only"
                    : "Select All 5"}
                </button>
              </div>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
                {DISCOVERY_PROVIDERS.map((prov) => {
                  const checked = selectedProviders.includes(prov.id);
                  return (
                    <label
                      key={prov.id}
                      className={`flex cursor-pointer items-start gap-2.5 rounded-xl border p-2.5 text-xs transition ${
                        checked
                          ? "border-emerald-500/40 bg-emerald-500/10 text-slate-100"
                          : "border-slate-800 bg-slate-950/60 text-slate-400 hover:border-slate-700"
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleProvider(prov.id)}
                        className="mt-0.5 h-3.5 w-3.5 rounded border-slate-700 bg-slate-900 text-emerald-500 focus:ring-emerald-500/40"
                      />
                      <div>
                        <div className="font-medium leading-tight">{prov.label}</div>
                        <div className="mt-0.5 text-[11px] text-slate-400">{prov.hint}</div>
                      </div>
                    </label>
                  );
                })}
              </div>
            </div>
          </form>

          {discoveryError && (
            <div className="mt-3 flex items-start gap-2 rounded-lg border border-rose-500/30 bg-rose-950/40 px-3 py-2 text-xs text-rose-200">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
              <span>{discoveryError}</span>
            </div>
          )}

          {discoveryBanner && (
            <div className="mt-3 flex items-start gap-2 rounded-lg border border-emerald-500/30 bg-emerald-950/40 px-3 py-2 text-xs text-emerald-200">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
              <span>{discoveryBanner}</span>
            </div>
          )}

          {providerErrors.length > 0 && (
            <div className="mt-3 rounded-xl border border-amber-500/30 bg-amber-950/30 p-3 text-xs text-amber-200">
              <div className="mb-1 flex items-center gap-1.5 font-semibold text-amber-300">
                <AlertCircle className="h-3.5 w-3.5" />
                Partial Provider Warnings (other indexes succeeded):
              </div>
              <ul className="space-y-1 font-mono text-[11px] text-amber-200/90">
                {providerErrors.map((pe, idx) => (
                  <li key={`${pe.provider}-${idx}`}>
                    [{pe.provider}] {pe.message}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>
      </div>

      {/* Corpus Toolbar & Source Cards Grid */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
        <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h3 className="font-display text-2xl text-slate-100">
              Workspace Source Library{" "}
              <span className="ml-1.5 font-mono text-sm text-emerald-400">
                ({filteredSources.length}/{sources.length})
              </span>
            </h3>
            <p className="text-xs text-slate-400">
              Inspect extracted evidence spans, verify DOIs, or manage uploaded PDFs in{" "}
              <span className="text-slate-200">{workspace.title}</span>.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
              <input
                type="text"
                value={filterText}
                onChange={(e) => setFilterText(e.target.value)}
                placeholder="Filter title, author, DOI..."
                aria-label="Filter workspace sources"
                className="w-52 rounded-lg border border-slate-800 bg-slate-950 py-1.5 pl-8 pr-3 text-xs text-slate-200 placeholder-slate-500 focus:border-emerald-400 focus:outline-none"
              />
            </div>

            <select
              aria-label="Filter sources by kind"
              value={kindFilter}
              onChange={(e) => setKindFilter(e.target.value as "all" | ResearchSource["kind"])}
              className="rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 focus:border-emerald-400 focus:outline-none"
            >
              <option value="all">All Kinds</option>
              <option value="uploaded_pdf">PDFs Only</option>
              <option value="scholarly_record">Scholarly Records</option>
              <option value="web_page">Web Sources</option>
            </select>

            <button
              type="button"
              onClick={() => void onRefreshSources()}
              disabled={sourcesLoading}
              aria-label="Refresh workspace sources"
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-950 px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:border-slate-700 hover:text-white"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${sourcesLoading ? "animate-spin" : ""}`} />
              Refresh
            </button>
          </div>
        </div>

        {actionError && (
          <div className="mb-4 flex items-center justify-between rounded-xl border border-rose-500/30 bg-rose-950/40 px-4 py-2.5 text-xs text-rose-200">
            <div className="flex items-center gap-2">
              <AlertCircle className="h-4 w-4 text-rose-400" />
              <span>{actionError}</span>
            </div>
            <button
              type="button"
              onClick={() => setActionError(null)}
              aria-label="Dismiss error"
              className="text-rose-300 hover:text-white"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        )}

        {sourcesLoading && sources.length === 0 ? (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {[1, 2, 3, 4].map((n) => (
              <div
                key={n}
                className="h-40 animate-pulse rounded-xl border border-slate-800 bg-slate-950/60 p-4"
              />
            ))}
          </div>
        ) : filteredSources.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-800 bg-slate-950/50 px-6 py-12 text-center">
            <BookOpen className="mx-auto mb-3 h-9 w-9 text-slate-600" />
            <p className="font-display text-xl text-slate-200">
              {sources.length === 0
                ? "No sources in this workspace yet"
                : "No sources match your current filter"}
            </p>
            <p className="mx-auto mt-1 max-w-md text-xs text-slate-400">
              {sources.length === 0
                ? "Upload primary PDF papers on the left or query OpenAlex, Crossref, arXiv, Semantic Scholar, and PubMed above to build your citable corpus."
                : "Clear the search or kind filter above to view all workspace sources."}
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {filteredSources.map((src) => {
              const authorNames =
                src.authors && src.authors.length > 0
                  ? src.authors
                      .slice(0, 4)
                      .map((a) => a.name)
                      .join(", ") + (src.authors.length > 4 ? " et al." : "")
                  : "Unknown authors";
              const status = src.ingestion_status || "ready";

              return (
                <article
                  key={src.source_id}
                  className="flex flex-col justify-between rounded-xl border border-slate-800 bg-slate-950/75 p-4 transition hover:border-slate-700"
                >
                  <div>
                    <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5">
                        {renderKindBadge(src.kind)}
                        {renderAccessBadge(src.access_level)}
                        {src.provider && (
                          <span className="rounded-md border border-slate-800 bg-slate-900 px-2 py-0.5 font-mono text-[10px] uppercase text-slate-400">
                            {src.provider}
                          </span>
                        )}
                      </div>

                      <span
                        className={`rounded-md border px-2 py-0.5 font-mono text-[11px] ${
                          status === "failed" || status === "error"
                            ? "border-rose-500/30 bg-rose-950/50 text-rose-300"
                            : "border-slate-800 bg-slate-900 text-slate-300"
                        }`}
                      >
                        {typeof src.chunk_count === "number"
                          ? `${src.chunk_count} chunks · ${status}`
                          : status}
                      </span>
                    </div>

                    <h4 className="text-sm font-semibold leading-snug text-slate-100">
                      {src.title}
                    </h4>

                    <p className="mt-1 text-xs text-slate-400">
                      {authorNames} ·{" "}
                      <span className="font-mono text-slate-300">
                        {formatYear(src.published_at)}
                      </span>
                      {src.publisher ? ` · ${src.publisher}` : ""}
                    </p>

                    <div className="mt-2.5 flex flex-wrap items-center gap-3 font-mono text-[11px]">
                      {src.doi && (
                        <a
                          href={formatDoiHref(src.doi)}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 text-emerald-400 hover:text-emerald-300 hover:underline"
                        >
                          DOI: {src.doi.replace(/^https?:\/\/doi\.org\//i, "")}
                          <ExternalLink className="h-3 w-3" />
                        </a>
                      )}
                      {!src.doi && src.canonical_url && (
                        <a
                          href={src.canonical_url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 text-sky-400 hover:text-sky-300 hover:underline"
                        >
                          Source Link
                          <ExternalLink className="h-3 w-3" />
                        </a>
                      )}
                      {src.open_access_url && (
                        <a
                          href={src.open_access_url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 text-teal-400 hover:text-teal-300 hover:underline"
                        >
                          OA PDF
                          <ExternalLink className="h-3 w-3" />
                        </a>
                      )}
                    </div>

                    {src.error_detail && (
                      <p className="mt-2 rounded border border-rose-500/20 bg-rose-950/30 px-2.5 py-1 text-[11px] text-rose-300">
                        {src.error_detail}
                      </p>
                    )}
                  </div>

                  <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-3">
                    <button
                      type="button"
                      onClick={() => void openEvidenceDrawer(src)}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-1.5 text-xs font-medium text-emerald-300 transition hover:bg-emerald-500/20"
                    >
                      <Eye className="h-3.5 w-3.5" />
                      Inspect Evidence Spans
                    </button>

                    <div className="flex items-center gap-1.5">
                      {src.kind === "uploaded_pdf" && (
                        <button
                          type="button"
                          onClick={() => void handleDownloadPdf(src)}
                          disabled={downloadingId === src.source_id}
                          aria-label={`Download PDF for ${src.title}`}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200 transition hover:border-slate-600 hover:bg-slate-800 disabled:opacity-50"
                        >
                          {downloadingId === src.source_id ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          ) : (
                            <Download className="h-3.5 w-3.5" />
                          )}
                          Download PDF
                        </button>
                      )}

                      <button
                        type="button"
                        onClick={() => setConfirmDeleteSource(src)}
                        disabled={deletingId === src.source_id}
                        aria-label={`Delete source ${src.title}`}
                        className="inline-flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-900/80 px-2.5 py-1.5 text-xs text-slate-400 transition hover:border-rose-500/40 hover:bg-rose-950/40 hover:text-rose-300 disabled:opacity-50"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                        Delete
                      </button>
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </section>

      {/* Inline Delete Source Confirmation Modal */}
      {confirmDeleteSource && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm"
          role="dialog"
          aria-modal="true"
          aria-labelledby="delete-source-title"
        >
          <div className="w-full max-w-md rounded-2xl border border-slate-800 bg-slate-900 p-6 shadow-2xl">
            <h3 id="delete-source-title" className="font-display text-2xl text-slate-100">
              Remove Source from Workspace?
            </h3>
            <p className="mt-2 text-xs leading-relaxed text-slate-400">
              This will delete{" "}
              <span className="font-medium text-slate-200">“{confirmDeleteSource.title}”</span> and
              its indexed evidence chunks from{" "}
              <span className="text-slate-200">{workspace.title}</span>.
            </p>
            <div className="mt-5 flex items-center justify-end gap-2.5">
              <button
                type="button"
                onClick={() => setConfirmDeleteSource(null)}
                disabled={Boolean(deletingId)}
                className="rounded-lg border border-slate-700 bg-slate-950 px-3.5 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => void handleConfirmDelete()}
                disabled={Boolean(deletingId)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-rose-500 px-4 py-2 text-xs font-semibold text-white hover:bg-rose-400 disabled:opacity-60"
              >
                {deletingId ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Trash2 className="h-3.5 w-3.5" />}
                Delete Source
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Right-Side Evidence Spans Inspector Drawer */}
      {inspectingSource && (
        <div
          className="fixed inset-0 z-50 flex justify-end bg-slate-950/75 backdrop-blur-xs"
          role="dialog"
          aria-modal="true"
          aria-label="Inspect source evidence spans"
        >
          <div className="flex h-full w-full max-w-2xl flex-col border-l border-slate-800 bg-slate-950 shadow-2xl">
            <div className="flex items-start justify-between gap-4 border-b border-slate-800 bg-slate-900/80 p-5">
              <div>
                <div className="flex items-center gap-2">
                  {renderKindBadge(inspectingSource.kind)}
                  <span className="font-mono text-[11px] text-emerald-400">
                    Evidence Span Inspector
                  </span>
                </div>
                <h3 className="mt-1.5 font-display text-2xl leading-snug text-slate-100">
                  {inspectingSource.title}
                </h3>
                <p className="mt-1 font-mono text-[11px] text-slate-400">
                  Source ID: {inspectingSource.source_id.slice(0, 12)} · {evidenceSpans.length}{" "}
                  extracted {evidenceSpans.length === 1 ? "span" : "spans"}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setInspectingSource(null)}
                aria-label="Close evidence inspector"
                className="rounded-lg border border-slate-800 bg-slate-950 p-2 text-slate-400 hover:border-slate-700 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="border-b border-slate-800/80 bg-slate-900/40 px-5 py-3">
              <div className="relative">
                <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
                <input
                  type="text"
                  value={evidenceSearch}
                  onChange={(e) => setEvidenceSearch(e.target.value)}
                  placeholder="Search within extracted evidence spans, sections, or page numbers..."
                  aria-label="Search extracted evidence spans"
                  className="w-full rounded-lg border border-slate-800 bg-slate-950 py-2 pl-9 pr-3 text-xs text-slate-200 placeholder-slate-500 focus:border-emerald-400 focus:outline-none"
                />
              </div>
            </div>

            <div className="flex-1 space-y-3 overflow-y-auto p-5">
              {evidenceLoading ? (
                <div className="flex flex-col items-center justify-center py-16 text-slate-400">
                  <Loader2 className="mb-2 h-7 w-7 animate-spin text-emerald-400" />
                  <span className="text-xs">Loading anchored evidence spans...</span>
                </div>
              ) : evidenceError ? (
                <div className="rounded-xl border border-rose-500/30 bg-rose-950/40 p-4 text-xs text-rose-200">
                  {evidenceError}
                </div>
              ) : filteredEvidence.length === 0 ? (
                <div className="rounded-xl border border-dashed border-slate-800 p-10 text-center text-xs text-slate-400">
                  No extracted evidence spans found for this filter.
                </div>
              ) : (
                filteredEvidence.map((span, idx) => (
                  <div
                    key={span.evidence_id}
                    className="rounded-xl border border-slate-800 bg-slate-900/70 p-4"
                  >
                    <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
                        <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-emerald-300">
                          #{idx + 1}
                        </span>
                        {span.locator.page != null && (
                          <span className="rounded border border-slate-700 bg-slate-950 px-2 py-0.5 text-slate-200">
                            p. {span.locator.page}
                          </span>
                        )}
                        {span.locator.section && (
                          <span className="rounded border border-slate-800 bg-slate-950 px-2 py-0.5 text-sky-300">
                            § {span.locator.section}
                          </span>
                        )}
                        {span.locator.start_offset != null && span.locator.end_offset != null && (
                          <span className="rounded border border-slate-800 bg-slate-950 px-2 py-0.5 text-slate-400">
                            chars {span.locator.start_offset}–{span.locator.end_offset}
                          </span>
                        )}
                      </div>

                      <span className="font-mono text-[10px] uppercase text-slate-500">
                        {span.modality} · {span.extraction_method}
                        {typeof span.confidence === "number"
                          ? ` · ${(span.confidence * 100).toFixed(0)}%`
                          : ""}
                      </span>
                    </div>

                    <p className="whitespace-pre-wrap text-xs leading-relaxed text-slate-200">
                      {span.text}
                    </p>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
