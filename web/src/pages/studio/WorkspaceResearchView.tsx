import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  Ban,
  CheckCircle2,
  Download,
  Edit3,
  ExternalLink,
  FileCheck2,
  FileCode2,
  FileSpreadsheet,
  FileText,
  Loader2,
  Play,
  RefreshCw,
  Save,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  XCircle,
} from "lucide-react";
import { api } from "../../lib/api";
import type {
  EvidenceSpan,
  ExportFormat,
  PaperDraft,
  PaperSection,
  ResearchClaim,
  ResearchRun,
  ResearchRunEvent,
  ResearchSource,
  Workspace,
} from "../../types";

export interface WorkspaceResearchViewProps {
  workspace: Workspace;
  sources: ResearchSource[];
  onRefreshSources: () => Promise<void>;
}

const ACTIVE_RUN_STATUSES: ResearchRun["status"][] = [
  "queued",
  "planning",
  "searching",
  "ingesting",
  "synthesizing",
];

const RUN_STAGES: { key: ResearchRun["status"]; label: string }[] = [
  { key: "queued", label: "Queued" },
  { key: "planning", label: "Planning" },
  { key: "searching", label: "Searching" },
  { key: "ingesting", label: "Ingesting" },
  { key: "synthesizing", label: "Synthesizing" },
  { key: "completed", label: "Completed" },
];

const EXPORT_BUTTONS: { format: ExportFormat; label: string; icon: React.ReactNode }[] = [
  { format: "markdown", label: "Markdown .md", icon: <FileText className="h-3.5 w-3.5" /> },
  { format: "docx", label: "Word .docx", icon: <FileSpreadsheet className="h-3.5 w-3.5" /> },
  { format: "latex", label: "LaTeX .tex", icon: <FileCode2 className="h-3.5 w-3.5" /> },
  { format: "bibtex", label: "BibTeX .bib", icon: <FileCheck2 className="h-3.5 w-3.5" /> },
];

export default function WorkspaceResearchView({
  workspace,
  sources,
  onRefreshSources,
}: WorkspaceResearchViewProps) {
  // Launch Run Form
  const [question, setQuestion] = useState("");
  const [maxSources, setMaxSources] = useState(15);
  const [maxToolCalls, setMaxToolCalls] = useState(18);
  const [submittingRun, setSubmittingRun] = useState(false);

  // Runs & Events
  const [runs, setRuns] = useState<ResearchRun[]>([]);
  const [activeRun, setActiveRun] = useState<ResearchRun | null>(null);
  const [events, setEvents] = useState<ResearchRunEvent[]>([]);
  const lastEventIdRef = useRef<number>(0);
  const [cancellingRun, setCancellingRun] = useState(false);

  // Workspace Drafts & Active Draft
  const [drafts, setDrafts] = useState<PaperDraft[]>([]);
  const [activeDraft, setActiveDraft] = useState<PaperDraft | null>(null);
  const [draftLoading, setDraftLoading] = useState(false);

  // In-Place Editor State
  const [editMode, setEditMode] = useState(false);
  const [editTitle, setEditTitle] = useState("");
  const [editSections, setEditSections] = useState<PaperSection[]>([]);
  const [savingDraft, setSavingDraft] = useState(false);

  // Review & Export State
  const [reviewing, setReviewing] = useState<"approved" | "rejected" | null>(null);
  const [exportingFormat, setExportingFormat] = useState<ExportFormat | null>(null);
  const [banner, setBanner] = useState<{ kind: "success" | "error"; text: string } | null>(null);

  // Interactive Claim ↔ Evidence Verifier Cache
  const [selectedClaimId, setSelectedClaimId] = useState<string | null>(null);
  const [evidenceIndex, setEvidenceIndex] = useState<
    Record<string, { span: EvidenceSpan; source: ResearchSource }>
  >({});
  const [evidenceIndexing, setEvidenceIndexing] = useState(false);
  const indexedWorkspaceRef = useRef<string | null>(null);

  const loadWorkspaceOverview = useCallback(async () => {
    try {
      const [runList, draftList] = await Promise.all([
        api.listRuns(workspace.workspace_id),
        api.listWorkspaceDrafts(workspace.workspace_id),
      ]);
      setRuns(runList);
      setDrafts(draftList);

      if (runList.length > 0) {
        const newestRun = runList[0];
        setActiveRun(newestRun);
        lastEventIdRef.current = 0;
        const evts = await api.listRunEvents(newestRun.run_id, 0).catch(() => []);
        setEvents(evts);
        if (evts.length > 0) {
          lastEventIdRef.current = evts[evts.length - 1].event_id;
        }
      } else {
        setActiveRun(null);
        setEvents([]);
      }

      if (draftList.length > 0) {
        const firstDraft = draftList[0];
        setActiveDraft(firstDraft);
        setSelectedClaimId(firstDraft.claims[0]?.claim_id || null);
      } else {
        setActiveDraft(null);
        setSelectedClaimId(null);
      }
    } catch (err) {
      setBanner({
        kind: "error",
        text: err instanceof Error ? err.message : "Could not load research runs and drafts.",
      });
    }
  }, [workspace.workspace_id]);

  useEffect(() => {
    setEditMode(false);
    setBanner(null);
    indexedWorkspaceRef.current = null;
    setEvidenceIndex({});
    void loadWorkspaceOverview();
  }, [workspace.workspace_id, loadWorkspaceOverview]);

  // Poll active run every 2s while in active lifecycle states
  const isRunActive = Boolean(activeRun && ACTIVE_RUN_STATUSES.includes(activeRun.status));

  useEffect(() => {
    if (!activeRun || !ACTIVE_RUN_STATUSES.includes(activeRun.status)) return;

    const currentRunId = activeRun.run_id;
    const timer = window.setInterval(async () => {
      try {
        const [updatedRun, newEvents] = await Promise.all([
          api.getRun(currentRunId),
          api.listRunEvents(currentRunId, lastEventIdRef.current),
        ]);

        setActiveRun(updatedRun);
        setRuns((prev) =>
          prev.map((r) => (r.run_id === updatedRun.run_id ? updatedRun : r)),
        );

        if (newEvents.length > 0) {
          lastEventIdRef.current = newEvents[newEvents.length - 1].event_id;
          setEvents((prev) => {
            const seen = new Set(prev.map((e) => e.event_id));
            const merged = [...prev];
            for (const ev of newEvents) {
              if (!seen.has(ev.event_id)) merged.push(ev);
            }
            return merged;
          });
        }

        if (
          updatedRun.status === "completed" ||
          updatedRun.status === "awaiting_approval"
        ) {
          await onRefreshSources();
          indexedWorkspaceRef.current = null; // re-index new sources when claim clicked
          try {
            const generatedDraft = await api.getRunDraft(currentRunId);
            setActiveDraft(generatedDraft);
            setSelectedClaimId(generatedDraft.claims[0]?.claim_id || null);
            const allDrafts = await api.listWorkspaceDrafts(workspace.workspace_id);
            setDrafts(allDrafts);
            setBanner({
              kind: "success",
              text: "Agentic research run completed! Generated cited draft loaded below for review.",
            });
          } catch {
            const allDrafts = await api.listWorkspaceDrafts(workspace.workspace_id);
            setDrafts(allDrafts);
            if (allDrafts.length > 0) {
              setActiveDraft(allDrafts[0]);
              setSelectedClaimId(allDrafts[0].claims[0]?.claim_id || null);
            }
          }
        }
      } catch {
        // Ignore transient polling hiccup
      }
    }, 2000);

    return () => window.clearInterval(timer);
  }, [activeRun, onRefreshSources, workspace.workspace_id]);

  // Lazy-build workspace EvidenceSpan lookup map when inspecting claims
  const ensureEvidenceIndexed = useCallback(async () => {
    if (
      indexedWorkspaceRef.current === `${workspace.workspace_id}:${sources.length}` ||
      sources.length === 0
    ) {
      return;
    }
    setEvidenceIndexing(true);
    try {
      const results = await Promise.all(
        sources.slice(0, 40).map(async (source) => {
          try {
            const spans = await api.listSourceEvidence(source.source_id);
            return { source, spans };
          } catch {
            return { source, spans: [] as EvidenceSpan[] };
          }
        }),
      );
      const map: Record<string, { span: EvidenceSpan; source: ResearchSource }> = {};
      for (const item of results) {
        for (const sp of item.spans) {
          map[sp.evidence_id] = { span: sp, source: item.source };
        }
      }
      setEvidenceIndex(map);
      indexedWorkspaceRef.current = `${workspace.workspace_id}:${sources.length}`;
    } finally {
      setEvidenceIndexing(false);
    }
  }, [sources, workspace.workspace_id]);

  useEffect(() => {
    if (selectedClaimId && activeDraft) {
      void ensureEvidenceIndexed();
    }
  }, [selectedClaimId, activeDraft, ensureEvidenceIndexed]);

  const handleLaunchRun = async (e: React.FormEvent) => {
    e.preventDefault();
    const q = question.trim();
    if (!q) {
      setBanner({ kind: "error", text: "Enter a specific research question to launch a run." });
      return;
    }

    setSubmittingRun(true);
    setBanner(null);
    try {
      const created = await api.submitRun(workspace.workspace_id, q, maxSources, maxToolCalls);
      setRuns((prev) => [created, ...prev]);
      setActiveRun(created);
      lastEventIdRef.current = 0;
      const initialEvents = await api.listRunEvents(created.run_id, 0).catch(() => []);
      setEvents(initialEvents);
      if (initialEvents.length > 0) {
        lastEventIdRef.current = initialEvents[initialEvents.length - 1].event_id;
      }
      setQuestion("");
    } catch (err) {
      setBanner({
        kind: "error",
        text: err instanceof Error ? err.message : "Failed to submit research run.",
      });
    } finally {
      setSubmittingRun(false);
    }
  };

  const handleSelectRun = async (runId: string) => {
    const found = runs.find((r) => r.run_id === runId);
    if (!found) return;
    setActiveRun(found);
    lastEventIdRef.current = 0;
    try {
      const evts = await api.listRunEvents(runId, 0);
      setEvents(evts);
      if (evts.length > 0) {
        lastEventIdRef.current = evts[evts.length - 1].event_id;
      }
      if (found.status === "completed" || found.status === "awaiting_approval") {
        const d = await api.getRunDraft(runId).catch(() => null);
        if (d) {
          setActiveDraft(d);
          setEditMode(false);
          setSelectedClaimId(d.claims[0]?.claim_id || null);
        }
      }
    } catch {
      // ignore
    }
  };

  const handleCancelRun = async () => {
    if (!activeRun) return;
    setCancellingRun(true);
    try {
      const cancelled = await api.cancelRun(activeRun.run_id);
      setActiveRun(cancelled);
      setRuns((prev) =>
        prev.map((r) => (r.run_id === cancelled.run_id ? cancelled : r)),
      );
      setBanner({ kind: "success", text: "Cancellation requested for active research run." });
    } catch (err) {
      setBanner({
        kind: "error",
        text: err instanceof Error ? err.message : "Could not cancel run.",
      });
    } finally {
      setCancellingRun(false);
    }
  };

  const handleSelectDraft = async (draftId: string) => {
    setDraftLoading(true);
    setEditMode(false);
    try {
      const fresh = await api.getDraft(draftId);
      setActiveDraft(fresh);
      setSelectedClaimId(fresh.claims[0]?.claim_id || null);
    } catch (err) {
      setBanner({
        kind: "error",
        text: err instanceof Error ? err.message : "Could not load selected draft.",
      });
    } finally {
      setDraftLoading(false);
    }
  };

  const startEditing = () => {
    if (!activeDraft) return;
    setEditTitle(activeDraft.title);
    setEditSections(activeDraft.sections.map((s) => ({ ...s, claim_ids: [...s.claim_ids] })));
    setEditMode(true);
  };

  const handleSaveDraftEdits = async () => {
    if (!activeDraft) return;
    setSavingDraft(true);
    setBanner(null);
    try {
      const updated = await api.updateDraft(activeDraft.draft_id, editTitle.trim(), editSections);
      setActiveDraft(updated);
      setDrafts((prev) =>
        prev.map((d) => (d.draft_id === updated.draft_id ? updated : d)),
      );
      setEditMode(false);
      setBanner({
        kind: "success",
        text: `Saved Draft v${updated.version}. Review status reset to "Needs Researcher Review" prior to export.`,
      });
    } catch (err) {
      setBanner({
        kind: "error",
        text: err instanceof Error ? err.message : "Failed to save draft changes.",
      });
    } finally {
      setSavingDraft(false);
    }
  };

  const handleReviewDecision = async (decision: "approved" | "rejected") => {
    if (!activeDraft) return;
    setReviewing(decision);
    setBanner(null);
    try {
      const updated = await api.reviewDraft(activeDraft.draft_id, decision);
      setActiveDraft(updated);
      setDrafts((prev) =>
        prev.map((d) => (d.draft_id === updated.draft_id ? updated : d)),
      );
      setBanner({
        kind: "success",
        text:
          decision === "approved"
            ? "Draft approved! Markdown, Word (.docx), LaTeX (.tex), and BibTeX (.bib) exports are now unlocked."
            : "Draft marked as Rejected.",
      });
    } catch (err) {
      setBanner({
        kind: "error",
        text: err instanceof Error ? err.message : "Could not update review status.",
      });
    } finally {
      setReviewing(null);
    }
  };

  const handleExport = async (format: ExportFormat) => {
    if (!activeDraft || activeDraft.review_status !== "approved") return;
    setExportingFormat(format);
    setBanner(null);
    try {
      await api.exportDraft(activeDraft.draft_id, format, activeDraft.title);
    } catch (err) {
      setBanner({
        kind: "error",
        text: err instanceof Error ? err.message : `Export to ${format} failed.`,
      });
    } finally {
      setExportingFormat(null);
    }
  };

  const selectedClaim = useMemo<ResearchClaim | null>(() => {
    if (!activeDraft || !selectedClaimId) return null;
    return activeDraft.claims.find((c) => c.claim_id === selectedClaimId) || null;
  }, [activeDraft, selectedClaimId]);

  const claimSupportStyle = (status: ResearchClaim["support_status"]) => {
    switch (status) {
      case "supported":
        return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
      case "partial":
        return "border-amber-500/40 bg-amber-500/15 text-amber-300";
      case "contradicted":
        return "border-rose-500/40 bg-rose-500/15 text-rose-300";
      default:
        return "border-slate-700 bg-slate-800/80 text-slate-300";
    }
  };

  const renderReviewBadge = (status: PaperDraft["review_status"]) => {
    if (status === "approved") {
      return (
        <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/40 bg-emerald-500/15 px-3 py-1 font-mono text-xs font-medium text-emerald-300">
          <ShieldCheck className="h-3.5 w-3.5" /> Approved for Export
        </span>
      );
    }
    if (status === "rejected") {
      return (
        <span className="inline-flex items-center gap-1.5 rounded-full border border-rose-500/40 bg-rose-500/15 px-3 py-1 font-mono text-xs font-medium text-rose-300">
          <XCircle className="h-3.5 w-3.5" /> Rejected
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/40 bg-amber-500/15 px-3 py-1 font-mono text-xs font-medium text-amber-300">
        <ShieldAlert className="h-3.5 w-3.5" /> Needs Researcher Review
      </span>
    );
  };

  const getStageIndex = (status: ResearchRun["status"]) => {
    if (status === "awaiting_approval" || status === "completed") return 5;
    const idx = RUN_STAGES.findIndex((s) => s.key === status);
    return idx >= 0 ? idx : 0;
  };

  return (
    <div className="space-y-6">
      {banner && (
        <div
          className={`flex items-center justify-between rounded-xl border px-4 py-3 text-xs ${
            banner.kind === "success"
              ? "border-emerald-500/30 bg-emerald-950/40 text-emerald-200"
              : "border-rose-500/30 bg-rose-950/40 text-rose-200"
          }`}
        >
          <div className="flex items-center gap-2">
            {banner.kind === "success" ? (
              <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
            ) : (
              <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
            )}
            <span>{banner.text}</span>
          </div>
          <button
            type="button"
            onClick={() => setBanner(null)}
            className="font-mono text-[11px] opacity-75 hover:opacity-100"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Top Row: Launch Bounded Research Run + Live Run & Sub-Questions Monitor */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        {/* Launch Panel */}
        <section className="xl:col-span-5 rounded-2xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
          <div className="mb-3">
            <span className="font-mono text-[11px] uppercase tracking-wider text-emerald-400">
              Bounded Agentic Loop
            </span>
            <h2 className="font-display text-2xl text-slate-100">
              Launch Literature Synthesis Run
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Decomposes sub-questions, discovers & ingests papers within strict tool/source budgets,
              audits claim-level evidence support, and drafts a structured manuscript.
            </p>
          </div>

          <form onSubmit={handleLaunchRun} className="space-y-4">
            <div>
              <label
                htmlFor="research-question-input"
                className="mb-1.5 block text-xs font-medium text-slate-300"
              >
                Primary Research Question / Hypothesis
              </label>
              <textarea
                id="research-question-input"
                rows={4}
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="e.g. How do hybrid dense + lexical retrieval architectures and post-hoc claim verifiers reduce citation hallucination in scientific literature reviews?"
                className="w-full rounded-xl border border-slate-700/90 bg-slate-950 p-3 text-sm text-slate-100 placeholder-slate-500 focus:border-emerald-400 focus:outline-none"
              />
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
                <div className="mb-1.5 flex items-center justify-between text-xs">
                  <span className="text-slate-300">Max Sources Budget</span>
                  <span className="font-mono font-semibold text-emerald-400">{maxSources}</span>
                </div>
                <input
                  type="range"
                  min={5}
                  max={40}
                  step={1}
                  value={maxSources}
                  onChange={(e) => setMaxSources(Number(e.target.value))}
                  aria-label="Maximum sources budget"
                  className="w-full accent-emerald-400"
                />
                <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-500">
                  <span>5 papers</span>
                  <span>40 papers</span>
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
                <div className="mb-1.5 flex items-center justify-between text-xs">
                  <span className="text-slate-300">Max Tool Calls</span>
                  <span className="font-mono font-semibold text-emerald-400">{maxToolCalls}</span>
                </div>
                <input
                  type="range"
                  min={6}
                  max={30}
                  step={1}
                  value={maxToolCalls}
                  onChange={(e) => setMaxToolCalls(Number(e.target.value))}
                  aria-label="Maximum tool calls budget"
                  className="w-full accent-emerald-400"
                />
                <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-500">
                  <span>6 calls</span>
                  <span>30 calls</span>
                </div>
              </div>
            </div>

            <button
              type="submit"
              disabled={submittingRun || isRunActive}
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-emerald-500 px-5 py-3 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {submittingRun ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Dispatching Agentic Run...
                </>
              ) : isRunActive ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Run in Progress ({activeRun?.status})...
                </>
              ) : (
                <>
                  <Play className="h-4 w-4" />
                  Start Bounded Research Run
                </>
              )}
            </button>
          </form>
        </section>

        {/* Live Run Progress & Sub-Questions Monitor */}
        <section className="xl:col-span-7 rounded-2xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <span className="font-mono text-[11px] uppercase tracking-wider text-emerald-400">
                Real-Time Telemetry
              </span>
              <h2 className="font-display text-2xl text-slate-100">
                Agentic Run & Sub-Question Monitor
              </h2>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {runs.length > 0 && (
                <select
                  aria-label="Select research run"
                  value={activeRun?.run_id || ""}
                  onChange={(e) => void handleSelectRun(e.target.value)}
                  className="max-w-56 truncate rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-200 focus:border-emerald-400 focus:outline-none"
                >
                  {runs.map((r) => (
                    <option key={r.run_id} value={r.run_id}>
                      [{r.status}] {r.question.slice(0, 42)}
                    </option>
                  ))}
                </select>
              )}

              {activeRun && isRunActive && (
                <button
                  type="button"
                  onClick={() => void handleCancelRun()}
                  disabled={cancellingRun}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/40 bg-rose-950/50 px-3 py-1.5 text-xs font-medium text-rose-200 transition hover:bg-rose-900/60 disabled:opacity-50"
                >
                  {cancellingRun ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Ban className="h-3.5 w-3.5" />
                  )}
                  Cancel Run
                </button>
              )}
            </div>
          </div>

          {!activeRun ? (
            <div className="flex h-64 flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-950/50 p-6 text-center">
              <Sparkles className="mb-2.5 h-8 w-8 text-slate-600" />
              <p className="font-display text-xl text-slate-200">No Research Runs Yet</p>
              <p className="mt-1 max-w-md text-xs text-slate-400">
                Submit a research question on the left to watch live query decomposition, federated
                scholarly harvesting, reflection rounds, and cited synthesis.
              </p>
            </div>
          ) : (
            <div className="space-y-4">
              {/* Run Header Metadata + Reflection Badge */}
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/80 px-3.5 py-2.5">
                <p className="line-clamp-1 flex-1 text-xs font-medium text-slate-200">
                  “{activeRun.question}”
                </p>
                <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
                  <span className="rounded border border-slate-800 bg-slate-900 px-2 py-0.5 text-slate-300">
                    Reflections: {activeRun.reflection_rounds}
                  </span>
                  <span className="rounded border border-slate-800 bg-slate-900 px-2 py-0.5 text-slate-400">
                    Budget: {activeRun.max_sources} src / {activeRun.max_tool_calls} tools
                  </span>
                  <span
                    className={`rounded px-2 py-0.5 uppercase ${
                      activeRun.status === "completed"
                        ? "bg-emerald-500/20 text-emerald-300"
                        : activeRun.status === "failed" || activeRun.status === "cancelled"
                          ? "bg-rose-500/20 text-rose-300"
                          : "bg-amber-500/20 text-amber-300"
                    }`}
                  >
                    {activeRun.status}
                  </span>
                </div>
              </div>

              {/* Stage Stepper */}
              <div className="grid grid-cols-3 gap-1.5 sm:grid-cols-6">
                {RUN_STAGES.map((stage, idx) => {
                  const currentIdx = getStageIndex(activeRun.status);
                  const reached = idx <= currentIdx && activeRun.status !== "cancelled";
                  const isCurrent =
                    stage.key === activeRun.status ||
                    (activeRun.status === "awaiting_approval" && stage.key === "completed");
                  return (
                    <div
                      key={stage.key}
                      className={`rounded-lg border px-2.5 py-2 text-center font-mono text-[11px] transition ${
                        isCurrent && isRunActive
                          ? "border-emerald-400 bg-emerald-500/20 font-semibold text-emerald-200"
                          : reached
                            ? "border-emerald-500/30 bg-emerald-950/40 text-emerald-300"
                            : "border-slate-800 bg-slate-950/50 text-slate-500"
                      }`}
                    >
                      {stage.label}
                    </div>
                  );
                })}
              </div>

              {/* Decomposed Sub-Questions + Live Event Feed */}
              <div className="grid grid-cols-1 gap-3 md:grid-cols-12">
                <div className="md:col-span-5 rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                  <div className="mb-2 font-mono text-[10px] uppercase tracking-wider text-slate-400">
                    Decomposed Sub-Questions ({activeRun.sub_questions?.length || 0})
                  </div>
                  {activeRun.sub_questions && activeRun.sub_questions.length > 0 ? (
                    <ol className="max-h-44 list-decimal space-y-1.5 overflow-y-auto pl-4 text-xs text-slate-300">
                      {activeRun.sub_questions.map((sq, i) => (
                        <li key={i} className="leading-snug">
                          {sq}
                        </li>
                      ))}
                    </ol>
                  ) : (
                    <p className="text-xs text-slate-500">
                      {isRunActive
                        ? "Planner decomposing research question..."
                        : "No sub-questions recorded."}
                    </p>
                  )}
                </div>

                <div className="md:col-span-7 rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                  <div className="mb-2 flex items-center justify-between font-mono text-[10px] uppercase tracking-wider text-slate-400">
                    <span>Ordered Execution Event Feed ({events.length})</span>
                    {isRunActive && (
                      <span className="inline-flex items-center gap-1 text-emerald-400">
                        <Loader2 className="h-3 w-3 animate-spin" /> Polling 2s
                      </span>
                    )}
                  </div>
                  <div className="max-h-44 space-y-1.5 overflow-y-auto pr-1 font-mono text-[11px]">
                    {events.length === 0 ? (
                      <p className="text-slate-500">Waiting for worker telemetry events...</p>
                    ) : (
                      events.map((ev) => {
                        const summary =
                          typeof ev.payload?.message === "string"
                            ? ev.payload.message
                            : typeof ev.payload?.query === "string"
                              ? `query: ${ev.payload.query}`
                              : typeof ev.payload?.status === "string"
                                ? `status → ${ev.payload.status}`
                                : JSON.stringify(ev.payload).slice(0, 95);
                        return (
                          <div
                            key={ev.event_id}
                            className="rounded border border-slate-800/80 bg-slate-900/70 px-2.5 py-1.5 text-slate-300"
                          >
                            <span className="text-emerald-400">#{ev.event_id}</span>{" "}
                            <span className="font-semibold text-slate-100">{ev.event_type}</span>{" "}
                            <span className="text-slate-400">{summary}</span>
                          </div>
                        );
                      })
                    )}
                  </div>
                </div>
              </div>
            </div>
          )}
        </section>
      </div>

      {/* Draft Workspace Selector + Human Review Gate + 4-Format Export Bar */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
        <div className="flex flex-col gap-4 border-b border-slate-800 pb-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex flex-wrap items-center gap-3">
            <div>
              <span className="font-mono text-[11px] uppercase tracking-wider text-emerald-400">
                Manuscript & Verification Studio
              </span>
              <h3 className="font-display text-2xl text-slate-100">
                Paper Drafts & Claim Verifier
              </h3>
            </div>

            {drafts.length > 0 && (
              <select
                aria-label="Switch workspace paper draft"
                value={activeDraft?.draft_id || ""}
                onChange={(e) => void handleSelectDraft(e.target.value)}
                className="max-w-xs rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-emerald-400 focus:outline-none"
              >
                {drafts.map((d) => (
                  <option key={d.draft_id} value={d.draft_id}>
                    v{d.version} · [{d.review_status}] {d.title.slice(0, 48)}
                  </option>
                ))}
              </select>
            )}

            <button
              type="button"
              onClick={() => void loadWorkspaceOverview()}
              aria-label="Refresh drafts"
              className="inline-flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-2 text-xs text-slate-300 hover:border-slate-700 hover:text-white"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${draftLoading ? "animate-spin" : ""}`} />
            </button>
          </div>

          {activeDraft && (
            <div className="flex flex-wrap items-center gap-2">
              <span className="rounded-full border border-slate-700 bg-slate-950 px-2.5 py-1 font-mono text-xs text-slate-200">
                v{activeDraft.version}
              </span>
              {renderReviewBadge(activeDraft.review_status)}
            </div>
          )}
        </div>

        {!activeDraft ? (
          <div className="py-14 text-center">
            <FileText className="mx-auto mb-3 h-9 w-9 text-slate-600" />
            <p className="font-display text-xl text-slate-200">No Paper Drafts Generated Yet</p>
            <p className="mx-auto mt-1 max-w-md text-xs text-slate-400">
              Complete a bounded agentic research run above to generate a structured scholarly draft
              with claim-by-claim evidence verification and 4-format academic export.
            </p>
          </div>
        ) : (
          <>
            {/* Human Review Gate + Export Bar */}
            <div className="my-4 flex flex-col gap-3 rounded-xl border border-slate-800 bg-slate-950/75 p-4 xl:flex-row xl:items-center xl:justify-between">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => (editMode ? setEditMode(false) : startEditing())}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 transition hover:border-slate-600 hover:bg-slate-800"
                >
                  <Edit3 className="h-3.5 w-3.5 text-emerald-400" />
                  {editMode ? "Cancel Editing" : "Toggle Edit Mode"}
                </button>

                {editMode && (
                  <button
                    type="button"
                    onClick={() => void handleSaveDraftEdits()}
                    disabled={savingDraft}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500 px-3.5 py-2 text-xs font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-60"
                  >
                    {savingDraft ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Save className="h-3.5 w-3.5" />
                    )}
                    Save Changes (Increments Version)
                  </button>
                )}

                <div className="mx-1 hidden h-5 w-px bg-slate-800 sm:block" />

                <button
                  type="button"
                  onClick={() => void handleReviewDecision("approved")}
                  disabled={reviewing !== null || editMode}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3.5 py-2 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-50"
                >
                  {reviewing === "approved" ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <ShieldCheck className="h-3.5 w-3.5" />
                  )}
                  Approve Draft
                </button>

                <button
                  type="button"
                  onClick={() => void handleReviewDecision("rejected")}
                  disabled={reviewing !== null || editMode}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/30 bg-rose-950/40 px-3 py-2 text-xs font-medium text-rose-200 transition hover:bg-rose-900/50 disabled:opacity-50"
                >
                  {reviewing === "rejected" ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <XCircle className="h-3.5 w-3.5" />
                  )}
                  Reject Draft
                </button>
              </div>

              {/* 4-Format Export Buttons */}
              <div className="flex flex-wrap items-center gap-2">
                {EXPORT_BUTTONS.map((btn) => {
                  const isApproved = activeDraft.review_status === "approved";
                  const guardTooltip = isApproved
                    ? `Download ${btn.label}`
                    : "Human-in-the-loop guardrail: verify claims and click 'Approve Draft' to unlock academic exports.";
                  return (
                    <button
                      key={btn.format}
                      type="button"
                      title={guardTooltip}
                      disabled={!isApproved || exportingFormat !== null}
                      onClick={() => void handleExport(btn.format)}
                      className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-2 font-mono text-xs transition ${
                        isApproved
                          ? "border-emerald-500/40 bg-slate-900 text-slate-100 hover:border-emerald-400 hover:bg-emerald-500/15"
                          : "cursor-not-allowed border-slate-800 bg-slate-950/50 text-slate-500"
                      }`}
                    >
                      {exportingFormat === btn.format ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin text-emerald-400" />
                      ) : (
                        btn.icon
                      )}
                      {btn.label}
                      {isApproved && <Download className="h-3 w-3 text-emerald-400" />}
                    </button>
                  );
                })}
              </div>
            </div>

            {activeDraft.review_status !== "approved" && (
              <p className="mb-4 font-mono text-[11px] text-amber-300/90">
                Guardrail active: Export formats (.md, .docx, .tex, .bib) unlock once a researcher
                audits the claims below and clicks “Approve Draft”. Saving edits increments draft
                version and resets approval to Needs Researcher Review.
              </p>
            )}

            {/* Side-by-Side Manuscript Editor (Left) & Claim ↔ Evidence Verifier (Right) */}
            <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
              {/* Left: Manuscript Sections / In-Place Editor */}
              <div className="space-y-4 lg:col-span-7">
                <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-5">
                  {editMode ? (
                    <div className="space-y-4">
                      <div>
                        <label className="mb-1 block font-mono text-[11px] uppercase text-emerald-400">
                          Manuscript Title
                        </label>
                        <input
                          type="text"
                          value={editTitle}
                          onChange={(e) => setEditTitle(e.target.value)}
                          className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-display text-2xl text-slate-100 focus:border-emerald-400 focus:outline-none"
                        />
                      </div>

                      {editSections.map((sec, idx) => (
                        <div
                          key={idx}
                          className="space-y-2 rounded-xl border border-slate-800 bg-slate-900/60 p-3.5"
                        >
                          <label className="block font-mono text-[10px] uppercase text-slate-400">
                            Section {idx + 1} Heading
                          </label>
                          <input
                            type="text"
                            value={sec.heading}
                            onChange={(e) => {
                              const next = [...editSections];
                              next[idx] = { ...next[idx], heading: e.target.value };
                              setEditSections(next);
                            }}
                            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm font-semibold text-slate-100 focus:border-emerald-400 focus:outline-none"
                          />
                          <label className="block font-mono text-[10px] uppercase text-slate-400">
                            Section Content
                          </label>
                          <textarea
                            rows={6}
                            value={sec.content}
                            onChange={(e) => {
                              const next = [...editSections];
                              next[idx] = { ...next[idx], content: e.target.value };
                              setEditSections(next);
                            }}
                            className="w-full rounded-lg border border-slate-700 bg-slate-950 p-3 text-xs leading-relaxed text-slate-200 focus:border-emerald-400 focus:outline-none"
                          />
                        </div>
                      ))}
                    </div>
                  ) : (
                    <article className="space-y-6">
                      <header className="border-b border-slate-800 pb-4">
                        <h4 className="font-display text-3xl leading-tight text-slate-100">
                          {activeDraft.title}
                        </h4>
                        <p className="mt-1.5 font-mono text-xs text-slate-400">
                          Draft v{activeDraft.version} · {activeDraft.sections.length} sections ·{" "}
                          {activeDraft.claims.length} audited claims
                        </p>
                      </header>

                      {activeDraft.sections.map((sec, idx) => (
                        <section key={`${sec.heading}-${idx}`} className="space-y-2">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <h5 className="font-display text-xl text-slate-100">{sec.heading}</h5>
                            {sec.needs_researcher_input && (
                              <span className="rounded border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 font-mono text-[10px] text-amber-300">
                                Needs Researcher Input
                              </span>
                            )}
                          </div>
                          <div className="whitespace-pre-wrap text-sm leading-relaxed text-slate-300">
                            {sec.content}
                          </div>
                          {sec.claim_ids && sec.claim_ids.length > 0 && (
                            <div className="flex flex-wrap items-center gap-1.5 pt-1">
                              <span className="font-mono text-[10px] text-slate-500">
                                Linked claims:
                              </span>
                              {sec.claim_ids.map((cid) => {
                                const cl = activeDraft.claims.find((c) => c.claim_id === cid);
                                return (
                                  <button
                                    key={cid}
                                    type="button"
                                    onClick={() => setSelectedClaimId(cid)}
                                    className={`rounded border px-1.5 py-0.5 font-mono text-[10px] transition ${
                                      selectedClaimId === cid
                                        ? "border-emerald-400 bg-emerald-500/20 text-emerald-200"
                                        : cl
                                          ? claimSupportStyle(cl.support_status)
                                          : "border-slate-800 bg-slate-900 text-slate-400"
                                    }`}
                                  >
                                    {cid.slice(0, 8)}
                                  </button>
                                );
                              })}
                            </div>
                          )}
                        </section>
                      ))}
                    </article>
                  )}
                </div>
              </div>

              {/* Right: Interactive Claims Audit & Exact Evidence Span Verifier */}
              <div className="space-y-4 lg:col-span-5">
                <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-4">
                  <div className="mb-3 flex items-center justify-between">
                    <div>
                      <span className="font-mono text-[10px] uppercase tracking-wider text-emerald-400">
                        Claim-Level Audit
                      </span>
                      <h4 className="font-display text-xl text-slate-100">
                        Interactive Claim ↔ Evidence Verifier
                      </h4>
                    </div>
                    <span className="font-mono text-xs text-slate-400">
                      {activeDraft.claims.length} claims
                    </span>
                  </div>

                  {activeDraft.claims.length === 0 ? (
                    <p className="py-6 text-center text-xs text-slate-500">
                      No structured claims attached to this draft.
                    </p>
                  ) : (
                    <div className="max-h-72 space-y-2 overflow-y-auto pr-1">
                      {activeDraft.claims.map((claim, idx) => {
                        const isSelected = claim.claim_id === selectedClaimId;
                        return (
                          <button
                            key={claim.claim_id}
                            type="button"
                            onClick={() => setSelectedClaimId(claim.claim_id)}
                            className={`w-full rounded-xl border p-3 text-left transition ${
                              isSelected
                                ? "border-emerald-400 bg-emerald-500/10"
                                : "border-slate-800 bg-slate-900/60 hover:border-slate-700"
                            }`}
                          >
                            <div className="mb-1.5 flex items-center justify-between gap-2">
                              <span className="font-mono text-[10px] text-slate-400">
                                Claim #{idx + 1} · {claim.evidence_ids.length}{" "}
                                {claim.evidence_ids.length === 1 ? "span" : "spans"}
                              </span>
                              <span
                                className={`rounded border px-2 py-0.5 font-mono text-[10px] uppercase ${claimSupportStyle(
                                  claim.support_status,
                                )}`}
                              >
                                {claim.support_status}
                              </span>
                            </div>
                            <p className="text-xs leading-relaxed text-slate-200">{claim.text}</p>
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>

                {/* Selected Claim's Exact Evidence Spans */}
                <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-4">
                  <div className="mb-2.5 flex items-center justify-between">
                    <span className="font-mono text-[11px] uppercase tracking-wider text-emerald-400">
                      Backing Source Evidence Spans
                    </span>
                    {evidenceIndexing && (
                      <span className="inline-flex items-center gap-1 font-mono text-[11px] text-slate-400">
                        <Loader2 className="h-3 w-3 animate-spin text-emerald-400" />
                        Indexing spans...
                      </span>
                    )}
                  </div>

                  {!selectedClaim ? (
                    <p className="py-6 text-center text-xs text-slate-500">
                      Select any claim above to inspect its exact source text, DOI, section, and
                      page/character offsets.
                    </p>
                  ) : selectedClaim.evidence_ids.length === 0 ? (
                    <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4 text-xs text-slate-400">
                      This claim has zero linked evidence spans (`{selectedClaim.support_status}`).
                      Consider editing or qualifying this statement before approving the draft.
                    </div>
                  ) : (
                    <div className="space-y-3">
                      {selectedClaim.evidence_ids.map((eid) => {
                        const hit = evidenceIndex[eid];
                        if (!hit) {
                          return (
                            <div
                              key={eid}
                              className="rounded-lg border border-slate-800 bg-slate-900/50 p-3 font-mono text-xs text-slate-400"
                            >
                              {evidenceIndexing
                                ? `Resolving span ${eid.slice(0, 12)}...`
                                : `Evidence Span ID: ${eid}`}
                            </div>
                          );
                        }
                        const { span, source } = hit;
                        return (
                          <div
                            key={eid}
                            className="rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-3.5"
                          >
                            <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
                              <span className="text-xs font-semibold text-slate-100">
                                {source.title}
                              </span>
                              {source.doi && (
                                <a
                                  href={
                                    source.doi.startsWith("http")
                                      ? source.doi
                                      : `https://doi.org/${source.doi}`
                                  }
                                  target="_blank"
                                  rel="noopener noreferrer"
                                  className="inline-flex items-center gap-1 font-mono text-[11px] text-emerald-400 hover:underline"
                                >
                                  DOI <ExternalLink className="h-3 w-3" />
                                </a>
                              )}
                            </div>

                            <div className="mb-2 flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
                              {span.locator.page != null && (
                                <span className="rounded bg-emerald-500/20 px-2 py-0.5 text-emerald-300">
                                  p. {span.locator.page}
                                </span>
                              )}
                              {span.locator.section && (
                                <span className="rounded border border-slate-800 bg-slate-900 px-2 py-0.5 text-sky-300">
                                  § {span.locator.section}
                                </span>
                              )}
                              {span.locator.start_offset != null &&
                                span.locator.end_offset != null && (
                                  <span className="rounded border border-slate-800 bg-slate-900 px-2 py-0.5 text-slate-400">
                                    offsets {span.locator.start_offset}–{span.locator.end_offset}
                                  </span>
                                )}
                            </div>

                            <p className="whitespace-pre-wrap text-xs leading-relaxed text-slate-200">
                              “{span.text}”
                            </p>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              </div>
            </div>
          </>
        )}
      </section>
    </div>
  );
}
