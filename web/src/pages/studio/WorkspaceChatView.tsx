import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  BookOpen,
  CheckSquare,
  Cpu,
  ExternalLink,
  Filter,
  KeyRound,
  Loader2,
  MessageSquare,
  Plus,
  Send,
  Square,
  Trash2,
  X,
} from "lucide-react";
import { api, hasAnyBrowserBYOK } from "../../lib/api";
import type {
  ChatMessage,
  ChatThread,
  CitationItem,
  EvidenceSpan,
  ResearchSource,
  Workspace,
} from "../../types";

export interface WorkspaceChatViewProps {
  workspace: Workspace;
  sources: ResearchSource[];
}

interface ActiveCitationSelection {
  citation: CitationItem;
  matchedSource: ResearchSource | null;
}

export default function WorkspaceChatView({ workspace, sources }: WorkspaceChatViewProps) {
  const [threads, setThreads] = useState<ChatThread[]>([]);
  const [threadsLoading, setThreadsLoading] = useState(true);
  const [activeThreadId, setActiveThreadId] = useState<string | null>(null);
  const [creatingThread, setCreatingThread] = useState(false);
  const [deletingThreadId, setDeletingThreadId] = useState<string | null>(null);

  // Source Scope Filter (empty = All Workspace Sources)
  const [selectedSourceIds, setSelectedSourceIds] = useState<string[]>([]);
  const [showScopePanel, setShowScopePanel] = useState(false);

  // Messages & Streaming state
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [messagesLoading, setMessagesLoading] = useState(false);
  const [prompt, setPrompt] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [streamDraft, setStreamDraft] = useState("");
  const [streamCitations, setStreamCitations] = useState<CitationItem[]>([]);
  const [streamMeta, setStreamMeta] = useState<{
    provider?: string;
    model?: string;
    is_byok?: boolean;
  } | null>(null);
  const [chatError, setChatError] = useState<string | null>(null);

  // Right-side Evidence Inspector Drawer
  const [activeCitation, setActiveCitation] = useState<ActiveCitationSelection | null>(null);
  const [drawerSpans, setDrawerSpans] = useState<EvidenceSpan[]>([]);
  const [drawerLoading, setDrawerLoading] = useState(false);

  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  // Load threads when workspace changes
  useEffect(() => {
    let mounted = true;
    setThreadsLoading(true);
    setActiveThreadId(null);
    setMessages([]);
    setSelectedSourceIds([]);
    setActiveCitation(null);

    api
      .listThreads(workspace.workspace_id)
      .then((list) => {
        if (!mounted) return;
        setThreads(list);
        if (list.length > 0) {
          setActiveThreadId(list[0].thread_id);
        }
      })
      .catch((err) => {
        if (!mounted) return;
        setChatError(err instanceof Error ? err.message : "Could not load chat threads.");
      })
      .finally(() => {
        if (mounted) setThreadsLoading(false);
      });

    return () => {
      mounted = false;
    };
  }, [workspace.workspace_id]);

  // Load messages when activeThreadId changes
  useEffect(() => {
    if (!activeThreadId) {
      setMessages([]);
      return;
    }
    let mounted = true;
    setMessagesLoading(true);
    setChatError(null);

    api
      .listMessages(activeThreadId)
      .then((list) => {
        if (mounted) setMessages(list);
      })
      .catch((err) => {
        if (mounted) {
          setChatError(err instanceof Error ? err.message : "Could not load thread messages.");
        }
      })
      .finally(() => {
        if (mounted) setMessagesLoading(false);
      });

    return () => {
      mounted = false;
    };
  }, [activeThreadId]);

  // Auto-scroll on new messages or streaming delta
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streamDraft]);

  const handleCreateThread = async (initialTitle?: string): Promise<ChatThread | null> => {
    setCreatingThread(true);
    setChatError(null);
    try {
      const created = await api.createThread(
        workspace.workspace_id,
        initialTitle || "Literature Q&A Session",
        selectedSourceIds.length > 0 ? selectedSourceIds : undefined,
      );
      setThreads((prev) => [created, ...prev]);
      setActiveThreadId(created.thread_id);
      setMessages([]);
      return created;
    } catch (err) {
      setChatError(err instanceof Error ? err.message : "Could not create chat thread.");
      return null;
    } finally {
      setCreatingThread(false);
    }
  };

  const handleDeleteThread = async (threadId: string) => {
    setDeletingThreadId(threadId);
    setChatError(null);
    try {
      await api.deleteThread(threadId);
      const remaining = threads.filter((t) => t.thread_id !== threadId);
      setThreads(remaining);
      if (activeThreadId === threadId) {
        setActiveThreadId(remaining[0]?.thread_id || null);
      }
    } catch (err) {
      setChatError(err instanceof Error ? err.message : "Could not delete thread.");
    } finally {
      setDeletingThreadId(null);
    }
  };

  const toggleSourceScope = (sourceId: string) => {
    setSelectedSourceIds((prev) =>
      prev.includes(sourceId) ? prev.filter((id) => id !== sourceId) : [...prev, sourceId],
    );
  };

  const handleSend = async (overrideQuestion?: string) => {
    const content = (overrideQuestion ?? prompt).trim();
    if (!content || streaming) return;

    setChatError(null);
    let threadId = activeThreadId;
    if (!threadId) {
      const autoTitle = content.length > 52 ? `${content.slice(0, 52)}...` : content;
      const created = await handleCreateThread(autoTitle);
      if (!created) return;
      threadId = created.thread_id;
    }

    const optimisticUserMsg: ChatMessage = {
      message_id: `temp-user-${Date.now()}`,
      thread_id: threadId,
      role: "user",
      content,
      citations: [],
      evidence_ids: [],
      created_at: new Date().toISOString(),
    };

    setPrompt("");
    setMessages((prev) => [...prev, optimisticUserMsg]);
    setStreaming(true);
    setStreamDraft("");
    setStreamCitations([]);
    setStreamMeta({
      is_byok: hasAnyBrowserBYOK(),
    });

    let accumulated = "";
    let latestCitations: CitationItem[] = [];
    let latestMeta: { provider?: string; model?: string; is_byok?: boolean } = {
      is_byok: hasAnyBrowserBYOK(),
    };

    try {
      await api.streamMessage(
        threadId,
        content,
        {
          onMeta: (meta) => {
            latestMeta = {
              provider: meta.provider || latestMeta.provider,
              model: meta.model || latestMeta.model,
              is_byok: meta.is_byok ?? latestMeta.is_byok,
            };
            setStreamMeta({ ...latestMeta });
          },
          onChunk: (delta) => {
            accumulated += delta;
            setStreamDraft(accumulated);
          },
          onCitations: (citations, rawMeta) => {
            latestCitations = citations;
            setStreamCitations(citations);
            if (rawMeta) {
              const prov =
                typeof rawMeta.provider === "string"
                  ? rawMeta.provider
                  : typeof rawMeta.provider_used === "string"
                    ? rawMeta.provider_used
                    : undefined;
              const mod =
                typeof rawMeta.model === "string"
                  ? rawMeta.model
                  : typeof rawMeta.model_used === "string"
                    ? rawMeta.model_used
                    : undefined;
              if (prov || mod || typeof rawMeta.is_byok === "boolean") {
                latestMeta = {
                  provider: prov || latestMeta.provider,
                  model: mod || latestMeta.model,
                  is_byok:
                    typeof rawMeta.is_byok === "boolean" ? rawMeta.is_byok : latestMeta.is_byok,
                };
                setStreamMeta({ ...latestMeta });
              }
            }
          },
          onSaved: (savedMessage) => {
            setMessages((prev) => [
              ...prev,
              {
                ...savedMessage,
                provider_used: savedMessage.provider_used || latestMeta.provider || null,
                model_used: savedMessage.model_used || latestMeta.model || null,
              },
            ]);
          },
          onError: (detail) => {
            setChatError(detail);
          },
        },
        selectedSourceIds.length > 0 ? selectedSourceIds : undefined,
      );

      // Refresh thread list counts/timestamps quietly
      api
        .listThreads(workspace.workspace_id)
        .then((updated) => setThreads(updated))
        .catch(() => {});

      // Fallback if backend ended stream without emitting message_saved
      setMessages((prev) => {
        const hasAssistantReply = prev[prev.length - 1]?.role === "assistant";
        if (!hasAssistantReply && accumulated.trim()) {
          return [
            ...prev,
            {
              message_id: `assistant-${Date.now()}`,
              thread_id: threadId!,
              role: "assistant",
              content: accumulated,
              citations: latestCitations,
              evidence_ids: [],
              provider_used: latestMeta.provider || null,
              model_used: latestMeta.model || null,
              created_at: new Date().toISOString(),
            },
          ];
        }
        return prev;
      });
    } catch (err) {
      setChatError(err instanceof Error ? err.message : "Streaming response failed.");
    } finally {
      setStreaming(false);
      setStreamDraft("");
      setStreamCitations([]);
    }
  };

  const openCitationInspector = async (citation: CitationItem) => {
    const matched =
      sources.find(
        (s) =>
          (citation.source_id && s.source_id === citation.source_id) ||
          (citation.document_id && s.source_id === citation.document_id) ||
          s.title.toLowerCase() === citation.filename.toLowerCase() ||
          citation.filename.toLowerCase().includes(s.title.toLowerCase().slice(0, 24)),
      ) || null;

    setActiveCitation({ citation, matchedSource: matched });
    setDrawerSpans([]);

    if (matched) {
      setDrawerLoading(true);
      try {
        const spans = await api.listSourceEvidence(matched.source_id);
        setDrawerSpans(spans);
      } catch {
        setDrawerSpans([]);
      } finally {
        setDrawerLoading(false);
      }
    }
  };

  const prioritizedDrawerSpans = useMemo(() => {
    if (!activeCitation) return [];
    const targetPage = activeCitation.citation.page;
    return [...drawerSpans].sort((a, b) => {
      const aMatch = a.locator.page === targetPage ? 0 : 1;
      const bMatch = b.locator.page === targetPage ? 0 : 1;
      return aMatch - bMatch;
    });
  }, [drawerSpans, activeCitation]);

  const samplePrompts = [
    "Compare the primary methodologies and datasets across our workspace sources.",
    "What empirical limitations or failure modes are reported, with exact page citations?",
    "Synthesize consensus findings vs. open disagreements across the indexed papers.",
  ];

  return (
    <div className="grid min-h-[calc(100vh-12rem)] grid-cols-1 gap-5 lg:grid-cols-12">
      {/* Left Column: Thread List + Source Scope Filter */}
      <aside className="flex flex-col gap-4 lg:col-span-4 xl:col-span-3">
        {/* Threads Panel */}
        <div className="flex flex-1 flex-col rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg">
          <div className="mb-3 flex items-center justify-between gap-2">
            <div>
              <span className="font-mono text-[10px] uppercase tracking-wider text-emerald-400">
                Multi-Turn Memory
              </span>
              <h2 className="font-display text-xl text-slate-100">Cited Chat Threads</h2>
            </div>
            <button
              type="button"
              onClick={() => void handleCreateThread()}
              disabled={creatingThread}
              className="inline-flex items-center gap-1 rounded-lg bg-emerald-500 px-2.5 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:opacity-60"
            >
              {creatingThread ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Plus className="h-3.5 w-3.5" />
              )}
              New Chat Thread
            </button>
          </div>

          <div className="max-h-64 flex-1 space-y-1.5 overflow-y-auto pr-1 lg:max-h-80">
            {threadsLoading ? (
              <div className="space-y-2 py-2">
                {[1, 2, 3].map((i) => (
                  <div
                    key={i}
                    className="h-12 animate-pulse rounded-xl border border-slate-800 bg-slate-950/50"
                  />
                ))}
              </div>
            ) : threads.length === 0 ? (
              <div className="rounded-xl border border-dashed border-slate-800 bg-slate-950/50 p-4 text-center text-xs text-slate-400">
                No threads yet. Ask a question on the right or start a new thread.
              </div>
            ) : (
              threads.map((t) => {
                const isSelected = t.thread_id === activeThreadId;
                return (
                  <div
                    key={t.thread_id}
                    className={`group flex items-center justify-between gap-2 rounded-xl border px-3 py-2.5 transition ${
                      isSelected
                        ? "border-emerald-500/40 bg-emerald-500/10 text-slate-100"
                        : "border-slate-800/80 bg-slate-950/60 text-slate-300 hover:border-slate-700"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => setActiveThreadId(t.thread_id)}
                      className="min-w-0 flex-1 text-left"
                    >
                      <div className="truncate text-xs font-medium">{t.title}</div>
                      <div className="mt-0.5 font-mono text-[10px] text-slate-400">
                        {t.message_count} {t.message_count === 1 ? "msg" : "msgs"}
                      </div>
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleDeleteThread(t.thread_id)}
                      disabled={deletingThreadId === t.thread_id}
                      aria-label={`Delete thread ${t.title}`}
                      className="rounded p-1 text-slate-500 opacity-70 transition hover:bg-rose-950/60 hover:text-rose-300 group-hover:opacity-100"
                    >
                      {deletingThreadId === t.thread_id ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Trash2 className="h-3.5 w-3.5" />
                      )}
                    </button>
                  </div>
                );
              })
            )}
          </div>
        </div>

        {/* Source Scope Filter Panel */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg">
          <button
            type="button"
            onClick={() => setShowScopePanel((v) => !v)}
            className="flex w-full items-center justify-between text-left"
          >
            <div>
              <div className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-emerald-400">
                <Filter className="h-3 w-3" /> Retrieval Scope Filter
              </div>
              <div className="mt-0.5 text-xs font-medium text-slate-200">
                {selectedSourceIds.length === 0
                  ? `All Workspace Sources (${sources.length})`
                  : `${selectedSourceIds.length} Selected ${
                      selectedSourceIds.length === 1 ? "Source" : "Sources"
                    }`}
              </div>
            </div>
            <span className="rounded-md border border-slate-800 bg-slate-950 px-2 py-1 font-mono text-[10px] text-slate-400">
              {showScopePanel ? "Hide" : "Configure"}
            </span>
          </button>

          {showScopePanel && (
            <div className="mt-3 border-t border-slate-800 pt-3">
              <div className="mb-2 flex items-center justify-between text-[11px] text-slate-400">
                <span>Pin specific PDFs/papers:</span>
                {selectedSourceIds.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setSelectedSourceIds([])}
                    className="font-mono text-emerald-400 hover:underline"
                  >
                    Reset to All
                  </button>
                )}
              </div>

              {sources.length === 0 ? (
                <p className="text-xs text-slate-500">
                  No sources in workspace yet. Upload PDFs or discover papers in the Sources tab.
                </p>
              ) : (
                <div className="max-h-52 space-y-1.5 overflow-y-auto pr-1">
                  {sources.map((s) => {
                    const checked = selectedSourceIds.includes(s.source_id);
                    return (
                      <button
                        key={s.source_id}
                        type="button"
                        onClick={() => toggleSourceScope(s.source_id)}
                        className={`flex w-full items-start gap-2 rounded-lg border px-2.5 py-2 text-left text-xs transition ${
                          checked
                            ? "border-emerald-500/40 bg-emerald-500/10 text-slate-100"
                            : "border-slate-800/80 bg-slate-950/60 text-slate-400 hover:border-slate-700"
                        }`}
                      >
                        {checked ? (
                          <CheckSquare className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
                        ) : (
                          <Square className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-600" />
                        )}
                        <span className="line-clamp-2 leading-snug">{s.title}</span>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          )}
        </div>
      </aside>

      {/* Main Chat Canvas */}
      <section className="flex min-h-[600px] flex-col rounded-2xl border border-slate-800 bg-slate-900/70 shadow-lg lg:col-span-8 xl:col-span-9">
        {/* Canvas Header */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-5 py-3.5">
          <div className="flex items-center gap-2.5">
            <MessageSquare className="h-4 w-4 text-emerald-400" />
            <h3 className="font-display text-xl text-slate-100">
              {threads.find((t) => t.thread_id === activeThreadId)?.title ||
                "Grounded Workspace Q&A"}
            </h3>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {selectedSourceIds.length > 0 && (
              <span className="rounded-full border border-sky-500/30 bg-sky-500/10 px-2.5 py-0.5 font-mono text-[11px] text-sky-300">
                Scoped: {selectedSourceIds.length} {selectedSourceIds.length === 1 ? "source" : "sources"}
              </span>
            )}
            {hasAnyBrowserBYOK() && (
              <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 font-mono text-[11px] text-emerald-300">
                <KeyRound className="h-3 w-3" /> BYOK Priority Routing
              </span>
            )}
          </div>
        </div>

        {/* Messages Scroll Area */}
        <div className="flex-1 space-y-5 overflow-y-auto p-5">
          {messagesLoading ? (
            <div className="flex flex-col items-center justify-center py-20 text-slate-400">
              <Loader2 className="mb-2 h-7 w-7 animate-spin text-emerald-400" />
              <span className="text-xs">Loading conversation history...</span>
            </div>
          ) : messages.length === 0 && !streaming ? (
            <div className="mx-auto flex max-w-xl flex-col items-center justify-center py-12 text-center">
              <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl border border-emerald-500/30 bg-emerald-500/10 text-emerald-400">
                <BookOpen className="h-6 w-6" />
              </div>
              <h4 className="font-display text-2xl text-slate-100">
                Ask Cited Questions Across Your Corpus
              </h4>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
                Every claim is grounded in hybrid dense + BM25 retrieval with Reciprocal Rank Fusion
                and clickable <span className="font-mono text-emerald-300">[filename, p. N]</span>{" "}
                evidence locators.
              </p>

              <div className="mt-6 grid w-full gap-2 text-left">
                {samplePrompts.map((sp) => (
                  <button
                    key={sp}
                    type="button"
                    onClick={() => void handleSend(sp)}
                    className="rounded-xl border border-slate-800 bg-slate-950/70 px-4 py-3 text-xs text-slate-300 transition hover:border-emerald-500/40 hover:bg-slate-950 hover:text-emerald-200"
                  >
                    “{sp}”
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <>
              {messages.map((msg) => {
                const isUser = msg.role === "user";
                return (
                  <div
                    key={msg.message_id}
                    className={`flex ${isUser ? "justify-end" : "justify-start"}`}
                  >
                    <div
                      className={`max-w-3xl rounded-2xl px-4 py-3.5 ${
                        isUser
                          ? "border border-emerald-500/30 bg-emerald-500/15 text-slate-100"
                          : "border border-slate-800 bg-slate-950/85 text-slate-200"
                      }`}
                    >
                      {!isUser && (msg.provider_used || msg.model_used) && (
                        <div className="mb-2 flex flex-wrap items-center gap-1.5">
                          <span className="inline-flex items-center gap-1 rounded-md border border-slate-800 bg-slate-900 px-2 py-0.5 font-mono text-[10px] text-slate-300">
                            <Cpu className="h-3 w-3 text-emerald-400" />
                            {msg.provider_used || "orchestrator"}
                            {msg.model_used ? ` · ${msg.model_used}` : ""}
                          </span>
                          {hasAnyBrowserBYOK() && (
                            <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300">
                              BYOK
                            </span>
                          )}
                        </div>
                      )}

                      <div className="whitespace-pre-wrap text-sm leading-relaxed">
                        {msg.content}
                      </div>

                      {!isUser && msg.citations && msg.citations.length > 0 && (
                        <div className="mt-3 border-t border-slate-800/80 pt-2.5">
                          <div className="mb-1.5 font-mono text-[10px] uppercase tracking-wider text-slate-400">
                            Verified Citations (Click to inspect source page)
                          </div>
                          <div className="flex flex-wrap gap-1.5">
                            {msg.citations.map((cit, idx) => (
                              <button
                                key={`${cit.filename}-${cit.page}-${idx}`}
                                type="button"
                                onClick={() => void openCitationInspector(cit)}
                                className="inline-flex items-center gap-1 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2 py-1 font-mono text-[11px] text-emerald-300 transition hover:border-emerald-400 hover:bg-emerald-500/20"
                              >
                                [{cit.filename.length > 34 ? `${cit.filename.slice(0, 34)}…` : cit.filename}
                                , p. {cit.page}]
                              </button>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}

              {/* Live Streaming Assistant Bubble */}
              {streaming && (
                <div className="flex justify-start">
                  <div className="max-w-3xl rounded-2xl border border-emerald-500/30 bg-slate-950/90 px-4 py-3.5 text-slate-200">
                    <div className="mb-2 flex flex-wrap items-center gap-2">
                      <span className="inline-flex items-center gap-1.5 rounded-md border border-slate-800 bg-slate-900 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
                        <Loader2 className="h-3 w-3 animate-spin" />
                        {streamMeta?.provider
                          ? `${streamMeta.provider}${streamMeta.model ? ` · ${streamMeta.model}` : ""}`
                          : "Routing via Multi-Key Orchestrator..."}
                      </span>
                      {streamMeta?.is_byok && (
                        <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300">
                          BYOK
                        </span>
                      )}
                    </div>

                    <div className="whitespace-pre-wrap text-sm leading-relaxed">
                      {streamDraft || (
                        <span className="text-xs text-slate-400">
                          Retrieving hybrid evidence spans & synthesizing cited response...
                        </span>
                      )}
                    </div>

                    {streamCitations.length > 0 && (
                      <div className="mt-3 flex flex-wrap gap-1.5 border-t border-slate-800/80 pt-2.5">
                        {streamCitations.map((cit, idx) => (
                          <button
                            key={`stream-${idx}`}
                            type="button"
                            onClick={() => void openCitationInspector(cit)}
                            className="rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2 py-1 font-mono text-[11px] text-emerald-300"
                          >
                            [{cit.filename}, p. {cit.page}]
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              )}
            </>
          )}
          <div ref={messagesEndRef} />
        </div>

        {/* Error Banner */}
        {chatError && (
          <div className="mx-5 mb-3 flex items-center justify-between rounded-xl border border-rose-500/30 bg-rose-950/40 px-3.5 py-2 text-xs text-rose-200">
            <div className="flex items-center gap-2">
              <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
              <span>{chatError}</span>
            </div>
            <button
              type="button"
              onClick={() => setChatError(null)}
              aria-label="Dismiss chat error"
              className="text-rose-300 hover:text-white"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        )}

        {/* Composer */}
        <div className="border-t border-slate-800 bg-slate-950/60 p-4">
          <div className="flex items-end gap-2.5">
            <textarea
              rows={2}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void handleSend();
                }
              }}
              placeholder="Ask a grounded research question... (Press Enter to send, Shift+Enter for newline)"
              aria-label="Chat message input"
              className="flex-1 resize-none rounded-xl border border-slate-700/90 bg-slate-900 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:border-emerald-400 focus:outline-none"
            />
            <button
              type="button"
              onClick={() => void handleSend()}
              disabled={streaming || !prompt.trim()}
              aria-label="Send cited chat message"
              className="inline-flex h-11 items-center gap-2 rounded-xl bg-emerald-500 px-4 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {streaming ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
              Send
            </button>
          </div>
        </div>
      </section>

      {/* Right-Side Citation Evidence Inspector Drawer */}
      {activeCitation && (
        <div
          className="fixed inset-0 z-50 flex justify-end bg-slate-950/75 backdrop-blur-xs"
          role="dialog"
          aria-modal="true"
          aria-label="Cited evidence inspector"
        >
          <div className="flex h-full w-full max-w-xl flex-col border-l border-slate-800 bg-slate-950 shadow-2xl">
            <div className="flex items-start justify-between gap-4 border-b border-slate-800 bg-slate-900/80 p-5">
              <div>
                <span className="font-mono text-[11px] uppercase tracking-wider text-emerald-400">
                  Cited Locator Verification
                </span>
                <h3 className="mt-1 font-display text-2xl text-slate-100">
                  {activeCitation.matchedSource?.title || activeCitation.citation.filename}
                </h3>
                <div className="mt-1.5 flex flex-wrap items-center gap-2 font-mono text-xs">
                  <span className="rounded border border-emerald-500/30 bg-emerald-500/15 px-2 py-0.5 text-emerald-300">
                    Page {activeCitation.citation.page}
                  </span>
                  {activeCitation.citation.section && (
                    <span className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-sky-300">
                      § {activeCitation.citation.section}
                    </span>
                  )}
                  {activeCitation.matchedSource?.doi && (
                    <a
                      href={
                        activeCitation.matchedSource.doi.startsWith("http")
                          ? activeCitation.matchedSource.doi
                          : `https://doi.org/${activeCitation.matchedSource.doi}`
                      }
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-1 text-emerald-400 hover:underline"
                    >
                      DOI <ExternalLink className="h-3 w-3" />
                    </a>
                  )}
                </div>
              </div>
              <button
                type="button"
                onClick={() => setActiveCitation(null)}
                aria-label="Close citation inspector"
                className="rounded-lg border border-slate-800 bg-slate-950 p-2 text-slate-400 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="flex-1 space-y-4 overflow-y-auto p-5">
              {activeCitation.citation.text && (
                <div className="rounded-xl border border-emerald-500/40 bg-emerald-950/25 p-4">
                  <div className="mb-1.5 font-mono text-[11px] uppercase tracking-wider text-emerald-300">
                    Direct Cited Excerpt (p. {activeCitation.citation.page})
                  </div>
                  <p className="whitespace-pre-wrap text-xs leading-relaxed text-slate-100">
                    {activeCitation.citation.text}
                  </p>
                </div>
              )}

              {drawerLoading ? (
                <div className="flex items-center justify-center py-12 text-slate-400">
                  <Loader2 className="mr-2 h-5 w-5 animate-spin text-emerald-400" />
                  <span className="text-xs">Fetching source evidence spans...</span>
                </div>
              ) : prioritizedDrawerSpans.length > 0 ? (
                <div className="space-y-3">
                  <div className="font-mono text-[11px] uppercase tracking-wider text-slate-400">
                    Workspace Source Spans (Page {activeCitation.citation.page} highlighted first)
                  </div>
                  {prioritizedDrawerSpans.map((sp) => {
                    const isCitedPage = sp.locator.page === activeCitation.citation.page;
                    return (
                      <div
                        key={sp.evidence_id}
                        className={`rounded-xl border p-3.5 ${
                          isCitedPage
                            ? "border-emerald-500/40 bg-emerald-500/10"
                            : "border-slate-800 bg-slate-900/60"
                        }`}
                      >
                        <div className="mb-1.5 flex flex-wrap items-center gap-2 font-mono text-[11px]">
                          {sp.locator.page != null && (
                            <span
                              className={`rounded px-2 py-0.5 ${
                                isCitedPage
                                  ? "bg-emerald-500 text-slate-950 font-semibold"
                                  : "bg-slate-950 text-slate-300"
                              }`}
                            >
                              p. {sp.locator.page}
                            </span>
                          )}
                          {sp.locator.section && (
                            <span className="text-sky-300">§ {sp.locator.section}</span>
                          )}
                          {sp.locator.start_offset != null && sp.locator.end_offset != null && (
                            <span className="text-slate-500">
                              [{sp.locator.start_offset}–{sp.locator.end_offset}]
                            </span>
                          )}
                        </div>
                        <p className="whitespace-pre-wrap text-xs leading-relaxed text-slate-200">
                          {sp.text}
                        </p>
                      </div>
                    );
                  })}
                </div>
              ) : (
                !activeCitation.citation.text && (
                  <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-6 text-center text-xs text-slate-400">
                    Citation points to{" "}
                    <span className="font-mono text-slate-200">
                      {activeCitation.citation.filename} (p. {activeCitation.citation.page})
                    </span>
                    . Open the Sources tab to inspect full document spans.
                  </div>
                )
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
