import React, { useCallback, useEffect, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import {
  AlertCircle,
  BookOpen,
  Compass,
  FolderKanban,
  Home,
  KeyRound,
  Loader2,
  LogOut,
  Menu,
  MessageSquare,
  Plus,
  ShieldCheck,
  Sparkles,
  Trash2,
  UserCheck,
  X,
} from "lucide-react";
import { api, hasAnyBrowserBYOK, loadBrowserBYOK, saveBrowserBYOK } from "../lib/api";
import { useAuth } from "../lib/auth";
import type { BYOKProvider, ResearchSource, Workspace } from "../types";
import WorkspaceLibraryView from "./studio/WorkspaceLibraryView";
import WorkspaceChatView from "./studio/WorkspaceChatView";
import WorkspaceResearchView from "./studio/WorkspaceResearchView";
import BYOKSettingsView from "./studio/BYOKSettingsView";

type StudioTab = "library" | "chat" | "research" | "byok";

function resolveTabFromPathname(pathname: string): StudioTab {
  if (pathname.includes("/app/chat")) return "chat";
  if (pathname.includes("/app/research")) return "research";
  if (pathname.includes("/app/byok") || pathname.includes("/app/keys")) return "byok";
  return "library";
}

export default function StudioShell() {
  const { config, loading: authLoading, user, signIn, signInAsVisitorBYOK, signOut } = useAuth();
  const location = useLocation();
  const navigate = useNavigate();

  // Active navigation tab synced with URL path (/app, /app/chat, /app/research, /app/byok)
  const [activeTab, setActiveTab] = useState<StudioTab>(() =>
    resolveTabFromPathname(location.pathname),
  );

  useEffect(() => {
    setActiveTab(resolveTabFromPathname(location.pathname));
  }, [location.pathname]);

  const switchTab = (tab: StudioTab) => {
    setActiveTab(tab);
    const suffix = tab === "library" ? "" : `/${tab}`;
    navigate(`/app${suffix}`, { replace: true });
    setMobileDrawerOpen(false);
  };

  // Visitor Gate State (when !user)
  const [gateProvider, setGateProvider] = useState<BYOKProvider>("gemini");
  const [gateApiKey, setGateApiKey] = useState("");
  const [gateError, setGateError] = useState<string | null>(null);
  const [signingInEntra, setSigningInEntra] = useState(false);
  const [verifyingGateKey, setVerifyingGateKey] = useState(false);

  // Studio Workspaces & Sources State
  const [workspaces, setWorkspaces] = useState<Workspace[]>([]);
  const [workspacesLoading, setWorkspacesLoading] = useState(false);
  const [activeWorkspaceId, setActiveWorkspaceId] = useState<string | null>(null);
  const [sources, setSources] = useState<ResearchSource[]>([]);
  const [sourcesLoading, setSourcesLoading] = useState(false);
  const [shellError, setShellError] = useState<string | null>(null);

  // Workspace Modals & Mobile Drawer
  const [mobileDrawerOpen, setMobileDrawerOpen] = useState(false);
  const [showCreateModal, setShowCreateModal] = useState(false);
  const [newWsTitle, setNewWsTitle] = useState("");
  const [newWsDescription, setNewWsDescription] = useState("");
  const [creatingWs, setCreatingWs] = useState(false);
  const [confirmDeleteWs, setConfirmDeleteWs] = useState<Workspace | null>(null);
  const [deletingWs, setDeletingWs] = useState(false);

  // BYOK Status Badge state ("Browser Key Active" | "Vault Active" | "Free Pool")
  const [browserKeyPresent, setBrowserKeyPresent] = useState<boolean>(() => hasAnyBrowserBYOK());
  const [vaultKeyCount, setVaultKeyCount] = useState<number>(0);

  const refreshKeyBadge = useCallback(async () => {
    setBrowserKeyPresent(hasAnyBrowserBYOK());
    if (user && user.mode !== "visitor_byok") {
      try {
        const vk = await api.listVaultKeys();
        setVaultKeyCount(vk.length);
      } catch {
        setVaultKeyCount(0);
      }
    } else {
      setVaultKeyCount(0);
    }
  }, [user]);

  useEffect(() => {
    const sync = () => setBrowserKeyPresent(hasAnyBrowserBYOK());
    window.addEventListener("synqra-byok-updated", sync);
    return () => window.removeEventListener("synqra-byok-updated", sync);
  }, []);

  useEffect(() => {
    if (user) {
      void refreshKeyBadge();
    }
  }, [user, refreshKeyBadge]);

  const loadWorkspaces = useCallback(async () => {
    if (!user) return;
    setWorkspacesLoading(true);
    setShellError(null);
    try {
      const list = await api.listWorkspaces();
      if (list.length > 0) {
        setWorkspaces(list);
        setActiveWorkspaceId((prev) =>
          prev && list.some((w) => w.workspace_id === prev) ? prev : list[0].workspace_id,
        );
      } else {
        // Auto-provision an active Research Lab on cold start so Studio never opens into an empty void
        try {
          const seeded = await api.createWorkspace(
            "RAG & Citation Faithfulness Lab",
            "Evidence-first literature corpus with 5-provider discovery, hybrid RRF search, and UUID claim verification.",
          );
          setWorkspaces([seeded]);
          setActiveWorkspaceId(seeded.workspace_id);
        } catch {
          setWorkspaces([]);
          setActiveWorkspaceId(null);
        }
      }
    } catch (err) {
      setShellError(err instanceof Error ? err.message : "Could not load workspaces.");
    } finally {
      setWorkspacesLoading(false);
    }
  }, [user]);

  useEffect(() => {
    if (user) {
      void loadWorkspaces();
    }
  }, [user, loadWorkspaces]);

  const refreshSources = useCallback(async () => {
    if (!activeWorkspaceId) {
      setSources([]);
      return;
    }
    setSourcesLoading(true);
    try {
      const list = await api.listSources(activeWorkspaceId);
      setSources(list);
    } catch {
      setSources([]);
    } finally {
      setSourcesLoading(false);
    }
  }, [activeWorkspaceId]);

  useEffect(() => {
    void refreshSources();
  }, [refreshSources]);

  useEffect(() => {
    if (!showCreateModal && !confirmDeleteWs && !mobileDrawerOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setShowCreateModal(false);
        setConfirmDeleteWs(null);
        setMobileDrawerOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [showCreateModal, confirmDeleteWs, mobileDrawerOpen]);

  const activeWorkspace = workspaces.find((w) => w.workspace_id === activeWorkspaceId) || null;

  const handleEntraSignIn = async () => {
    setGateError(null);
    setSigningInEntra(true);
    try {
      await signIn();
    } catch (err) {
      setGateError(err instanceof Error ? err.message : "Microsoft Entra ID sign-in failed.");
    } finally {
      setSigningInEntra(false);
    }
  };

  const handleVisitorBYOKSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = gateApiKey.trim();
    if (!cleaned) {
      setGateError("Paste a valid Gemini, Groq, Cerebras, OpenRouter, or OpenAI API key.");
      return;
    }
    setGateError(null);
    setVerifyingGateKey(true);
    try {
      // Optionally verify key against backend if reachable, then save to browser BYOK store
      try {
        const check = await api.verifyKey(gateProvider, cleaned);
        if (!check.valid) {
          setGateError(check.error || "API key rejected by provider. Double-check the key.");
          setVerifyingGateKey(false);
          return;
        }
      } catch {
        // Proceed if offline/verification endpoint requires session
      }
      const store = loadBrowserBYOK();
      const existing = store.keys[gateProvider] || [];
      saveBrowserBYOK({
        ...store,
        keys: {
          ...store.keys,
          [gateProvider]: existing.includes(cleaned) ? existing : [...existing, cleaned],
        },
      });
      signInAsVisitorBYOK();
      setGateApiKey("");
    } finally {
      setVerifyingGateKey(false);
    }
  };

  const handleCreateFirstWorkspace = async () => {
    setCreatingWs(true);
    setShellError(null);
    try {
      const created = await api.createWorkspace(
        "Primary Literature Review",
        "Evidence-grounded corpus for cited synthesis, claim verification, and paper drafting.",
      );
      setWorkspaces([created]);
      setActiveWorkspaceId(created.workspace_id);
    } catch (err) {
      setShellError(err instanceof Error ? err.message : "Could not create workspace.");
    } finally {
      setCreatingWs(false);
    }
  };

  const handleCreateWorkspaceSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const title = newWsTitle.trim();
    if (!title) return;
    setCreatingWs(true);
    setShellError(null);
    try {
      const created = await api.createWorkspace(title, newWsDescription.trim() || undefined);
      setWorkspaces((prev) => [created, ...prev]);
      setActiveWorkspaceId(created.workspace_id);
      setNewWsTitle("");
      setNewWsDescription("");
      setShowCreateModal(false);
    } catch (err) {
      setShellError(err instanceof Error ? err.message : "Failed to create workspace.");
    } finally {
      setCreatingWs(false);
    }
  };

  const handleConfirmDeleteWorkspace = async () => {
    if (!confirmDeleteWs) return;
    setDeletingWs(true);
    setShellError(null);
    try {
      await api.deleteWorkspace(confirmDeleteWs.workspace_id);
      const next = workspaces.filter((w) => w.workspace_id !== confirmDeleteWs.workspace_id);
      setWorkspaces(next);
      if (activeWorkspaceId === confirmDeleteWs.workspace_id) {
        setActiveWorkspaceId(next[0]?.workspace_id || null);
      }
      setConfirmDeleteWs(null);
    } catch (err) {
      setShellError(err instanceof Error ? err.message : "Failed to delete workspace.");
    } finally {
      setDeletingWs(false);
    }
  };

  const byokBadgeLabel = browserKeyPresent
    ? "Browser Key Active"
    : vaultKeyCount > 0
      ? "Vault Active"
      : "Free Pool";

  // 1. Auth Loading Screen
  if (authLoading) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center bg-slate-950 text-slate-200">
        <Loader2 className="mb-3 h-8 w-8 animate-spin text-emerald-400" />
        <p className="font-mono text-xs text-slate-400">
          Initializing SYNQRA Scholar Studio...
        </p>
      </div>
    );
  }

  // 2. Researcher Access Gate (when unauthenticated in Entra ID mode or signed out)
  if (!user) {
    return (
      <div className="min-h-screen bg-slate-950 px-4 py-12 text-slate-100">
        <div className="mx-auto max-w-4xl">
          <div className="mb-8 flex flex-wrap items-center justify-between gap-4">
            <Link to="/" className="inline-flex items-center gap-2.5">
              <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-emerald-500/40 bg-emerald-500/15 font-mono text-sm font-bold text-emerald-300">
                SQ
              </div>
              <div>
                <div className="font-display text-xl tracking-tight text-white">SYNQRA Scholar</div>
                <div className="font-mono text-[10px] uppercase tracking-widest text-emerald-400">
                  Researcher Studio Gate
                </div>
              </div>
            </Link>

            <div className="flex items-center gap-2">
              <Link
                to="/"
                className="rounded-lg border border-slate-800 bg-slate-900/70 px-3 py-1.5 text-xs text-slate-300 hover:border-slate-700 hover:text-white"
              >
                Website
              </Link>
              <Link
                to="/demo"
                className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-1.5 text-xs font-medium text-emerald-300 hover:bg-emerald-500/20"
              >
                <Compass className="h-3.5 w-3.5" />
                Explore Zero-Key Showcase (/demo)
              </Link>
            </div>
          </div>

          <div className="mb-8 text-center">
            <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 font-mono text-[11px] uppercase tracking-wider text-emerald-300">
              Dual-Path Researcher Access
            </span>
            <h1 className="mt-3 font-display text-4xl text-slate-100 sm:text-5xl">
              Enter the Live Research Studio
            </h1>
            <p className="mx-auto mt-2 max-w-2xl text-sm text-slate-400">
              Sign in with institutional Microsoft Entra ID for persistent cloud workspaces &amp;
              encrypted vault keys, or launch immediately in zero-account Browser-Only BYOK mode.
            </p>
          </div>

          {gateError && (
            <div className="mb-6 flex items-center gap-2 rounded-xl border border-rose-500/30 bg-rose-950/40 px-4 py-3 text-xs text-rose-200">
              <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
              <span>{gateError}</span>
            </div>
          )}

          <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
            {/* Path 1: Microsoft Entra ID */}
            <div className="flex flex-col justify-between rounded-2xl border border-slate-800 bg-slate-900/70 p-6 shadow-xl">
              <div>
                <div className="mb-3 inline-flex items-center gap-1.5 rounded-lg border border-sky-500/30 bg-sky-500/10 px-2.5 py-1 font-mono text-[11px] text-sky-300">
                  <ShieldCheck className="h-3.5 w-3.5" /> Institutional SSO
                </div>
                <h2 className="font-display text-2xl text-slate-100">
                  Sign in with Microsoft Entra ID
                </h2>
                <p className="mt-2 text-xs leading-relaxed text-slate-400">
                  Full persistent multi-workspace library, detached background agentic synthesis
                  workers, and AES-256-GCM encrypted Cloud Key Vault.
                </p>
              </div>

              <button
                type="button"
                onClick={() => void handleEntraSignIn()}
                disabled={signingInEntra}
                className="mt-6 inline-flex w-full items-center justify-center gap-2 rounded-xl bg-emerald-500 px-4 py-3 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:opacity-60"
              >
                {signingInEntra ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <UserCheck className="h-4 w-4" />
                )}
                {config?.identity_provider === "entra_id"
                  ? "Sign in with Microsoft Entra ID"
                  : "Continue as Local Researcher"}
              </button>
            </div>

            {/* Path 2: Instant Browser-Only BYOK Mode */}
            <div className="flex flex-col justify-between rounded-2xl border border-emerald-500/30 bg-slate-900/70 p-6 shadow-xl">
              <div>
                <div className="mb-3 inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 font-mono text-[11px] text-emerald-300">
                  <KeyRound className="h-3.5 w-3.5" /> Zero Account · Browser-Only BYOK
                </div>
                <h2 className="font-display text-2xl text-slate-100">
                  Instant Browser-Only BYOK Mode
                </h2>
                <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
                  Paste a free Gemini AI Studio or Groq API key to enter the Studio immediately.
                  Your key stays in browser <code className="font-mono">localStorage</code> and
                  never touches our database.
                </p>

                <form onSubmit={handleVisitorBYOKSubmit} className="mt-4 space-y-3">
                  <select
                    aria-label="Select BYOK Provider"
                    value={gateProvider}
                    onChange={(e) => setGateProvider(e.target.value as BYOKProvider)}
                    className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2.5 text-xs text-slate-100 focus:border-emerald-400 focus:outline-none"
                  >
                    <option value="gemini">Google Gemini (Free AI Studio Key)</option>
                    <option value="groq">Groq LPU (Free Developer Key)</option>
                    <option value="github_models">GitHub Models (Free GPT-4o / Vision PAT)</option>
                    <option value="mistral">Mistral La Plateforme (Free Pixtral + OCR)</option>
                    <option value="cerebras">Cerebras (Free Wafer-Scale Key)</option>
                    <option value="sambanova">SambaNova Cloud (Free Tier)</option>
                    <option value="voyage">Voyage AI (200M Free Trial Tokens)</option>
                    <option value="jina">Jina AI (10M Free Trial Tokens)</option>
                    <option value="cohere">Cohere (Free Rerank v3.5)</option>
                    <option value="openrouter">OpenRouter (:free Pool)</option>
                    <option value="openai">OpenAI</option>
                  </select>

                  <input
                    type="password"
                    value={gateApiKey}
                    onChange={(e) => setGateApiKey(e.target.value)}
                    placeholder={
                      gateProvider === "gemini"
                        ? "Paste AIza... Gemini key"
                        : gateProvider === "groq"
                          ? "Paste gsk_... Groq key"
                          : "Paste provider API key..."
                    }
                    aria-label="Visitor BYOK API Key"
                    className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 font-mono text-xs text-slate-100 placeholder-slate-500 focus:border-emerald-400 focus:outline-none"
                  />

                  <button
                    type="submit"
                    disabled={verifyingGateKey || !gateApiKey.trim()}
                    className="inline-flex w-full items-center justify-center gap-2 rounded-xl border border-emerald-400/60 bg-emerald-500/15 px-4 py-2.5 text-sm font-semibold text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-50"
                  >
                    {verifyingGateKey ? (
                      <Loader2 className="h-4 w-4 animate-spin" />
                    ) : (
                      <Sparkles className="h-4 w-4" />
                    )}
                    Enter Live Studio with BYOK
                  </button>
                </form>
              </div>
            </div>
          </div>
        </div>
      </div>
    );
  }

  // Sidebar Content shared between Desktop & Mobile Drawer
  const renderSidebarContent = () => (
    <div className="flex h-full flex-col justify-between p-4">
      <div className="space-y-5 overflow-y-auto">
        {/* Brand */}
        <div className="flex items-center justify-between px-1">
          <Link to="/" className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-emerald-500/40 bg-emerald-500/15 font-mono text-xs font-bold text-emerald-300">
              SQ
            </div>
            <div>
              <div className="font-display text-lg leading-none text-slate-100">
                SYNQRA Scholar
              </div>
              <div className="mt-0.5 font-mono text-[10px] text-emerald-400">
                Researcher Studio
              </div>
            </div>
          </Link>
          <button
            type="button"
            onClick={() => setMobileDrawerOpen(false)}
            aria-label="Close navigation drawer"
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 lg:hidden"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Workspaces Selector & List */}
        <div>
          <div className="mb-2 flex items-center justify-between px-1">
            <span className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
              Research Workspaces
            </span>
            <button
              type="button"
              onClick={() => setShowCreateModal(true)}
              aria-label="Create new workspace"
              className="inline-flex items-center gap-1 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] text-emerald-300 hover:bg-emerald-500/20"
            >
              <Plus className="h-3 w-3" /> New
            </button>
          </div>

          {workspacesLoading ? (
            <div className="space-y-1.5">
              {[1, 2].map((n) => (
                <div
                  key={n}
                  className="h-10 animate-pulse rounded-xl border border-slate-800 bg-slate-900/60"
                />
              ))}
            </div>
          ) : workspaces.length === 0 ? (
            <button
              type="button"
              onClick={() => void handleCreateFirstWorkspace()}
              disabled={creatingWs}
              className="flex w-full items-center justify-center gap-1.5 rounded-xl border border-dashed border-emerald-500/40 bg-emerald-500/10 px-3 py-3 text-xs font-medium text-emerald-300 hover:bg-emerald-500/20"
            >
              {creatingWs ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Plus className="h-3.5 w-3.5" />
              )}
              Create First Workspace
            </button>
          ) : (
            <div className="max-h-56 space-y-1 overflow-y-auto pr-0.5">
              {workspaces.map((ws) => {
                const selected = ws.workspace_id === activeWorkspaceId;
                return (
                  <div
                    key={ws.workspace_id}
                    className={`group flex items-center justify-between gap-1 rounded-xl border px-2.5 py-2 transition ${
                      selected
                        ? "border-emerald-500/40 bg-emerald-500/15 text-slate-100"
                        : "border-transparent text-slate-400 hover:border-slate-800 hover:bg-slate-900/70 hover:text-slate-200"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => {
                        setActiveWorkspaceId(ws.workspace_id);
                        setMobileDrawerOpen(false);
                      }}
                      className="flex min-w-0 flex-1 items-center gap-2 text-left"
                    >
                      <FolderKanban
                        className={`h-3.5 w-3.5 shrink-0 ${
                          selected ? "text-emerald-400" : "text-slate-500"
                        }`}
                      />
                      <span className="truncate text-xs font-medium">{ws.title}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => setConfirmDeleteWs(ws)}
                      aria-label={`Delete workspace ${ws.title}`}
                      className="rounded p-1 text-slate-500 opacity-0 transition hover:bg-rose-950/60 hover:text-rose-300 group-hover:opacity-100"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Workspace Studio Modules */}
        <div>
          <div className="mb-2 px-1 font-mono text-[10px] uppercase tracking-wider text-slate-400">
            Studio Modules
          </div>
          <nav className="space-y-1" aria-label="Studio workspace navigation">
            <button
              type="button"
              onClick={() => switchTab("library")}
              className={`flex w-full items-center justify-between rounded-xl px-3 py-2.5 text-xs font-medium transition ${
                activeTab === "library"
                  ? "border border-emerald-500/40 bg-slate-900 text-emerald-300"
                  : "text-slate-300 hover:bg-slate-900/70 hover:text-white"
              }`}
            >
              <span className="flex items-center gap-2.5">
                <BookOpen className="h-4 w-4" />
                Sources &amp; Discovery
              </span>
              <span className="rounded bg-slate-950 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                {sources.length}
              </span>
            </button>

            <button
              type="button"
              onClick={() => switchTab("chat")}
              className={`flex w-full items-center justify-between rounded-xl px-3 py-2.5 text-xs font-medium transition ${
                activeTab === "chat"
                  ? "border border-emerald-500/40 bg-slate-900 text-emerald-300"
                  : "text-slate-300 hover:bg-slate-900/70 hover:text-white"
              }`}
            >
              <span className="flex items-center gap-2.5">
                <MessageSquare className="h-4 w-4" />
                Cited Chat
              </span>
            </button>

            <button
              type="button"
              onClick={() => switchTab("research")}
              className={`flex w-full items-center justify-between rounded-xl px-3 py-2.5 text-xs font-medium transition ${
                activeTab === "research"
                  ? "border border-emerald-500/40 bg-slate-900 text-emerald-300"
                  : "text-slate-300 hover:bg-slate-900/70 hover:text-white"
              }`}
            >
              <span className="flex items-center gap-2.5">
                <Sparkles className="h-4 w-4" />
                Agentic Research &amp; Drafts
              </span>
            </button>

            <button
              type="button"
              onClick={() => switchTab("byok")}
              className={`flex w-full items-center justify-between gap-2 rounded-xl px-3 py-2.5 text-xs font-medium transition ${
                activeTab === "byok"
                  ? "border border-emerald-500/40 bg-slate-900 text-emerald-300"
                  : "text-slate-300 hover:bg-slate-900/70 hover:text-white"
              }`}
            >
              <span className="flex items-center gap-2.5">
                <KeyRound className="h-4 w-4" />
                AI Keys &amp; Orchestrator
              </span>
              <span
                className={`rounded px-1.5 py-0.5 font-mono text-[9px] ${
                  browserKeyPresent || vaultKeyCount > 0
                    ? "bg-emerald-500/20 text-emerald-300"
                    : "bg-slate-800 text-slate-400"
                }`}
              >
                {byokBadgeLabel}
              </span>
            </button>
          </nav>
        </div>
      </div>

      {/* Bottom Links + User Identity Pill */}
      <div className="space-y-3 border-t border-slate-800/90 pt-3">
        <div className="grid grid-cols-2 gap-1.5">
          <Link
            to="/"
            className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-[11px] text-slate-300 hover:border-slate-700 hover:text-white"
          >
            <Home className="h-3 w-3" /> Website
          </Link>
          <Link
            to="/demo"
            className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-[11px] text-slate-300 hover:border-slate-700 hover:text-white"
          >
            <Compass className="h-3 w-3" /> Showcase
          </Link>
        </div>

        <div className="flex items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/90 px-3 py-2.5">
          <div className="min-w-0">
            <div className="truncate text-xs font-medium text-slate-100">{user.name}</div>
            <div className="truncate font-mono text-[10px] text-emerald-400">{user.email}</div>
          </div>
          <button
            type="button"
            onClick={() => void signOut()}
            aria-label="Sign out"
            title="Sign out"
            className="rounded-lg border border-slate-800 bg-slate-900 p-1.5 text-slate-400 transition hover:border-rose-500/40 hover:text-rose-300"
          >
            <LogOut className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-slate-950 text-slate-100">
      {/* Desktop Sidebar */}
      <aside className="hidden w-72 shrink-0 border-r border-slate-800 bg-slate-900/50 lg:block">
        <div className="sticky top-0 h-screen">{renderSidebarContent()}</div>
      </aside>

      {/* Mobile Drawer */}
      {mobileDrawerOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden" role="dialog" aria-modal="true">
          <div
            className="fixed inset-0 bg-slate-950/80 backdrop-blur-xs"
            onClick={() => setMobileDrawerOpen(false)}
          />
          <div className="relative z-10 w-72 border-r border-slate-800 bg-slate-950">
            {renderSidebarContent()}
          </div>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top Studio Bar */}
        <header className="sticky top-0 z-30 flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-slate-950/90 px-5 py-3.5 backdrop-blur-md">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileDrawerOpen(true)}
              aria-label="Open Studio sidebar"
              className="rounded-lg border border-slate-800 bg-slate-900 p-2 text-slate-300 lg:hidden"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="font-display text-2xl leading-none text-slate-100">
                  {activeTab === "byok"
                    ? "Dual-Mode BYOK Key Vault & Orchestrator"
                    : activeWorkspace?.title || "Researcher Studio"}
                </h1>
                {activeWorkspace && activeTab !== "byok" && (
                  <span className="hidden rounded-full border border-slate-800 bg-slate-900 px-2.5 py-0.5 font-mono text-[10px] text-slate-400 sm:inline-block">
                    {sources.length} {sources.length === 1 ? "source" : "sources"}
                  </span>
                )}
              </div>
              {activeWorkspace?.description && activeTab !== "byok" && (
                <p className="mt-1 line-clamp-1 text-xs text-slate-400">
                  {activeWorkspace.description}
                </p>
              )}
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => switchTab("byok")}
              className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 font-mono text-[11px] text-emerald-300 transition hover:bg-emerald-500/20"
            >
              <KeyRound className="h-3 w-3" />
              {byokBadgeLabel}
            </button>
          </div>
        </header>

        {/* Body */}
        <main className="mx-auto w-full max-w-7xl flex-1 p-5 sm:p-6">
          {shellError && (
            <div className="mb-5 flex items-center justify-between rounded-xl border border-rose-500/30 bg-rose-950/40 px-4 py-3 text-xs text-rose-200">
              <div className="flex items-center gap-2">
                <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
                <span>{shellError}</span>
              </div>
              <button
                type="button"
                onClick={() => setShellError(null)}
                aria-label="Dismiss studio error"
                className="text-rose-300 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          )}

          {activeTab === "byok" ? (
            <BYOKSettingsView
              userMode={user.mode}
              onVaultChanged={() => void refreshKeyBadge()}
            />
          ) : !activeWorkspace ? (
            <div className="mx-auto my-16 max-w-lg rounded-2xl border border-slate-800 bg-slate-900/70 p-8 text-center shadow-xl">
              <FolderKanban className="mx-auto mb-3 h-10 w-10 text-emerald-400" />
              <h2 className="font-display text-3xl text-slate-100">
                Create Your First Research Workspace
              </h2>
              <p className="mt-2 text-xs leading-relaxed text-slate-400">
                Each workspace isolates uploaded PDFs, 5-provider scholarly discovery records,
                cited multi-turn chat threads, and bounded agentic manuscript drafts.
              </p>
              <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
                <button
                  type="button"
                  onClick={() => void handleCreateFirstWorkspace()}
                  disabled={creatingWs}
                  className="inline-flex items-center gap-2 rounded-xl bg-emerald-500 px-5 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:opacity-60"
                >
                  {creatingWs ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <Plus className="h-4 w-4" />
                  )}
                  Create First Workspace
                </button>
                <button
                  type="button"
                  onClick={() => setShowCreateModal(true)}
                  className="rounded-xl border border-slate-700 bg-slate-950 px-4 py-2.5 text-xs font-medium text-slate-300 hover:border-slate-600 hover:text-white"
                >
                  Custom Title &amp; Scope...
                </button>
              </div>
            </div>
          ) : activeTab === "library" ? (
            <WorkspaceLibraryView
              workspace={activeWorkspace}
              sources={sources}
              sourcesLoading={sourcesLoading}
              onRefreshSources={refreshSources}
            />
          ) : activeTab === "chat" ? (
            <WorkspaceChatView workspace={activeWorkspace} sources={sources} />
          ) : (
            <WorkspaceResearchView
              workspace={activeWorkspace}
              sources={sources}
              onRefreshSources={refreshSources}
            />
          )}
        </main>
      </div>

      {/* Create Workspace Modal */}
      {showCreateModal && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-xs"
          role="dialog"
          aria-modal="true"
          aria-labelledby="create-workspace-title"
          onClick={(e) => {
            if (e.target === e.currentTarget) setShowCreateModal(false);
          }}
        >
          <div className="w-full max-w-md rounded-2xl border border-slate-800 bg-slate-900 p-6 shadow-2xl">
            <div className="mb-4 flex items-center justify-between">
              <h3 id="create-workspace-title" className="font-display text-2xl text-slate-100">
                New Research Workspace
              </h3>
              <button
                type="button"
                onClick={() => setShowCreateModal(false)}
                aria-label="Close modal"
                className="rounded-lg p-1 text-slate-400 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <form onSubmit={handleCreateWorkspaceSubmit} className="space-y-4">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  Workspace Title
                </label>
                <input
                  type="text"
                  required
                  value={newWsTitle}
                  onChange={(e) => setNewWsTitle(e.target.value)}
                  placeholder="e.g. Multimodal Clinical RAG Systematic Review"
                  className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:border-emerald-400 focus:outline-none"
                />
              </div>

              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  Scope / Description (optional)
                </label>
                <textarea
                  rows={3}
                  value={newWsDescription}
                  onChange={(e) => setNewWsDescription(e.target.value)}
                  placeholder="Research scope, inclusion criteria, or target venue..."
                  className="w-full rounded-xl border border-slate-700 bg-slate-950 p-3 text-xs text-slate-200 placeholder-slate-500 focus:border-emerald-400 focus:outline-none"
                />
              </div>

              <div className="flex items-center justify-end gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => setShowCreateModal(false)}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-3.5 py-2 text-xs text-slate-300 hover:bg-slate-800"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={creatingWs || !newWsTitle.trim()}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-50"
                >
                  {creatingWs ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Plus className="h-3.5 w-3.5" />
                  )}
                  Create Workspace
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Delete Workspace Inline Confirmation Modal */}
      {confirmDeleteWs && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-xs"
          role="dialog"
          aria-modal="true"
          aria-labelledby="delete-workspace-title"
        >
          <div className="w-full max-w-md rounded-2xl border border-slate-800 bg-slate-900 p-6 shadow-2xl">
            <h3 id="delete-workspace-title" className="font-display text-2xl text-slate-100">
              Delete Workspace?
            </h3>
            <p className="mt-2 text-xs leading-relaxed text-slate-400">
              Permanently delete{" "}
              <span className="font-semibold text-slate-200">“{confirmDeleteWs.title}”</span> and
              all associated sources, chat threads, research runs, and drafts? This cannot be
              undone.
            </p>
            <div className="mt-5 flex items-center justify-end gap-2.5">
              <button
                type="button"
                onClick={() => setConfirmDeleteWs(null)}
                disabled={deletingWs}
                className="rounded-lg border border-slate-700 bg-slate-950 px-3.5 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => void handleConfirmDeleteWorkspace()}
                disabled={deletingWs}
                className="inline-flex items-center gap-1.5 rounded-lg bg-rose-500 px-4 py-2 text-xs font-semibold text-white hover:bg-rose-400 disabled:opacity-60"
              >
                {deletingWs ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Trash2 className="h-3.5 w-3.5" />
                )}
                Delete Workspace
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
