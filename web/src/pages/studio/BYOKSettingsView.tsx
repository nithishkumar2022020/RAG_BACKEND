import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  Cloud,
  Cpu,
  HardDrive,
  KeyRound,
  Loader2,
  Lock,
  Plus,
  RefreshCw,
  ShieldCheck,
  Trash2,
  Zap,
} from "lucide-react";
import { api, loadBrowserBYOK, saveBrowserBYOK } from "../../lib/api";
import type {
  BrowserBYOKStore,
  BYOKProvider,
  OrchestratorHealthSnapshot,
  VaultBYOKKey,
} from "../../types";

export interface BYOKSettingsViewProps {
  userMode: "entra_id" | "local_dev" | "visitor_byok";
  onVaultChanged?: () => void;
}

const PROVIDERS: { id: BYOKProvider; name: string; defaultModel: string; hint: string }[] = [
  {
    id: "gemini",
    name: "Google Gemini (Free Tier)",
    defaultModel: "gemini-2.5-flash",
    hint: "Paste AIza... Gemini key",
  },
  {
    id: "groq",
    name: "Groq LPU (Free Tier)",
    defaultModel: "llama-3.3-70b-versatile",
    hint: "Paste gsk_... Groq key",
  },
  {
    id: "github_models",
    name: "GitHub Models (Free Tier)",
    defaultModel: "gpt-4o",
    hint: "Paste ghp_... GitHub PAT",
  },
  {
    id: "mistral",
    name: "Mistral La Plateforme (Free)",
    defaultModel: "mistral-small-latest",
    hint: "Paste Mistral API key",
  },
  {
    id: "cerebras",
    name: "Cerebras (Free Tier)",
    defaultModel: "llama-3.3-70b",
    hint: "Paste csk-... Cerebras key",
  },
  {
    id: "sambanova",
    name: "SambaNova Cloud (Free Tier)",
    defaultModel: "Meta-Llama-3.3-70B-Instruct",
    hint: "Paste SambaNova API key",
  },
  {
    id: "voyage",
    name: "Voyage AI (200M Free Tokens)",
    defaultModel: "rerank-2-lite",
    hint: "Paste pa-... Voyage key",
  },
  {
    id: "jina",
    name: "Jina AI (10M Free Tokens)",
    defaultModel: "jina-reranker-v2-base-multilingual",
    hint: "Paste jina_... API key",
  },
  {
    id: "cohere",
    name: "Cohere (1,000 Free Reranks/mo)",
    defaultModel: "rerank-v3.5",
    hint: "Paste Cohere API key",
  },
  {
    id: "openrouter",
    name: "OpenRouter (:free Gateway)",
    defaultModel: "meta-llama/llama-3.3-70b-instruct:free",
    hint: "Paste sk-or-... key",
  },
  {
    id: "cloudflare_ai",
    name: "Cloudflare Workers AI (Free)",
    defaultModel: "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
    hint: "10,000 free neurons/day · LLM + BGE Embeddings + Rerank",
  },
  {
    id: "openai",
    name: "OpenAI",
    defaultModel: "gpt-4o-mini",
    hint: "sk-... · GPT-4o / GPT-4o-mini Vision",
  },
];

interface KeyVerifyResult {
  valid: boolean;
  latency_ms: number;
  model: string;
  error?: string | null;
}

function maskRawKey(raw: string): string {
  const clean = raw.trim();
  if (clean.length <= 10) return "••••••••";
  return `${clean.slice(0, 6)}••••••${clean.slice(-4)}`;
}

export default function BYOKSettingsView({ userMode, onVaultChanged }: BYOKSettingsViewProps) {
  // Mode 1: Browser-Only Session Keys (localStorage)
  const [browserStore, setBrowserStore] = useState<BrowserBYOKStore>(() => loadBrowserBYOK());
  const [browserProvider, setBrowserProvider] = useState<BYOKProvider>("gemini");
  const [browserKeyInput, setBrowserKeyInput] = useState("");
  const [verifyingTag, setVerifyingTag] = useState<string | null>(null);
  const [verifyResults, setVerifyResults] = useState<Record<string, KeyVerifyResult>>({});

  // Mode 2: AES-256-GCM Cloud Account Vault
  const canUseCloudVault = userMode !== "visitor_byok";
  const [vaultKeys, setVaultKeys] = useState<VaultBYOKKey[]>([]);
  const [vaultStrict, setVaultStrict] = useState(false);
  const [vaultPreferred, setVaultPreferred] = useState<BYOKProvider | "">("");
  const [vaultLoading, setVaultLoading] = useState(false);
  const [vaultProvider, setVaultProvider] = useState<BYOKProvider>("gemini");
  const [vaultKeyInput, setVaultKeyInput] = useState("");
  const [vaultLabelInput, setVaultLabelInput] = useState("");
  const [vaultModelInput, setVaultModelInput] = useState("");
  const [savingVault, setSavingVault] = useState(false);
  const [deletingVaultId, setDeletingVaultId] = useState<string | null>(null);

  // Live Multi-Key Orchestrator Telemetry
  const [health, setHealth] = useState<OrchestratorHealthSnapshot | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);

  const [feedback, setFeedback] = useState<{ kind: "success" | "error"; text: string } | null>(
    null,
  );

  const refreshOrchestrator = useCallback(async () => {
    setHealthLoading(true);
    try {
      const snap = await api.getOrchestratorHealth();
      setHealth(snap);
    } catch {
      try {
        const pubSnap = await api.getPublicOrchestratorHealth();
        setHealth(pubSnap);
      } catch {
        // leave null
      }
    } finally {
      setHealthLoading(false);
    }
  }, []);

  const refreshVault = useCallback(async () => {
    if (!canUseCloudVault) return;
    setVaultLoading(true);
    try {
      const [keys, settings] = await Promise.all([api.listVaultKeys(), api.getBYOKSettings()]);
      setVaultKeys(keys);
      setVaultStrict(Boolean(settings.strict_byok));
      setVaultPreferred(settings.preferred_provider || "");
    } catch {
      // ignore if vault unconfigured
    } finally {
      setVaultLoading(false);
    }
  }, [canUseCloudVault]);

  useEffect(() => {
    void refreshOrchestrator();
    void refreshVault();
  }, [refreshOrchestrator, refreshVault]);

  // Browser-Only Actions
  const handleAddBrowserKey = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = browserKeyInput.trim();
    if (!cleaned) return;
    const existing = browserStore.keys[browserProvider] || [];
    if (existing.includes(cleaned)) {
      setFeedback({ kind: "error", text: "That key is already active in your browser store." });
      return;
    }
    const next: BrowserBYOKStore = {
      ...browserStore,
      keys: {
        ...browserStore.keys,
        [browserProvider]: [...existing, cleaned],
      },
    };
    saveBrowserBYOK(next);
    setBrowserStore(next);
    setBrowserKeyInput("");
    onVaultChanged?.();
    setFeedback({
      kind: "success",
      text: `Saved ${browserProvider.toUpperCase()} key in browser localStorage (never persisted to server DB).`,
    });
  };

  const handleRemoveBrowserKey = (provider: BYOKProvider, idx: number) => {
    const list = [...(browserStore.keys[provider] || [])];
    list.splice(idx, 1);
    const nextKeys = { ...browserStore.keys };
    if (list.length > 0) nextKeys[provider] = list;
    else delete nextKeys[provider];
    const next: BrowserBYOKStore = { ...browserStore, keys: nextKeys };
    saveBrowserBYOK(next);
    setBrowserStore(next);
    onVaultChanged?.();
  };

  const handleToggleBrowserStrict = (strict: boolean) => {
    const next: BrowserBYOKStore = { ...browserStore, strict_byok: strict };
    saveBrowserBYOK(next);
    setBrowserStore(next);
    onVaultChanged?.();
  };

  const handleVerifyKey = async (tag: string, provider: BYOKProvider, rawKey: string) => {
    if (!rawKey.trim()) return;
    setVerifyingTag(tag);
    try {
      const res = await api.verifyKey(provider, rawKey.trim());
      setVerifyResults((prev) => ({
        ...prev,
        [tag]: {
          valid: res.valid,
          latency_ms: res.latency_ms,
          model: res.model,
          error: res.error,
        },
      }));
    } catch (err) {
      setVerifyResults((prev) => ({
        ...prev,
        [tag]: {
          valid: false,
          latency_ms: 0,
          model: provider,
          error: err instanceof Error ? err.message : "Verification request failed",
        },
      }));
    } finally {
      setVerifyingTag(null);
    }
  };

  // Cloud Account Vault Actions
  const handleSaveVaultKey = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = vaultKeyInput.trim();
    if (!cleaned) return;
    setSavingVault(true);
    setFeedback(null);
    try {
      const created = await api.saveVaultKey({
        provider: vaultProvider,
        api_key: cleaned,
        label: vaultLabelInput.trim() || undefined,
        default_model: vaultModelInput.trim() || undefined,
      });
      setVaultKeys((prev) => [created, ...prev]);
      setVaultKeyInput("");
      setVaultLabelInput("");
      setVaultModelInput("");
      onVaultChanged?.();
      setFeedback({
        kind: "success",
        text: `Encrypted & stored ${vaultProvider.toUpperCase()} key (${created.masked_key}) in AES-256-GCM Cloud Vault.`,
      });
    } catch (err) {
      setFeedback({
        kind: "error",
        text: err instanceof Error ? err.message : "Failed to save encrypted vault key.",
      });
    } finally {
      setSavingVault(false);
    }
  };

  const handleDeleteVaultKey = async (keyId: string) => {
    setDeletingVaultId(keyId);
    setFeedback(null);
    try {
      await api.deleteVaultKey(keyId);
      setVaultKeys((prev) => prev.filter((k) => k.key_id !== keyId));
      onVaultChanged?.();
    } catch (err) {
      setFeedback({
        kind: "error",
        text: err instanceof Error ? err.message : "Could not delete vault key.",
      });
    } finally {
      setDeletingVaultId(null);
    }
  };

  const handleUpdateCloudSettings = async (
    nextStrict: boolean,
    nextPreferred: BYOKProvider | "",
  ) => {
    setVaultStrict(nextStrict);
    setVaultPreferred(nextPreferred);
    try {
      await api.updateBYOKSettings(nextStrict, nextPreferred || null);
      setFeedback({
        kind: "success",
        text: "Updated server-side BYOK routing policy for background research workers.",
      });
    } catch (err) {
      setFeedback({
        kind: "error",
        text: err instanceof Error ? err.message : "Could not update cloud BYOK settings.",
      });
    }
  };

  const slotStatusStyle = (status: string) => {
    switch (status) {
      case "healthy":
        return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
      case "warming":
        return "border-sky-500/40 bg-sky-500/15 text-sky-300";
      case "near_limit":
        return "border-amber-500/40 bg-amber-500/15 text-amber-300";
      default:
        return "border-rose-500/40 bg-rose-500/15 text-rose-300";
    }
  };

  return (
    <div className="space-y-6">
      {feedback && (
        <div
          className={`flex items-center justify-between rounded-xl border px-4 py-3 text-xs ${
            feedback.kind === "success"
              ? "border-emerald-500/30 bg-emerald-950/40 text-emerald-200"
              : "border-rose-500/30 bg-rose-950/40 text-rose-200"
          }`}
        >
          <div className="flex items-center gap-2">
            {feedback.kind === "success" ? (
              <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
            ) : (
              <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
            )}
            <span>{feedback.text}</span>
          </div>
          <button
            type="button"
            onClick={() => setFeedback(null)}
            className="font-mono text-[11px] opacity-75 hover:opacity-100"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Dual-Mode BYOK Grid */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        {/* Mode 1: Browser-Only Session Keys */}
        <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
          <div className="mb-4 flex items-start justify-between gap-3">
            <div>
              <div className="flex items-center gap-1.5 font-mono text-[11px] uppercase tracking-wider text-emerald-400">
                <HardDrive className="h-3.5 w-3.5" /> Mode 1 · Browser-Only Session Keys
              </div>
              <h2 className="mt-0.5 font-display text-2xl text-slate-100">
                Zero-Persistence Local Key Store
              </h2>
              <p className="mt-1 text-xs text-slate-400">
                Stored strictly in your browser&apos;s <code className="font-mono">localStorage</code>{" "}
                and forwarded per-request via <code className="font-mono">X-SYNQRA-BYOK</code>. Never
                written to any server database.
              </p>
            </div>
            <span className="shrink-0 whitespace-nowrap rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 font-mono text-[10px] text-emerald-300">
              Client-Only
            </span>
          </div>

          <form onSubmit={handleAddBrowserKey} className="space-y-3">
            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-12">
              <select
                aria-label="Browser BYOK Provider"
                value={browserProvider}
                onChange={(e) => setBrowserProvider(e.target.value as BYOKProvider)}
                className="sm:col-span-4 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2.5 text-xs font-medium text-slate-100 focus:border-emerald-400 focus:outline-none"
              >
                {PROVIDERS.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>

              <input
                type="password"
                value={browserKeyInput}
                onChange={(e) => setBrowserKeyInput(e.target.value)}
                placeholder={
                  PROVIDERS.find((p) => p.id === browserProvider)?.hint || "Paste API key..."
                }
                aria-label="Browser API key input"
                className="sm:col-span-8 rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 font-mono text-xs text-slate-100 placeholder-slate-500 focus:border-emerald-400 focus:outline-none"
              />
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2">
              <button
                type="button"
                disabled={!browserKeyInput.trim() || verifyingTag === "draft-browser"}
                onClick={() =>
                  void handleVerifyKey("draft-browser", browserProvider, browserKeyInput)
                }
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs font-medium text-slate-200 transition hover:border-emerald-400/60 disabled:opacity-50"
              >
                {verifyingTag === "draft-browser" ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-emerald-400" />
                ) : (
                  <Zap className="h-3.5 w-3.5 text-emerald-400" />
                )}
                Test Key
              </button>

              <button
                type="submit"
                disabled={!browserKeyInput.trim()}
                className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:opacity-50"
              >
                <Plus className="h-3.5 w-3.5" />
                Add Browser Key
              </button>
            </div>

            {verifyResults["draft-browser"] && (
              <div
                className={`flex items-center justify-between rounded-lg border px-3 py-2 font-mono text-[11px] ${
                  verifyResults["draft-browser"].valid
                    ? "border-emerald-500/30 bg-emerald-950/40 text-emerald-300"
                    : "border-rose-500/30 bg-rose-950/40 text-rose-300"
                }`}
              >
                <span>
                  {verifyResults["draft-browser"].valid
                    ? `VALID · ${verifyResults["draft-browser"].model}`
                    : `INVALID · ${verifyResults["draft-browser"].error || "Auth rejected"}`}
                </span>
                {verifyResults["draft-browser"].latency_ms > 0 && (
                  <span>{Math.round(verifyResults["draft-browser"].latency_ms)} ms</span>
                )}
              </div>
            )}
          </form>

          {/* Strict BYOK Toggle */}
          <label className="mt-4 flex cursor-pointer items-start gap-3 rounded-xl border border-slate-800 bg-slate-950/60 p-3">
            <input
              type="checkbox"
              checked={browserStore.strict_byok}
              onChange={(e) => handleToggleBrowserStrict(e.target.checked)}
              className="mt-0.5 h-4 w-4 rounded border-slate-700 bg-slate-900 text-emerald-500"
            />
            <div className="text-xs">
              <div className="font-medium text-slate-200">
                Strict BYOK Only (never fall back to platform free pool)
              </div>
              <p className="mt-0.5 text-slate-400">
                Guarantees requests only execute through your supplied keys or fail closed.
              </p>
            </div>
          </label>

          {/* Active Browser Keys List */}
          <div className="mt-4 space-y-2">
            <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
              Active Browser Keys
            </div>
            {Object.entries(browserStore.keys).every(([, arr]) => !arr || arr.length === 0) ? (
              <div className="rounded-xl border border-dashed border-slate-800 bg-slate-950/40 p-4 text-center text-xs text-slate-500">
                No browser keys stored. Requests use your Cloud Vault or the platform&apos;s
                multi-key free pool.
              </div>
            ) : (
              PROVIDERS.map((prov) => {
                const list = browserStore.keys[prov.id] || [];
                return list.map((rawKey, idx) => {
                  const tag = `browser-${prov.id}-${idx}`;
                  const vRes = verifyResults[tag];
                  return (
                    <div
                      key={tag}
                      className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/80 px-3.5 py-2.5"
                    >
                      <div className="flex items-center gap-2">
                        <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] uppercase text-emerald-300">
                          {prov.id}
                        </span>
                        <span className="font-mono text-xs text-slate-200">
                          {maskRawKey(rawKey)}
                        </span>
                        {vRes && (
                          <span
                            className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                              vRes.valid
                                ? "bg-emerald-500/20 text-emerald-300"
                                : "bg-rose-500/20 text-rose-300"
                            }`}
                          >
                            {vRes.valid
                              ? `Valid · ${Math.round(vRes.latency_ms)}ms`
                              : "Invalid"}
                          </span>
                        )}
                      </div>

                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => void handleVerifyKey(tag, prov.id, rawKey)}
                          disabled={verifyingTag === tag}
                          className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1 font-mono text-[11px] text-slate-300 hover:border-emerald-500/40 hover:text-emerald-300"
                        >
                          {verifyingTag === tag ? "Testing..." : "Test Key"}
                        </button>
                        <button
                          type="button"
                          onClick={() => handleRemoveBrowserKey(prov.id, idx)}
                          aria-label={`Remove ${prov.name} browser key`}
                          className="rounded-lg border border-slate-800 bg-slate-900 p-1.5 text-slate-400 hover:border-rose-500/40 hover:text-rose-300"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  );
                });
              })
            )}
          </div>
        </section>

        {/* Mode 2: AES-256-GCM Encrypted Cloud Account Vault */}
        <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
          <div className="mb-4 flex items-start justify-between gap-3">
            <div>
              <div className="flex items-center gap-1.5 font-mono text-[11px] uppercase tracking-wider text-emerald-400">
                <Cloud className="h-3.5 w-3.5" /> Mode 2 · AES-256-GCM Cloud Account Vault
              </div>
              <h2 className="mt-0.5 font-display text-2xl text-slate-100">
                Encrypted Background Worker Vault
              </h2>
              <p className="mt-1 text-xs text-slate-400">
                Envelope-encrypted at rest so long-running Agentic Research Workers continue using
                your keys even if you close your laptop. Only masked prefixes are ever returned.
              </p>
            </div>
            <span className="inline-flex shrink-0 whitespace-nowrap items-center gap-1 rounded-full border border-sky-500/30 bg-sky-500/10 px-2.5 py-1 font-mono text-[10px] text-sky-300">
              <Lock className="h-3 w-3 shrink-0" /> AES-256-GCM
            </span>
          </div>

          {!canUseCloudVault ? (
            <div className="rounded-xl border border-amber-500/30 bg-amber-950/25 p-5 text-xs text-amber-200">
              <div className="mb-1 flex items-center gap-1.5 font-semibold text-amber-300">
                <KeyRound className="h-4 w-4" /> Signed-In Account Required for Cloud Vault
              </div>
              <p className="leading-relaxed text-amber-200/90">
                You are currently in Browser-Only Guest BYOK mode. Mode 1 (on the left) is active
                for all interactive Cited Chat and foreground calls! Sign in with Microsoft Entra ID
                to persist encrypted keys for detached background jobs.
              </p>
            </div>
          ) : (
            <>
              <form onSubmit={handleSaveVaultKey} className="space-y-3">
                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-12">
                  <select
                    aria-label="Cloud Vault Provider"
                    value={vaultProvider}
                    onChange={(e) => setVaultProvider(e.target.value as BYOKProvider)}
                    className="sm:col-span-4 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2.5 text-xs font-medium text-slate-100 focus:border-emerald-400 focus:outline-none"
                  >
                    {PROVIDERS.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name}
                      </option>
                    ))}
                  </select>

                  <input
                    type="password"
                    value={vaultKeyInput}
                    onChange={(e) => setVaultKeyInput(e.target.value)}
                    placeholder="Paste API key to encrypt..."
                    aria-label="Cloud Vault API key input"
                    className="sm:col-span-8 rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 font-mono text-xs text-slate-100 placeholder-slate-500 focus:border-emerald-400 focus:outline-none"
                  />
                </div>

                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                  <input
                    type="text"
                    value={vaultLabelInput}
                    onChange={(e) => setVaultLabelInput(e.target.value)}
                    placeholder="Label (optional)"
                    aria-label="Vault key label"
                    className="rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-xs text-slate-200 placeholder-slate-500 focus:border-emerald-400 focus:outline-none"
                  />
                  <input
                    type="text"
                    value={vaultModelInput}
                    onChange={(e) => setVaultModelInput(e.target.value)}
                    placeholder="Model (optional)"
                    aria-label="Vault key default model"
                    className="rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 font-mono text-xs text-slate-200 placeholder-slate-500 focus:border-emerald-400 focus:outline-none"
                  />
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2">
                  <button
                    type="button"
                    disabled={!vaultKeyInput.trim() || verifyingTag === "draft-vault"}
                    onClick={() =>
                      void handleVerifyKey("draft-vault", vaultProvider, vaultKeyInput)
                    }
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs font-medium text-slate-200 hover:border-emerald-400/60 disabled:opacity-50"
                  >
                    {verifyingTag === "draft-vault" ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin text-emerald-400" />
                    ) : (
                      <Zap className="h-3.5 w-3.5 text-emerald-400" />
                    )}
                    Test Before Saving
                  </button>

                  <button
                    type="submit"
                    disabled={!vaultKeyInput.trim() || savingVault}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-50"
                  >
                    {savingVault ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <ShieldCheck className="h-3.5 w-3.5" />
                    )}
                    Encrypt & Save to Vault
                  </button>
                </div>

                {verifyResults["draft-vault"] && (
                  <div
                    className={`flex items-center justify-between rounded-lg border px-3 py-2 font-mono text-[11px] ${
                      verifyResults["draft-vault"].valid
                        ? "border-emerald-500/30 bg-emerald-950/40 text-emerald-300"
                        : "border-rose-500/30 bg-rose-950/40 text-rose-300"
                    }`}
                  >
                    <span>
                      {verifyResults["draft-vault"].valid
                        ? `VALID · ${verifyResults["draft-vault"].model}`
                        : `INVALID · ${verifyResults["draft-vault"].error || "Auth failed"}`}
                    </span>
                    {verifyResults["draft-vault"].latency_ms > 0 && (
                      <span>{Math.round(verifyResults["draft-vault"].latency_ms)} ms</span>
                    )}
                  </div>
                )}
              </form>

              {/* Server-Side Strict BYOK & Preferred Provider */}
              <div className="mt-4 flex flex-col gap-3 rounded-xl border border-slate-800 bg-slate-950/60 p-3 sm:flex-row sm:items-center sm:justify-between">
                <label className="flex cursor-pointer items-center gap-2.5 text-xs text-slate-200">
                  <input
                    type="checkbox"
                    checked={vaultStrict}
                    onChange={(e) =>
                      void handleUpdateCloudSettings(e.target.checked, vaultPreferred)
                    }
                    className="h-4 w-4 rounded border-slate-700 bg-slate-900 text-emerald-500"
                  />
                  <span>Server Strict BYOK (Workers never fall back to free pool)</span>
                </label>

                <select
                  aria-label="Preferred Vault Provider"
                  value={vaultPreferred}
                  onChange={(e) =>
                    void handleUpdateCloudSettings(
                      vaultStrict,
                      e.target.value as BYOKProvider | "",
                    )
                  }
                  className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 font-mono text-[11px] text-slate-200"
                >
                  <option value="">Auto-Balanced Provider</option>
                  {PROVIDERS.map((p) => (
                    <option key={p.id} value={p.id}>
                      Prefer {p.name}
                    </option>
                  ))}
                </select>
              </div>

              {/* Stored Vault Keys */}
              <div className="mt-4 space-y-2">
                <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                  Encrypted Account Vault Keys ({vaultKeys.length})
                </div>
                {vaultLoading ? (
                  <div className="py-4 text-center text-xs text-slate-400">
                    Loading encrypted vault metadata...
                  </div>
                ) : vaultKeys.length === 0 ? (
                  <div className="rounded-xl border border-dashed border-slate-800 bg-slate-950/40 p-4 text-center text-xs text-slate-500">
                    No keys in your Cloud Vault yet.
                  </div>
                ) : (
                  vaultKeys.map((vk) => (
                    <div
                      key={vk.key_id}
                      className="flex items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/80 px-3.5 py-2.5"
                    >
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="rounded border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 font-mono text-[10px] uppercase text-sky-300">
                            {vk.provider}
                          </span>
                          <span className="font-mono text-xs text-slate-200">{vk.masked_key}</span>
                          {vk.label && (
                            <span className="truncate text-xs text-slate-400">· {vk.label}</span>
                          )}
                        </div>
                        {vk.default_model && (
                          <div className="mt-0.5 font-mono text-[10px] text-slate-500">
                            Model: {vk.default_model}
                          </div>
                        )}
                      </div>

                      <button
                        type="button"
                        onClick={() => void handleDeleteVaultKey(vk.key_id)}
                        disabled={deletingVaultId === vk.key_id}
                        aria-label={`Delete vault key ${vk.masked_key}`}
                        className="rounded-lg border border-slate-800 bg-slate-900 p-1.5 text-slate-400 hover:border-rose-500/40 hover:text-rose-300"
                      >
                        {deletingVaultId === vk.key_id ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <Trash2 className="h-3.5 w-3.5" />
                        )}
                      </button>
                    </div>
                  ))
                )}
              </div>
            </>
          )}
        </section>
      </div>

      {/* Live Multi-Key Orchestrator Telemetry Grid */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-1.5 font-mono text-[11px] uppercase tracking-wider text-emerald-400">
              <Activity className="h-3.5 w-3.5" /> Live Multi-Key Orchestrator Pool
            </div>
            <h3 className="font-display text-2xl text-slate-100">
              Token-Bucket Headroom, EWMA Latency & Cooldown Telemetry
            </h3>
          </div>

          <button
            type="button"
            onClick={() => void refreshOrchestrator()}
            disabled={healthLoading}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-xs font-medium text-slate-200 transition hover:border-emerald-400/50 hover:text-white"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${healthLoading ? "animate-spin" : ""}`} />
            Refresh Telemetry
          </button>
        </div>

        {health && (
          <div className="mb-5 grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="rounded-xl border border-slate-800 bg-slate-950/75 p-3.5">
              <div className="font-mono text-[10px] uppercase text-slate-400">Healthy Slots</div>
              <div className="mt-1 font-mono text-2xl font-semibold text-emerald-400">
                {health.total_healthy_slots ?? health.healthy_slots} / {health.total_slots}
              </div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-950/75 p-3.5">
              <div className="font-mono text-[10px] uppercase text-slate-400">Active Providers</div>
              <div className="mt-1 truncate font-mono text-sm font-semibold text-slate-100">
                {health.active_providers?.length ? health.active_providers.join(", ") : " Standby "}
              </div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-950/75 p-3.5">
              <div className="font-mono text-[10px] uppercase text-slate-400">Total Routed Calls</div>
              <div className="mt-1 font-mono text-2xl font-semibold text-slate-100">
                {health.summary?.total_calls ?? 0}
              </div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-950/75 p-3.5">
              <div className="font-mono text-[10px] uppercase text-slate-400">
                429 Failovers / Cooldowns
              </div>
              <div className="mt-1 font-mono text-2xl font-semibold text-amber-300">
                {health.summary?.total_429s ?? 0} / {health.cooldown_slots ?? 0}
              </div>
            </div>
          </div>
        )}

        {healthLoading && !health ? (
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
            {[1, 2, 3].map((i) => (
              <div
                key={i}
                className="h-36 animate-pulse rounded-xl border border-slate-800 bg-slate-950/60"
              />
            ))}
          </div>
        ) : !health || health.slots.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-800 bg-slate-950/40 p-8 text-center text-xs text-slate-400">
            No platform pool slots configured on server. Add a Browser or Cloud Vault key above to
            route LLM synthesis immediately.
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2 xl:grid-cols-3">
            {health.slots.map((slot) => {
              const rpmPct =
                slot.rpm_limit > 0 ? Math.min(100, (slot.rpm_used / slot.rpm_limit) * 100) : 0;
              const tpmPct =
                slot.tpm_limit > 0 ? Math.min(100, (slot.tpm_used / slot.tpm_limit) * 100) : 0;
              const headroomPct = Math.max(0, Math.min(100, 100 - slot.utilization_pct));

              return (
                <div
                  key={slot.slot_id}
                  className="rounded-xl border border-slate-800 bg-slate-950/80 p-4"
                >
                  <div className="mb-2.5 flex items-start justify-between gap-2">
                    <div>
                      <div className="flex items-center gap-1.5">
                        <Cpu className="h-3.5 w-3.5 text-emerald-400" />
                        <span className="font-mono text-xs font-semibold uppercase text-slate-100">
                          {slot.provider}
                        </span>
                        <span className="rounded bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                          {slot.tier}
                        </span>
                      </div>
                      <div className="mt-0.5 font-mono text-[11px] text-slate-300">
                        {slot.model}
                      </div>
                    </div>

                    <span
                      className={`rounded-md border px-2 py-0.5 font-mono text-[10px] uppercase ${slotStatusStyle(
                        slot.status,
                      )}`}
                    >
                      {slot.status === "cooldown" && slot.cooldown_remaining_seconds > 0
                        ? `cooldown ${Math.ceil(slot.cooldown_remaining_seconds)}s`
                        : slot.status}
                    </span>
                  </div>

                  {/* RPM & TPM Bars */}
                  <div className="space-y-2 text-[11px]">
                    <div>
                      <div className="mb-0.5 flex justify-between font-mono text-[10px] text-slate-400">
                        <span>
                          RPM: {slot.rpm_used}/{slot.rpm_limit}
                        </span>
                        <span className="text-emerald-400">{headroomPct.toFixed(0)}% headroom</span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                        <div
                          className={`h-full transition-all ${
                            rpmPct > 85 ? "bg-amber-400" : "bg-emerald-400"
                          }`}
                          style={{ width: `${Math.max(4, rpmPct)}%` }}
                        />
                      </div>
                    </div>

                    <div>
                      <div className="mb-0.5 flex justify-between font-mono text-[10px] text-slate-400">
                        <span>
                          TPM: {slot.tpm_used.toLocaleString()}/{slot.tpm_limit.toLocaleString()}
                        </span>
                        <span>Key {slot.masked_key}</span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                        <div
                          className={`h-full transition-all ${
                            tpmPct > 85 ? "bg-amber-400" : "bg-sky-400"
                          }`}
                          style={{ width: `${Math.max(4, tpmPct)}%` }}
                        />
                      </div>
                    </div>
                  </div>

                  <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-2.5 font-mono text-[10px] text-slate-400">
                    <span>
                      EWMA:{" "}
                      <strong className="text-slate-200">
                        {slot.ewma_latency_ms > 0 ? `${Math.round(slot.ewma_latency_ms)} ms` : "—"}
                      </strong>
                    </span>
                    <span>Calls: {slot.total_calls}</span>
                    <span>
                      Failovers (429/err):{" "}
                      <strong className={slot.total_429s > 0 ? "text-amber-300" : "text-slate-300"}>
                        {slot.total_429s + slot.total_errors}
                      </strong>
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
