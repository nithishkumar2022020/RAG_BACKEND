import type {
  BrowserBYOKStore,
  BYOKProvider,
  ChatMessage,
  ChatThread,
  CitationItem,
  DiscoveryProvider,
  EvidenceSpan,
  ExportFormat,
  OrchestratorHealthSnapshot,
  PaperDraft,
  PaperSection,
  PublicAppConfig,
  ResearchRun,
  ResearchRunEvent,
  ResearchSource,
  ShowcaseAskResponse,
  ShowcasePayload,
  VaultBYOKKey,
  Workspace,
} from "../types";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");
const BROWSER_BYOK_STORAGE_KEY = "synqra.browser.byok.v1";

export function loadBrowserBYOK(): BrowserBYOKStore {
  try {
    const raw = window.localStorage.getItem(BROWSER_BYOK_STORAGE_KEY);
    if (!raw) return { keys: {}, strict_byok: false };
    const parsed = JSON.parse(raw);
    return {
      keys: typeof parsed?.keys === "object" && parsed.keys ? parsed.keys : {},
      strict_byok: Boolean(parsed?.strict_byok),
    };
  } catch {
    return { keys: {}, strict_byok: false };
  }
}

export function saveBrowserBYOK(store: BrowserBYOKStore): void {
  window.localStorage.setItem(BROWSER_BYOK_STORAGE_KEY, JSON.stringify(store));
  window.dispatchEvent(new CustomEvent("synqra-byok-updated"));
}

export function hasAnyBrowserBYOK(): boolean {
  const store = loadBrowserBYOK();
  return Object.values(store.keys).some((arr) => Array.isArray(arr) && arr.length > 0);
}

export function buildBYOKHeaderValue(): string | null {
  const store = loadBrowserBYOK();
  const payload: Record<string, unknown> = {};
  let hasKeys = false;
  for (const [provider, list] of Object.entries(store.keys)) {
    const cleaned = (list || []).map((k) => k.trim()).filter(Boolean);
    if (cleaned.length > 0) {
      payload[provider] = cleaned;
      hasKeys = true;
    }
  }
  if (!hasKeys && !store.strict_byok) return null;
  payload.strict_byok = store.strict_byok;
  return JSON.stringify(payload);
}

let tokenGetter: (() => Promise<string | null>) | null = null;

export function registerAccessTokenGetter(fn: () => Promise<string | null>): void {
  tokenGetter = fn;
}

function randomHex(byteCount: number): string {
  const bytes = new Uint8Array(byteCount);
  window.crypto.getRandomValues(bytes);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

export function generateTraceparent(): string {
  return `00-${randomHex(16)}-${randomHex(8)}-01`;
}

async function buildHeaders(extra?: Record<string, string>, isFormData = false): Promise<Headers> {
  const headers = new Headers(extra || {});
  if (!isFormData && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  if (!headers.has("traceparent")) {
    headers.set("traceparent", generateTraceparent());
  }
  if (tokenGetter) {
    const token = await tokenGetter();
    if (token) {
      headers.set("Authorization", `Bearer ${token}`);
    }
  }
  const byokHeader = buildBYOKHeaderValue();
  if (byokHeader) {
    headers.set("X-SYNQRA-BYOK", byokHeader);
  }
  return headers;
}

export class ApiError extends Error {
  status: number;
  detail: unknown;

  constructor(status: number, message: string, detail?: unknown) {
    super(message);
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson<T>(
  path: string,
  init: RequestInit = {},
  isFormData = false,
): Promise<T> {
  const headers = await buildHeaders(
    (init.headers as Record<string, string>) || undefined,
    isFormData,
  );
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers,
  });
  if (response.status === 204) {
    return undefined as T;
  }
  const text = await response.text();
  let data: unknown = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = text;
    }
  }
  if (!response.ok) {
    const detail =
      typeof data === "object" && data !== null && "detail" in data
        ? (data as { detail: unknown }).detail
        : data;
    const message =
      typeof detail === "string"
        ? detail
        : typeof detail === "object" && detail !== null && "message" in detail
          ? String((detail as { message: unknown }).message)
          : `Request failed with HTTP ${response.status}`;
    throw new ApiError(response.status, message, detail);
  }
  return data as T;
}

export const api = {
  // Public Website & Zero-Token Demo Endpoints
  getPublicConfig: () => requestJson<PublicAppConfig>("/api/v1/public/config"),
  getPublicOrchestratorHealth: () =>
    requestJson<OrchestratorHealthSnapshot>("/api/v1/public/orchestrator-health"),
  getShowcase: () => requestJson<ShowcasePayload>("/api/v1/public/showcase"),
  askShowcase: (question: string) =>
    requestJson<ShowcaseAskResponse>("/api/v1/public/showcase/ask", {
      method: "POST",
      body: JSON.stringify({ question }),
    }),
  getShowcaseExportUrl: (format: ExportFormat) =>
    `${API_BASE}/api/v1/public/showcase/export?output_format=${encodeURIComponent(format)}`,

  // Workspaces
  listWorkspaces: () => requestJson<Workspace[]>("/api/v1/research/workspaces"),
  createWorkspace: (title: string, description?: string) =>
    requestJson<Workspace>("/api/v1/research/workspaces", {
      method: "POST",
      body: JSON.stringify({ title, description: description || null }),
    }),
  getWorkspace: (workspaceId: string) =>
    requestJson<Workspace>(`/api/v1/research/workspaces/${workspaceId}`),
  deleteWorkspace: (workspaceId: string) =>
    requestJson<void>(`/api/v1/research/workspaces/${workspaceId}`, {
      method: "DELETE",
    }),

  // Discovery & Sources
  discoverSources: (
    workspaceId: string,
    query: string,
    providers: DiscoveryProvider[],
    limitPerProvider = 8,
  ) =>
    requestJson<{
      sources: ResearchSource[];
      candidates: unknown[];
      provider_errors: { provider: string; message: string }[];
    }>(`/api/v1/research/workspaces/${workspaceId}/discover`, {
      method: "POST",
      body: JSON.stringify({
        query,
        providers,
        limit_per_provider: limitPerProvider,
        max_results: 40,
      }),
    }),
  listSources: (workspaceId: string) =>
    requestJson<ResearchSource[]>(`/api/v1/research/workspaces/${workspaceId}/sources`),
  uploadPdfSource: async (
    workspaceId: string,
    file: File,
    analyzeVisuals = false,
    highPrecisionOcr = false,
  ): Promise<ResearchSource> => {
    const form = new FormData();
    form.append("file", file);
    form.append("analyze_visuals", String(analyzeVisuals));
    form.append("high_precision_ocr", String(highPrecisionOcr));
    return requestJson<ResearchSource>(
      `/api/v1/research/workspaces/${workspaceId}/sources/pdf`,
      { method: "POST", body: form },
      true,
    );
  },
  deleteSource: (sourceId: string) =>
    requestJson<void>(`/api/v1/research/sources/${sourceId}`, {
      method: "DELETE",
    }),
  listSourceEvidence: (sourceId: string) =>
    requestJson<EvidenceSpan[]>(`/api/v1/research/sources/${sourceId}/evidence`),
  downloadSourcePdf: async (sourceId: string, filename: string): Promise<void> => {
    const headers = await buildHeaders({}, true);
    const resp = await fetch(`${API_BASE}/api/v1/research/sources/${sourceId}/download`, {
      headers,
    });
    if (!resp.ok) throw new ApiError(resp.status, "Could not download PDF");
    const contentType = resp.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
      const json = (await resp.json()) as { download_url?: string };
      if (json.download_url) {
        window.open(json.download_url, "_blank", "noopener,noreferrer");
        return;
      }
    }
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename.endsWith(".pdf") ? filename : `${filename}.pdf`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  },

  // Multi-Turn Workspace Chat
  listThreads: (workspaceId: string) =>
    requestJson<ChatThread[]>(`/api/v1/research/workspaces/${workspaceId}/threads`),
  createThread: (workspaceId: string, title?: string, sourceIds?: string[]) =>
    requestJson<ChatThread>(`/api/v1/research/workspaces/${workspaceId}/threads`, {
      method: "POST",
      body: JSON.stringify({ title: title || null, source_ids: sourceIds || [] }),
    }),
  deleteThread: (threadId: string) =>
    requestJson<void>(`/api/v1/research/threads/${threadId}`, { method: "DELETE" }),
  listMessages: (threadId: string) =>
    requestJson<ChatMessage[]>(`/api/v1/research/threads/${threadId}/messages`),
  sendMessage: (threadId: string, content: string, sourceIds?: string[]) =>
    requestJson<ChatMessage>(`/api/v1/research/threads/${threadId}/messages`, {
      method: "POST",
      body: JSON.stringify({
        content,
        source_ids: sourceIds && sourceIds.length > 0 ? sourceIds : null,
      }),
    }),
  streamMessage: async (
    threadId: string,
    content: string,
    callbacks: {
      onMeta?: (meta: { provider?: string; model?: string; is_byok?: boolean }) => void;
      onChunk: (delta: string) => void;
      onCitations?: (citations: CitationItem[], meta?: Record<string, unknown>) => void;
      onSaved?: (message: ChatMessage) => void;
      onError?: (detail: string) => void;
    },
    sourceIds?: string[],
  ): Promise<void> => {
    const headers = await buildHeaders({ Accept: "text/event-stream" });
    const response = await fetch(
      `${API_BASE}/api/v1/research/threads/${threadId}/messages/stream`,
      {
        method: "POST",
        headers,
        body: JSON.stringify({
          content,
          source_ids: sourceIds && sourceIds.length > 0 ? sourceIds : null,
        }),
      },
    );
    if (!response.ok || !response.body) {
      const errText = await response.text();
      throw new ApiError(response.status, errText || `Stream failed (${response.status})`);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() || "";
      for (const block of blocks) {
        let eventName = "message";
        let dataLine = "";
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) eventName = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLine += line.slice(5).trim();
        }
        if (!dataLine) continue;
        const parsed = JSON.parse(dataLine);
        if (eventName === "meta") callbacks.onMeta?.(parsed);
        else if (eventName === "answer_chunk" && parsed.text) callbacks.onChunk(parsed.text);
        else if (eventName === "citations")
          callbacks.onCitations?.(parsed.citations || [], parsed);
        else if (eventName === "message_saved") callbacks.onSaved?.(parsed);
        else if (eventName === "error")
          callbacks.onError?.(parsed.detail || "Streaming error occurred");
      }
    }
  },

  // Agentic Research Runs & Paper Drafts
  listRuns: (workspaceId: string) =>
    requestJson<ResearchRun[]>(`/api/v1/research/workspaces/${workspaceId}/runs`),
  submitRun: (
    workspaceId: string,
    question: string,
    maxSources = 15,
    maxToolCalls = 18,
  ) =>
    requestJson<ResearchRun>(`/api/v1/research/workspaces/${workspaceId}/runs`, {
      method: "POST",
      headers: { "Idempotency-Key": `run-${Date.now()}-${Math.random().toString(36).slice(2, 9)}` },
      body: JSON.stringify({
        question,
        max_sources: maxSources,
        max_tool_calls: maxToolCalls,
        max_runtime_seconds: 600,
      }),
    }),
  getRun: (runId: string) => requestJson<ResearchRun>(`/api/v1/research/runs/${runId}`),
  listRunEvents: (runId: string, afterEventId = 0) =>
    requestJson<ResearchRunEvent[]>(
      `/api/v1/research/runs/${runId}/events?after_event_id=${afterEventId}`,
    ),
  cancelRun: (runId: string) =>
    requestJson<ResearchRun>(`/api/v1/research/runs/${runId}/cancel`, { method: "POST" }),
  getRunDraft: (runId: string) =>
    requestJson<PaperDraft>(`/api/v1/research/runs/${runId}/draft`),
  listWorkspaceDrafts: (workspaceId: string) =>
    requestJson<PaperDraft[]>(`/api/v1/research/workspaces/${workspaceId}/paper-drafts`),
  getDraft: (draftId: string) =>
    requestJson<PaperDraft>(`/api/v1/research/paper-drafts/${draftId}`),
  updateDraft: (draftId: string, title: string, sections: PaperSection[]) =>
    requestJson<PaperDraft>(`/api/v1/research/paper-drafts/${draftId}`, {
      method: "PATCH",
      body: JSON.stringify({ title, sections }),
    }),
  reviewDraft: (draftId: string, reviewStatus: "approved" | "rejected") =>
    requestJson<PaperDraft>(`/api/v1/research/paper-drafts/${draftId}/review`, {
      method: "POST",
      body: JSON.stringify({ review_status: reviewStatus }),
    }),
  exportDraft: async (draftId: string, format: ExportFormat, title: string): Promise<void> => {
    const headers = await buildHeaders({}, true);
    const resp = await fetch(
      `${API_BASE}/api/v1/research/paper-drafts/${draftId}/export?output_format=${format}`,
      { headers },
    );
    if (!resp.ok) {
      const msg = await resp.text();
      throw new ApiError(resp.status, msg || `Export failed (${resp.status})`);
    }
    const blob = await resp.blob();
    const ext = { markdown: "md", docx: "docx", latex: "tex", bibtex: "bib" }[format];
    const slug = title
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/(^-|-$)/g, "")
      .slice(0, 50);
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${slug || "research-draft"}.${ext}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  },

  // Dual-Mode BYOK Vault & Orchestrator
  listVaultKeys: () => requestJson<VaultBYOKKey[]>("/api/v1/research/byok/keys"),
  saveVaultKey: (payload: {
    provider: BYOKProvider;
    api_key: string;
    label?: string;
    default_model?: string;
  }) =>
    requestJson<VaultBYOKKey>("/api/v1/research/byok/keys", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  deleteVaultKey: (keyId: string) =>
    requestJson<void>(`/api/v1/research/byok/keys/${keyId}`, { method: "DELETE" }),
  getBYOKSettings: () =>
    requestJson<{ strict_byok: boolean; preferred_provider?: BYOKProvider | null }>(
      "/api/v1/research/byok/settings",
    ),
  updateBYOKSettings: (strict_byok: boolean, preferred_provider?: BYOKProvider | null) =>
    requestJson<{ strict_byok: boolean; preferred_provider?: BYOKProvider | null }>(
      "/api/v1/research/byok/settings",
      {
        method: "PUT",
        body: JSON.stringify({ strict_byok, preferred_provider: preferred_provider || null }),
      },
    ),
  verifyKey: (provider: BYOKProvider, api_key: string, model?: string) =>
    requestJson<{
      valid: boolean;
      provider: string;
      model: string;
      masked_key: string;
      latency_ms: number;
      status_code: number;
      error?: string | null;
    }>("/api/v1/research/byok/verify", {
      method: "POST",
      body: JSON.stringify({ provider, api_key, model: model || null }),
    }),
  getOrchestratorHealth: () =>
    requestJson<OrchestratorHealthSnapshot>("/api/v1/research/orchestrator/health"),
};
