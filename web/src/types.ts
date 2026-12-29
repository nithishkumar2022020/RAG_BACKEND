export type DiscoveryProvider =
  | "openalex"
  | "crossref"
  | "arxiv"
  | "semantic_scholar"
  | "pubmed"
  | "searxng";

export type BYOKProvider =
  | "gemini"
  | "groq"
  | "cerebras"
  | "github_models"
  | "mistral"
  | "sambanova"
  | "openrouter"
  | "cloudflare_ai"
  | "voyage"
  | "jina"
  | "cohere"
  | "openai";

export type ExportFormat = "markdown" | "docx" | "latex" | "bibtex";

export interface PublicAppConfig {
  app_env: "development" | "production";
  identity_provider: "entra_id" | "multi_oidc" | "local_dev";
  entra_tenant_id: string;
  entra_spa_client_id: string;
  entra_api_audience: string;
  orcid_client_id?: string;
  google_oidc_client_id?: string;
  github_oauth_enabled?: boolean;
  embedding_provider?: string;
  reranker_enabled?: boolean;
  allow_visitor_byok: boolean;
  supported_byok_providers?: BYOKProvider[];
  supported_discovery_providers: DiscoveryProvider[];
  supported_export_formats: ExportFormat[];
}

export interface OrchestratorSlotStatus {
  slot_id: string;
  provider: string;
  model: string;
  tier: "fast" | "quality" | "vision" | "embedding";
  masked_key: string;
  supports_vision: boolean;
  supports_json: boolean;
  rpm_used: number;
  rpm_limit: number;
  tpm_used: number;
  tpm_limit: number;
  rpd_used: number;
  rpd_limit: number;
  utilization_pct: number;
  status: "healthy" | "warming" | "near_limit" | "cooldown";
  cooldown_remaining_seconds: number;
  ewma_latency_ms: number;
  total_calls: number;
  total_429s: number;
  total_errors: number;
}

export interface OrchestratorHealthSnapshot {
  total_slots: number;
  total_healthy_slots: number;
  healthy_slots: number;
  warming_slots: number;
  near_limit_slots: number;
  cooldown_slots: number;
  active_providers: string[];
  healthy_providers: string[];
  headroom_threshold: number;
  summary: {
    total_slots: number;
    total_healthy_slots: number;
    warming_slots: number;
    near_limit_slots: number;
    cooldown_slots: number;
    total_calls: number;
    total_429s: number;
    total_errors: number;
  };
  slots: OrchestratorSlotStatus[];
}

export interface Workspace {
  workspace_id: string;
  title: string;
  description: string | null;
  is_default_library: boolean;
  created_at: string;
}

export interface ResearchAuthor {
  name: string;
  identifier?: string | null;
}

export interface ResearchSource {
  source_id: string;
  workspace_id: string;
  kind: "uploaded_pdf" | "scholarly_record" | "web_page";
  title: string;
  canonical_url?: string | null;
  doi?: string | null;
  provider?: string | null;
  external_id?: string | null;
  open_access_url?: string | null;
  authors: ResearchAuthor[];
  publisher?: string | null;
  published_at?: string | null;
  retrieved_at: string;
  access_level: "metadata" | "abstract" | "full_text" | "user_provided";
  license?: string | null;
  content_sha256?: string | null;
  storage_key?: string | null;
  ingestion_status?: string;
  chunk_count?: number;
  error_detail?: string | null;
}

export interface EvidenceLocator {
  page?: number | null;
  section?: string | null;
  start_offset?: number | null;
  end_offset?: number | null;
  timestamp_ms?: number | null;
}

export interface EvidenceSpan {
  evidence_id: string;
  source_id: string;
  locator: EvidenceLocator;
  modality: string;
  text: string;
  extraction_method: string;
  confidence?: number | null;
}

export interface ResearchRun {
  run_id: string;
  workspace_id: string;
  question: string;
  max_sources: number;
  max_tool_calls: number;
  max_runtime_seconds: number;
  status:
    | "queued"
    | "planning"
    | "searching"
    | "ingesting"
    | "synthesizing"
    | "awaiting_approval"
    | "completed"
    | "failed"
    | "cancelled";
  sub_questions: string[];
  reflection_rounds: number;
  cancel_requested_at?: string | null;
  created_at: string;
  updated_at: string;
  error_code?: string | null;
}

export interface ResearchRunEvent {
  event_id: number;
  event_type: string;
  payload: Record<string, unknown>;
  created_at: string;
}

export interface ResearchClaim {
  claim_id: string;
  text: string;
  evidence_ids: string[];
  support_status: "supported" | "partial" | "unsupported" | "contradicted";
}

export interface PaperSection {
  heading: string;
  content: string;
  claim_ids: string[];
  needs_researcher_input?: boolean;
}

export interface PaperDraft {
  draft_id: string;
  workspace_id: string;
  run_id: string;
  title: string;
  output_format: ExportFormat;
  version: number;
  sections: PaperSection[];
  claims: ResearchClaim[];
  review_status: "needs_review" | "approved" | "rejected";
  updated_at?: string;
}

export interface ChatThread {
  thread_id: string;
  workspace_id: string;
  title: string;
  created_at: string;
  updated_at?: string | null;
  message_count: number;
}

export interface CitationItem {
  document_id?: string;
  source_id?: string;
  filename: string;
  page: number;
  section?: string | null;
  text?: string;
}

export interface ChatMessage {
  message_id: string;
  thread_id: string;
  role: "user" | "assistant" | "system";
  content: string;
  citations: CitationItem[];
  evidence_ids: string[];
  provider_used?: string | null;
  model_used?: string | null;
  created_at: string;
}

export interface BrowserBYOKStore {
  keys: Partial<Record<BYOKProvider, string[]>>;
  strict_byok: boolean;
}

export interface VaultBYOKKey {
  key_id: string;
  provider: BYOKProvider;
  masked_key: string;
  label?: string | null;
  base_url?: string | null;
  default_model?: string | null;
  is_active: boolean;
  created_at: string;
  last_used_at?: string | null;
}

export interface ShowcasePayload {
  workspace: Workspace;
  sources: ResearchSource[];
  evidence: EvidenceSpan[];
  run: ResearchRun;
  events: ResearchRunEvent[];
  draft: PaperDraft;
  sample_questions: string[];
}

export interface ShowcaseAskResponse {
  answer: string;
  citations: CitationItem[];
  evidence_spans: EvidenceSpan[];
  mode: string;
}
