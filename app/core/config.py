import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlparse

from pydantic import BeforeValidator, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _parse_string_list(value: Any) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if stripped.startswith("["):
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        return [part.strip() for part in stripped.split(",") if part.strip()]
    raise ValueError("Expected a comma-separated string or JSON list of strings")


StringList = Annotated[list[str], BeforeValidator(_parse_string_list)]

EmbeddingProviderType = Literal["gemini", "voyage", "jina", "cloudflare", "local_hash"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", enable_decoding=False)

    app_environment: Literal["development", "production"] = Field(
        default="development",
        validation_alias="APP_ENV",
    )
    identity_provider: Literal["entra_id", "multi_oidc", "local_dev"] = "local_dev"
    entra_tenant_id: str = ""
    entra_api_audience: str = ""
    entra_spa_client_id: str = ""
    # Researcher-native OIDC / OAuth providers (ORCID iD, Google, GitHub — $0 forever)
    orcid_client_id: str = ""
    google_oidc_client_id: str = ""
    github_oauth_enabled: bool = False
    cors_allowed_origins: StringList = Field(default_factory=list)

    # Azure Monitor (capped at 0.15 GB/day in Bicep to stay inside 5 GB/mo Always-Free grant)
    azure_monitor_enabled: bool = False
    azure_monitor_connection_string: str = ""

    # Scale-to-Zero ACA On-Demand Worker Job Trigger
    worker_dispatch_mode: Literal["in_process", "aca_job", "manual_only"] = "in_process"
    azure_subscription_id: str = ""
    azure_resource_group: str = ""
    azure_worker_job_name: str = ""

    # -----------------------------------------------------------------------
    # 8-Cloud Zero-Cost / Free-Trial LLM & Multimodal Vision Pool
    # -----------------------------------------------------------------------
    gemini_api_key: str = ""
    gemini_api_keys: StringList = Field(default_factory=list)
    gemini_generation_model: str = "gemini-2.5-flash"
    gemini_fast_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_timeout_ms: int = Field(default=120_000, gt=0)

    groq_api_keys: StringList = Field(default_factory=list)
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_generation_model: str = "llama-3.3-70b-versatile"
    groq_fast_model: str = "llama-3.1-8b-instant"

    cerebras_api_keys: StringList = Field(default_factory=list)
    cerebras_base_url: str = "https://api.cerebras.ai/v1"
    cerebras_generation_model: str = "llama-3.3-70b"

    # GitHub Models Free Tier (GPT-4o, GPT-4o-mini Vision, DeepSeek-R1)
    github_models_api_keys: StringList = Field(default_factory=list)
    github_models_base_url: str = "https://models.inference.ai.azure.com"
    github_models_generation_model: str = "gpt-4o"
    github_models_fast_model: str = "gpt-4o-mini"

    # Mistral La Plateforme Free Experiment Tier (Mistral Small + Pixtral Vision + Mistral OCR)
    mistral_api_keys: StringList = Field(default_factory=list)
    mistral_base_url: str = "https://api.mistral.ai/v1"
    mistral_generation_model: str = "mistral-small-latest"
    mistral_vision_model: str = "pixtral-12b-2409"
    mistral_ocr_model: str = "mistral-ocr-latest"

    # SambaNova Free Cloud Tier (~400+ tok/s Llama-3.3-70B)
    sambanova_api_keys: StringList = Field(default_factory=list)
    sambanova_base_url: str = "https://api.sambanova.ai/v1"
    sambanova_generation_model: str = "Meta-Llama-3.3-70B-Instruct"
    sambanova_fast_model: str = "Meta-Llama-3.1-8B-Instruct"

    # OpenRouter Free Models (:free)
    openrouter_api_keys: StringList = Field(default_factory=list)
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_generation_model: str = "meta-llama/llama-3.3-70b-instruct:free"

    # Cloudflare Workers AI Free Daily Tier (10,000 free neurons/day)
    cloudflare_ai_api_keys: StringList = Field(default_factory=list)
    cloudflare_account_id: str = ""
    cloudflare_ai_generation_model: str = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
    cloudflare_ai_embedding_model: str = "@cf/baai/bge-base-en-v1.5"
    cloudflare_ai_reranker_model: str = "@cf/baai/bge-reranker-base"

    extra_llm_slots_json: str = ""

    llm_slot_headroom_threshold: float = Field(default=0.85, gt=0.1, le=1.0)
    llm_default_rpm_limit: int = Field(default=12, gt=0, le=10_000)
    llm_default_tpm_limit: int = Field(default=200_000, gt=0)
    llm_default_rpd_limit: int = Field(default=1_000, gt=0)

    # -----------------------------------------------------------------------
    # Multi-Provider Canonical 768-Dim Embeddings & Cross-Encoder Reranker
    # -----------------------------------------------------------------------
    embedding_provider: EmbeddingProviderType = "gemini"
    embedding_fallback_to_lexical_on_quota: bool = True
    embedding_batch_size: int = Field(default=100, gt=0, le=100)
    embedding_requests_per_minute: int = Field(default=30, gt=0, le=600)
    embedding_retry_attempts: int = Field(default=3, ge=0, le=5)
    embedding_dimension: int = Field(default=768, gt=0)

    # Voyage AI (200M Free Trial Tokens — Academic Embeddings + Neural Reranker)
    voyage_api_keys: StringList = Field(default_factory=list)
    voyage_base_url: str = "https://api.voyageai.com/v1"
    voyage_embedding_model: str = "voyage-3-large"
    voyage_rerank_model: str = "rerank-2-lite"

    # Jina AI (10M Free Trial Tokens — Matryoshka 768d Embeddings + Reranker v2 + Reader)
    jina_api_keys: StringList = Field(default_factory=list)
    jina_base_url: str = "https://api.jina.ai/v1"
    jina_embedding_model: str = "jina-embeddings-v3"
    jina_rerank_model: str = "jina-reranker-v2-base-multilingual"

    # Cohere Free Trial Tier (1,000 Rerank v3.5 queries/month)
    cohere_api_keys: StringList = Field(default_factory=list)
    cohere_base_url: str = "https://api.cohere.com/v2"
    cohere_rerank_model: str = "rerank-v3.5"

    reranker_enabled: bool = True
    reranker_candidates: int = Field(default=24, gt=0, le=100)

    # Dual-Mode User BYOK (Browser-Only header + AES-256-GCM Server Vault)
    byok_master_key: str = "local-dev-insecure-master-key-change-in-prod"
    allow_visitor_byok: bool = True

    # Unified Serverless Postgres (Neon pgvector + tsvector in prod; SQLite/Postgres locally)
    research_database_url: str = "sqlite:///./data/research.db"

    # Scholarly Discovery & SSRF-Safe Fetcher
    research_web_search_url: str = ""
    research_web_search_timeout_seconds: int = Field(default=10, gt=0, le=60)
    research_contact_email: str = ""
    research_fetch_timeout_seconds: int = Field(default=10, gt=0, le=30)
    research_fetch_max_duration_seconds: int = Field(default=45, gt=0, le=180)
    research_fetch_max_bytes: int = Field(default=2_000_000, gt=0, le=10_000_000)
    research_fetch_max_redirects: int = Field(default=3, ge=0, le=5)
    research_fetch_concurrency: int = Field(default=4, gt=0, le=32)
    research_fetch_host_delay_seconds: float = Field(default=1.0, ge=0, le=10)
    research_max_fetched_bytes_per_run: int = Field(default=10_000_000, gt=0)
    research_max_reflection_rounds: int = Field(default=2, ge=0, le=4)

    # Document Storage (Cloudflare R2 Forever-Free 10 GB in prod; local disk in dev)
    data_dir: Path = Path("data")
    document_storage_backend: Literal["local", "r2"] = "local"
    r2_account_id: str = ""
    r2_bucket: str = ""
    r2_access_key_id: str = ""
    r2_secret_access_key: str = ""
    r2_prefix: str = "documents"
    r2_presign_ttl_seconds: int = Field(default=900, gt=30, le=86_400)

    # Chunking, Retrieval & Safety Ceilings
    chunking_strategy: Literal["structure", "semantic", "fixed"] = "structure"
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)
    semantic_breakpoint_percentile: int = Field(default=90, ge=0, le=100)
    retrieval_candidates: int = Field(default=20, gt=0)
    top_k: int = Field(default=6, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    max_upload_bytes: int = Field(default=20 * 1024 * 1024, gt=0)
    max_pdf_pages: int = Field(default=1000, gt=0)
    max_extracted_characters: int = Field(default=500_000, gt=0)
    max_semantic_sentences: int = Field(default=10_000, gt=0)
    max_document_chunks: int = Field(default=10_000, gt=0)
    max_visual_analysis_pages: int = Field(default=30, gt=0)
    visual_analysis_max_image_dimension: int = Field(default=1600, gt=0, le=4096)

    @property
    def effective_gemini_keys(self) -> list[str]:
        keys: list[str] = []
        for candidate in [*self.gemini_api_keys, self.gemini_api_key]:
            cleaned = candidate.strip()
            if cleaned and cleaned not in keys:
                keys.append(cleaned)
        return keys

    @property
    def effective_cloudflare_account_id(self) -> str:
        return (self.cloudflare_account_id or self.r2_account_id).strip()

    @property
    def has_any_platform_llm_key(self) -> bool:
        return bool(
            self.effective_gemini_keys
            or self.groq_api_keys
            or self.cerebras_api_keys
            or self.github_models_api_keys
            or self.mistral_api_keys
            or self.sambanova_api_keys
            or self.openrouter_api_keys
            or (self.cloudflare_ai_api_keys and self.effective_cloudflare_account_id)
            or self.extra_llm_slots_json.strip()
        )

    @property
    def has_configured_embedding_provider(self) -> bool:
        if self.embedding_provider == "local_hash":
            return True
        if self.embedding_provider == "voyage":
            return bool(self.voyage_api_keys)
        if self.embedding_provider == "jina":
            return bool(self.jina_api_keys)
        if self.embedding_provider == "cloudflare":
            return bool(self.cloudflare_ai_api_keys and self.effective_cloudflare_account_id)
        return bool(self.effective_gemini_keys)

    @model_validator(mode="after")
    def validate_deployment_configuration(self) -> "Settings":
        if "*" in self.cors_allowed_origins:
            raise ValueError("CORS_ALLOWED_ORIGINS must list explicit origins, not '*'.")

        if self.extra_llm_slots_json.strip():
            try:
                parsed = json.loads(self.extra_llm_slots_json)
            except json.JSONDecodeError as error:
                raise ValueError("EXTRA_LLM_SLOTS_JSON must be valid JSON") from error
            if not isinstance(parsed, list):
                raise ValueError("EXTRA_LLM_SLOTS_JSON must be a JSON array of slot objects")

        if self.app_environment == "production":
            missing: list[str] = []
            if self.identity_provider == "local_dev":
                missing.append("IDENTITY_PROVIDER=entra_id")
            elif self.identity_provider == "entra_id":
                if not self.entra_tenant_id:
                    missing.append("ENTRA_TENANT_ID")
                if not self.entra_api_audience:
                    missing.append("ENTRA_API_AUDIENCE")
            elif self.identity_provider == "multi_oidc" and not any(
                (
                    self.orcid_client_id,
                    self.google_oidc_client_id,
                    self.github_oauth_enabled,
                    self.entra_tenant_id and self.entra_api_audience,
                )
            ):
                missing.append(
                    "at least one OIDC provider (ORCID_CLIENT_ID, GOOGLE_OIDC_CLIENT_ID, "
                    "GITHUB_OAUTH_ENABLED, or ENTRA_TENANT_ID + ENTRA_API_AUDIENCE)"
                )

            if self.embedding_provider == "gemini" and not self.effective_gemini_keys:
                missing.append("GEMINI_API_KEYS or GEMINI_API_KEY")
            elif not self.has_configured_embedding_provider:
                missing.append(f"API key for EMBEDDING_PROVIDER={self.embedding_provider}")

            if not self.has_any_platform_llm_key:
                missing.append("at least one generation LLM key pool")

            if (
                not self.byok_master_key
                or self.byok_master_key == "local-dev-insecure-master-key-change-in-prod"
                or len(self.byok_master_key.strip()) < 32
            ):
                missing.append("BYOK_MASTER_KEY (>=32 random chars)")

            if self.document_storage_backend != "r2" or not all(
                (
                    self.r2_account_id,
                    self.r2_bucket,
                    self.r2_access_key_id,
                    self.r2_secret_access_key,
                )
            ):
                missing.append(
                    "DOCUMENT_STORAGE_BACKEND=r2 with R2_ACCOUNT_ID, R2_BUCKET, "
                    "R2_ACCESS_KEY_ID, and R2_SECRET_ACCESS_KEY"
                )

            if self.azure_monitor_enabled and not self.azure_monitor_connection_string:
                missing.append("AZURE_MONITOR_CONNECTION_STRING")

            if self.worker_dispatch_mode == "aca_job" and not all(
                (
                    self.azure_subscription_id,
                    self.azure_resource_group,
                    self.azure_worker_job_name,
                )
            ):
                missing.append(
                    "AZURE_SUBSCRIPTION_ID, AZURE_RESOURCE_GROUP, and AZURE_WORKER_JOB_NAME"
                )

            research_database = urlparse(self.research_database_url)
            if (
                research_database.scheme not in {"postgresql", "postgresql+psycopg"}
                or not research_database.hostname
                or research_database.hostname.lower() in {"localhost", "127.0.0.1", "::1"}
            ):
                missing.append("a remote PostgreSQL RESEARCH_DATABASE_URL (Neon)")

            if missing:
                raise ValueError(
                    "Production configuration is incomplete: " + ", ".join(missing)
                )

        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
