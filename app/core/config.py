from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_environment: Literal["development", "production"] = "development"
    identity_provider: Literal["cognito", "entra_id"] = "cognito"
    cognito_auth_enabled: bool = False
    cognito_region: str = ""
    cognito_user_pool_id: str = ""
    cognito_app_client_id: str = ""
    entra_tenant_id: str = ""
    entra_api_audience: str = ""
    cors_allowed_origins: list[str] = Field(default_factory=list)
    azure_monitor_enabled: bool = False
    azure_monitor_connection_string: str = ""
    model_provider: Literal["gemini", "azure_openai"] = "gemini"
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_api_version: str = "2024-10-21"
    azure_openai_generation_deployment: str = ""
    azure_openai_embedding_deployment: str = ""
    azure_openai_timeout_seconds: int = Field(default=120, gt=0, le=600)
    azure_openai_use_managed_identity: bool = False
    gemini_api_key: str = ""
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_generation_model: str = "gemini-2.5-flash"
    gemini_timeout_ms: int = Field(default=120_000, gt=0)
    embedding_batch_size: int = Field(default=100, gt=0, le=100)
    embedding_requests_per_minute: int = Field(default=30, gt=0, le=99)
    embedding_retry_attempts: int = Field(default=3, ge=0, le=5)
    embedding_dimension: int = Field(default=768, gt=0)
    milvus_uri: str = "http://localhost:19530"
    milvus_token: str = ""
    milvus_collection: str = "rag_chunks_v2"
    research_milvus_collection: str = "research_evidence_v1"
    vector_store_backend: Literal["milvus", "azure_ai_search"] = "milvus"
    azure_ai_search_endpoint: str = ""
    azure_ai_search_api_key: str = ""
    azure_ai_search_use_managed_identity: bool = False
    azure_ai_search_create_indexes: bool = True
    azure_ai_search_index: str = "rag-chunks"
    azure_ai_search_research_index: str = "research-evidence"
    research_database_url: str = "sqlite:///./data/research.db"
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
    data_dir: Path = Path("data")
    document_storage_backend: Literal["local", "r2", "azure_blob"] = "local"
    r2_account_id: str = ""
    r2_bucket: str = ""
    r2_access_key_id: str = ""
    r2_secret_access_key: str = ""
    r2_prefix: str = "documents"
    azure_storage_account_url: str = ""
    azure_storage_container: str = "documents"
    azure_storage_prefix: str = "documents"
    azure_storage_connection_string: str = ""
    azure_storage_use_managed_identity: bool = False
    chunking_strategy: Literal["semantic", "fixed"] = "semantic"
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)
    semantic_breakpoint_percentile: int = Field(default=90, ge=0, le=100)
    retrieval_candidates: int = Field(default=20, gt=0)
    top_k: int = Field(default=5, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    max_upload_bytes: int = Field(default=20 * 1024 * 1024, gt=0)
    max_pdf_pages: int = Field(default=1000, gt=0)
    max_extracted_characters: int = Field(default=500_000, gt=0)
    max_semantic_sentences: int = Field(default=10_000, gt=0)
    max_document_chunks: int = Field(default=10_000, gt=0)
    max_visual_analysis_pages: int = Field(default=30, gt=0)
    visual_analysis_max_image_dimension: int = Field(default=1600, gt=0, le=4096)

    @model_validator(mode="after")
    def validate_deployment_configuration(self) -> "Settings":
        if "*" in self.cors_allowed_origins:
            raise ValueError("CORS_ALLOWED_ORIGINS must list explicit origins, not '*'.")

        if self.app_environment == "production":
            if self.document_storage_backend == "r2" and not all(
                (
                    self.r2_account_id,
                    self.r2_bucket,
                    self.r2_access_key_id,
                    self.r2_secret_access_key,
                )
            ):
                raise ValueError(
                    "R2 storage requires account ID, bucket, and access credentials."
                )

            missing: list[str] = []
            if self.identity_provider == "entra_id":
                if not self.entra_tenant_id:
                    missing.append("ENTRA_TENANT_ID")
                if not self.entra_api_audience:
                    missing.append("ENTRA_API_AUDIENCE")
            else:
                missing.extend(
                    name
                    for name, value in (
                        ("COGNITO_AUTH_ENABLED", self.cognito_auth_enabled),
                        ("COGNITO_REGION", self.cognito_region),
                        ("COGNITO_USER_POOL_ID", self.cognito_user_pool_id),
                        ("COGNITO_APP_CLIENT_ID", self.cognito_app_client_id),
                    )
                    if not value
                )
            if self.model_provider == "azure_openai":
                if not self.azure_openai_endpoint:
                    missing.append("AZURE_OPENAI_ENDPOINT")
                if not self.azure_openai_generation_deployment:
                    missing.append("AZURE_OPENAI_GENERATION_DEPLOYMENT")
                if not self.azure_openai_embedding_deployment:
                    missing.append("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
                if not self.azure_openai_use_managed_identity and not self.azure_openai_api_key:
                    missing.append("AZURE_OPENAI_API_KEY or managed identity")
            elif not self.gemini_api_key:
                missing.append("GEMINI_API_KEY")

            if self.vector_store_backend == "azure_ai_search":
                if not self.azure_ai_search_endpoint:
                    missing.append("AZURE_AI_SEARCH_ENDPOINT")
                if not (
                    self.azure_ai_search_api_key or self.azure_ai_search_use_managed_identity
                ):
                    missing.append("AZURE_AI_SEARCH_API_KEY or managed identity")
            else:
                milvus_host = urlparse(self.milvus_uri).hostname
                if not milvus_host or milvus_host.lower() in {
                    "localhost",
                    "127.0.0.1",
                    "::1",
                }:
                    missing.append("a non-local MILVUS_URI")

            if self.document_storage_backend == "azure_blob":
                if not self.azure_storage_account_url:
                    missing.append("AZURE_STORAGE_ACCOUNT_URL")
                if not self.azure_storage_container:
                    missing.append("AZURE_STORAGE_CONTAINER")
                if not (
                    self.azure_storage_connection_string
                    or self.azure_storage_use_managed_identity
                ):
                    missing.append(
                        "AZURE_STORAGE_CONNECTION_STRING or storage managed identity"
                    )
            if self.azure_monitor_enabled and not self.azure_monitor_connection_string:
                missing.append("AZURE_MONITOR_CONNECTION_STRING")
            research_database = urlparse(self.research_database_url)
            if (
                research_database.scheme not in {"postgresql", "postgresql+psycopg"}
                or not research_database.hostname
                or research_database.hostname.lower()
                in {"localhost", "127.0.0.1", "::1"}
            ):
                missing.append("a remote PostgreSQL RESEARCH_DATABASE_URL")
            if missing:
                raise ValueError(
                    "Production configuration is incomplete: " + ", ".join(missing)
                )

        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
