import pytest

from app.core.config import Settings


def _azure_production_settings(**overrides):
    values = {
        "app_environment": "production",
        "identity_provider": "entra_id",
        "entra_tenant_id": "tenant-id",
        "entra_api_audience": "api://rag-api",
        "model_provider": "azure_openai",
        "azure_openai_endpoint": "https://models.example.test",
        "azure_openai_generation_deployment": "chat",
        "azure_openai_embedding_deployment": "embedding",
        "azure_openai_use_managed_identity": True,
        "vector_store_backend": "azure_ai_search",
        "azure_ai_search_endpoint": "https://search.example.test",
        "azure_ai_search_use_managed_identity": True,
        "document_storage_backend": "azure_blob",
        "azure_storage_account_url": "https://storage.example.test",
        "azure_storage_container": "documents",
        "azure_storage_use_managed_identity": True,
        "azure_monitor_enabled": True,
        "azure_monitor_connection_string": "InstrumentationKey=test",
        "research_database_url": "postgresql+psycopg://user:password@db.example.test/research",
        "_env_file": None,
    }
    values.update(overrides)
    return Settings(**values)


def test_production_azure_configuration_accepts_managed_identity_services():
    settings = _azure_production_settings()

    assert settings.identity_provider == "entra_id"
    assert settings.model_provider == "azure_openai"
    assert settings.vector_store_backend == "azure_ai_search"
    assert settings.document_storage_backend == "azure_blob"


def test_production_azure_configuration_fails_closed_without_model_deployments():
    with pytest.raises(ValueError, match="AZURE_OPENAI_GENERATION_DEPLOYMENT"):
        _azure_production_settings(azure_openai_generation_deployment="")
