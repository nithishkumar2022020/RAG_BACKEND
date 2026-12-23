from app.core.config import Settings
from app.research.vector_store import ResearchMilvusStore
from app.stores.azure_search import AzureAIResearchStore, AzureAISearchStore
from app.stores.milvus import MilvusStore


def create_document_vector_store(settings: Settings) -> AzureAISearchStore | MilvusStore:
    if settings.vector_store_backend == "azure_ai_search":
        return AzureAISearchStore(
            settings,
            index_name=settings.azure_ai_search_index,
        )
    return MilvusStore(settings)


def create_research_vector_store(
    settings: Settings,
) -> AzureAIResearchStore | ResearchMilvusStore:
    if settings.vector_store_backend == "azure_ai_search":
        return AzureAIResearchStore(settings)
    return ResearchMilvusStore(settings)
