import argparse
import logging
import sys
from collections import defaultdict
from uuid import UUID

from pymilvus import MilvusClient

from app.core.config import Settings, get_settings
from app.operations.owner_mapping import load_owner_mapping, map_owner
from app.services.rag import RagService
from app.stores.azure_search import AzureAIResearchStore, AzureAISearchStore
from app.stores.vector_store_factory import (
    create_document_vector_store,
    create_research_vector_store,
)

logger = logging.getLogger("vector-index-migration")


def _iter_rows(
    client: MilvusClient,
    collection: str,
    output_fields: list[str],
    batch_size: int,
):
    iterator = client.query_iterator(
        collection_name=collection,
        batch_size=batch_size,
        filter='id != ""',
        output_fields=output_fields,
    )
    try:
        while rows := iterator.next():
            yield rows
    finally:
        iterator.close()


def _migrate_documents(
    client: MilvusClient,
    settings: Settings,
    model: RagService | None,
    target: AzureAISearchStore | None,
    max_chunks: int | None,
    already_found: int,
    owner_mapping: dict[str, str],
    require_owner_mapping: bool,
) -> int:
    collection = settings.milvus_collection
    if not client.has_collection(collection):
        raise ValueError(f"Source Milvus collection '{collection}' does not exist")
    client.load_collection(collection)
    found = 0
    for rows in _iter_rows(
        client,
        collection,
        ["id", "document_id", "filename", "page", "chunk_index", "text", "owner_id"],
        settings.embedding_batch_size,
    ):
        remaining = None if max_chunks is None else max_chunks - already_found - found
        if remaining is not None and remaining <= 0:
            break
        if remaining is not None:
            rows = rows[:remaining]
        if model is not None and target is not None:
            for row in rows:
                row["owner_id"] = map_owner(
                    row.get("owner_id"),
                    owner_mapping,
                    require_owner_mapping,
                )
        found += len(rows)
        if model is not None and target is not None and rows:
            vectors = model.embed_texts(
                [row["text"] for row in rows],
                "RETRIEVAL_DOCUMENT",
                stage="azure_document_index_migration",
            )
            target.insert(rows, vectors)
    return found


def _migrate_research(
    client: MilvusClient,
    settings: Settings,
    model: RagService | None,
    target: AzureAIResearchStore | None,
    max_chunks: int | None,
    already_found: int,
) -> int:
    collection = settings.research_milvus_collection
    if not client.has_collection(collection):
        raise ValueError(f"Source Milvus collection '{collection}' does not exist")
    client.load_collection(collection)
    found = 0
    for rows in _iter_rows(
        client,
        collection,
        ["id", "workspace_id", "source_id", "text"],
        settings.embedding_batch_size,
    ):
        remaining = None if max_chunks is None else max_chunks - already_found - found
        if remaining is not None and remaining <= 0:
            break
        if remaining is not None:
            rows = rows[:remaining]
        found += len(rows)
        if model is not None and target is not None and rows:
            vectors = model.embed_texts(
                [row["text"] for row in rows],
                "RETRIEVAL_DOCUMENT",
                stage="azure_research_index_migration",
            )
            by_workspace: dict[str, list[tuple[dict, list[float]]]] = defaultdict(list)
            for row, vector in zip(rows, vectors, strict=True):
                by_workspace[row["workspace_id"]].append((row, vector))
            for workspace_id, pairs in by_workspace.items():
                target.upsert_evidence(
                    workspace_id=UUID(workspace_id),
                    spans=[
                        {
                            "id": row["id"],
                            "source_id": row["source_id"],
                            "text": row["text"],
                        }
                        for row, _ in pairs
                    ],
                    vectors=[vector for _, vector in pairs],
                )
    return found


def migrate(
    collection: str,
    max_chunks: int | None,
    execute: bool,
    owner_mapping_path: str | None = None,
) -> dict[str, int]:
    settings = get_settings()
    if settings.vector_store_backend != "azure_ai_search":
        raise ValueError("Set VECTOR_STORE_BACKEND=azure_ai_search for vector migration")
    if settings.model_provider != "azure_openai":
        raise ValueError("Set MODEL_PROVIDER=azure_openai to re-embed with the Azure model")
    owner_mapping = load_owner_mapping(owner_mapping_path)
    client = MilvusClient(
        uri=settings.milvus_uri,
        **({"token": settings.milvus_token} if settings.milvus_token else {}),
    )
    model = None
    document_target = None
    research_target = None
    try:
        if execute:
            document_target = (
                create_document_vector_store(settings)
                if collection in {"documents", "both"}
                else None
            )
            research_target = (
                create_research_vector_store(settings)
                if collection in {"research", "both"}
                else None
            )
            model = RagService(settings, document_target or research_target)
        totals = {}
        if collection in {"documents", "both"}:
            totals["documents"] = _migrate_documents(
                client,
                settings,
                model,
                document_target,
                max_chunks,
                already_found=0,
                owner_mapping=owner_mapping,
                require_owner_mapping=settings.identity_provider == "entra_id",
            )
        if collection in {"research", "both"}:
            totals["research"] = _migrate_research(
                client,
                settings,
                model,
                research_target,
                max_chunks,
                already_found=sum(totals.values()),
            )
        return totals
    finally:
        client.close()
        if model is not None:
            model.client.close()
        for store in (document_target, research_target):
            if store is not None:
                store.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Re-embed Milvus text with Azure OpenAI and copy it to Azure AI Search. "
            "This is dry-run by default and never deletes source vectors."
        )
    )
    parser.add_argument(
        "--collection",
        choices=("documents", "research", "both"),
        default="documents",
    )
    parser.add_argument("--max-chunks", type=int)
    parser.add_argument(
        "--owner-mapping",
        help="CSV with source_sub,target_sub columns for Cognito-to-Entra owner IDs.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Re-embed and write to Azure AI Search; otherwise only count source rows.",
    )
    args = parser.parse_args(argv)
    if args.max_chunks is not None and args.max_chunks <= 0:
        parser.error("--max-chunks must be positive")
    logging.basicConfig(level=logging.INFO)
    try:
        totals = migrate(
            args.collection,
            args.max_chunks,
            args.execute,
            owner_mapping_path=args.owner_mapping,
        )
    except (OSError, ValueError) as error:
        logger.error("Vector migration failed: %s", error)
        return 1
    logger.info(
        "Milvus to Azure AI Search %s: %s",
        "reindex" if args.execute else "dry run",
        ", ".join(f"{name}={count}" for name, count in totals.items()),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
