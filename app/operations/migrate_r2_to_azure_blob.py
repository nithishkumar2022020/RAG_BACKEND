import argparse
import logging
import sys

from azure.storage.blob import ContentSettings

from app.core.config import get_settings
from app.stores.document_storage import AzureBlobDocumentStorage, R2DocumentStorage

logger = logging.getLogger("azure-storage-migration")


def migrate(max_objects: int | None, execute: bool) -> dict[str, int]:
    settings = get_settings()
    required = (
        settings.r2_account_id,
        settings.r2_bucket,
        settings.r2_access_key_id,
        settings.r2_secret_access_key,
        settings.azure_storage_account_url,
        settings.azure_storage_container,
    )
    if not all(required):
        raise ValueError("Configure both R2 source and Azure Blob destination settings")
    if not (
        settings.azure_storage_connection_string
        or settings.azure_storage_use_managed_identity
    ):
        raise ValueError("Configure Azure Blob credentials before migration")

    source = R2DocumentStorage(
        settings.r2_account_id,
        settings.r2_bucket,
        settings.r2_access_key_id,
        settings.r2_secret_access_key,
        settings.r2_prefix,
    )
    destination = AzureBlobDocumentStorage(
        settings.azure_storage_account_url,
        settings.azure_storage_container,
        settings.azure_storage_connection_string,
        settings.azure_storage_use_managed_identity,
        settings.azure_storage_prefix,
    )
    prefix = f"{settings.r2_prefix.strip('/')}/" if settings.r2_prefix.strip("/") else ""
    paginator = source.client.get_paginator("list_objects_v2")
    totals = {"found": 0, "copied": 0, "skipped": 0}
    try:
        for page in paginator.paginate(Bucket=settings.r2_bucket, Prefix=prefix):
            for item in page.get("Contents", []):
                if max_objects is not None and totals["found"] >= max_objects:
                    return totals
                key = item["Key"]
                totals["found"] += 1
                if not execute:
                    continue
                relative_key = key[len(prefix) :] if prefix else key
                destination_prefix = settings.azure_storage_prefix.strip("/")
                target_key = (
                    f"{destination_prefix}/{relative_key}"
                    if destination_prefix
                    else relative_key
                )
                blob = destination.container.get_blob_client(target_key)
                if blob.exists():
                    totals["skipped"] += 1
                    continue
                response = source.client.get_object(Bucket=settings.r2_bucket, Key=key)
                try:
                    blob.upload_blob(
                        response["Body"],
                        overwrite=False,
                        content_settings=ContentSettings(content_type="application/pdf"),
                    )
                finally:
                    response["Body"].close()
                totals["copied"] += 1
    finally:
        destination.close()
        source.client.close()
    return totals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Copy R2 objects to Azure Blob without deleting the source objects."
    )
    parser.add_argument("--max-objects", type=int)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Perform copies; without this flag, only count matching source objects.",
    )
    args = parser.parse_args(argv)
    if args.max_objects is not None and args.max_objects <= 0:
        parser.error("--max-objects must be positive")
    logging.basicConfig(level=logging.INFO)
    try:
        totals = migrate(args.max_objects, args.execute)
    except (OSError, ValueError) as error:
        logger.error("Migration failed: %s", error)
        return 1
    logger.info(
        "R2 to Azure Blob %s: found=%s copied=%s already_present=%s",
        "copy" if args.execute else "dry run",
        totals["found"],
        totals["copied"],
        totals["skipped"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
