from unittest.mock import patch

from app.core.config import Settings
from app.stores.document_storage import AzureBlobDocumentStorage, create_document_storage


def test_azure_blob_storage_uploads_pdf_with_content_type():
    with patch("azure.storage.blob.BlobServiceClient") as client_factory:
        storage = AzureBlobDocumentStorage(
            "https://account.blob.core.windows.net",
            "documents",
            connection_string="UseDevelopmentStorage=true",
        )

        key = storage.save("document-1", b"%PDF-test")
        storage.close()

    assert key == "document-1.pdf"
    container_client = (
        client_factory.from_connection_string.return_value.get_container_client.return_value
    )
    container_client.upload_blob.assert_called_once()
    upload = container_client.upload_blob
    assert upload.call_args.kwargs["name"] == "document-1.pdf"
    assert upload.call_args.kwargs["overwrite"] is True
    assert upload.call_args.kwargs["content_settings"].content_type == "application/pdf"
    client_factory.from_connection_string.return_value.close.assert_called_once()


def test_storage_factory_selects_azure_blob_from_configuration():
    settings = Settings(
        document_storage_backend="azure_blob",
        azure_storage_account_url="https://account.blob.core.windows.net",
        azure_storage_container="documents",
        azure_storage_connection_string="UseDevelopmentStorage=true",
        _env_file=None,
    )

    with patch("azure.storage.blob.BlobServiceClient"):
        storage = create_document_storage(settings)

    assert isinstance(storage, AzureBlobDocumentStorage)
