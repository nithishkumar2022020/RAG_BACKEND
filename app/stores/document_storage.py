from pathlib import Path
from typing import Protocol

from app.core.config import Settings


class DocumentStorage(Protocol):
    def save(self, document_id: str, content: bytes) -> str: ...

    def load(self, document_id: str) -> bytes: ...

    def delete(self, document_id: str) -> None: ...

    def presign_download_url(
        self,
        document_id: str,
        filename: str | None = None,
        expires_seconds: int = 900,
    ) -> str | None: ...

    def close(self) -> None: ...


class LocalDocumentStorage:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def _safe_path(self, document_id: str) -> Path:
        safe_id = Path(document_id).name
        if not safe_id or safe_id in {".", ".."}:
            raise ValueError("Invalid document identifier")
        return self.directory / f"{safe_id}.pdf"

    def save(self, document_id: str, content: bytes) -> str:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._safe_path(document_id)
        path.write_bytes(content)
        return path.name

    def load(self, document_id: str) -> bytes:
        path = self._safe_path(document_id)
        if not path.is_file():
            raise FileNotFoundError(f"Stored PDF not found for {document_id}")
        return path.read_bytes()

    def delete(self, document_id: str) -> None:
        path = self._safe_path(document_id)
        path.unlink(missing_ok=True)

    def presign_download_url(
        self,
        document_id: str,
        filename: str | None = None,
        expires_seconds: int = 900,
    ) -> str | None:
        del document_id, filename, expires_seconds
        return None

    def close(self) -> None:
        pass


class R2DocumentStorage:
    def __init__(
        self,
        account_id: str,
        bucket: str,
        access_key_id: str,
        secret_access_key: str,
        prefix: str = "documents",
    ) -> None:
        import boto3
        from botocore.config import Config

        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.client = boto3.client(
            "s3",
            endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
            region_name="auto",
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"},
            ),
        )

    def _object_key(self, document_id: str) -> str:
        safe_id = Path(document_id).name
        if not safe_id or safe_id in {".", ".."}:
            raise ValueError("Invalid document identifier")
        filename = f"{safe_id}.pdf"
        return f"{self.prefix}/{filename}" if self.prefix else filename

    def save(self, document_id: str, content: bytes) -> str:
        key = self._object_key(document_id)
        self.client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=content,
            ContentType="application/pdf",
        )
        return key

    def load(self, document_id: str) -> bytes:
        from botocore.exceptions import ClientError

        key = self._object_key(document_id)
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=key)
            body = response["Body"]
            try:
                return body.read()
            finally:
                body.close()
        except ClientError as error:
            code = error.response.get("Error", {}).get("Code", "")
            if code in {"NoSuchKey", "404", "NotFound"}:
                raise FileNotFoundError(f"Stored PDF not found in R2 for {document_id}") from error
            raise

    def delete(self, document_id: str) -> None:
        key = self._object_key(document_id)
        self.client.delete_object(Bucket=self.bucket, Key=key)

    def presign_download_url(
        self,
        document_id: str,
        filename: str | None = None,
        expires_seconds: int = 900,
    ) -> str | None:
        key = self._object_key(document_id)
        params: dict[str, str] = {"Bucket": self.bucket, "Key": key}
        if filename:
            safe_name = filename.replace('"', "").replace("\r", "").replace("\n", "")
            params["ResponseContentDisposition"] = f'inline; filename="{safe_name}"'
        params["ResponseContentType"] = "application/pdf"
        return self.client.generate_presigned_url(
            "get_object",
            Params=params,
            ExpiresIn=expires_seconds,
        )

    def close(self) -> None:
        self.client.close()


def create_document_storage(settings: Settings) -> DocumentStorage:
    if settings.document_storage_backend == "local":
        return LocalDocumentStorage(settings.data_dir / "documents")

    required = {
        "R2_ACCOUNT_ID": settings.r2_account_id,
        "R2_BUCKET": settings.r2_bucket,
        "R2_ACCESS_KEY_ID": settings.r2_access_key_id,
        "R2_SECRET_ACCESS_KEY": settings.r2_secret_access_key,
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise ValueError(f"Missing R2 configuration: {', '.join(missing)}")
    return R2DocumentStorage(
        settings.r2_account_id,
        settings.r2_bucket,
        settings.r2_access_key_id,
        settings.r2_secret_access_key,
        settings.r2_prefix,
    )
