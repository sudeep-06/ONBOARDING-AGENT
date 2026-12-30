"""Object storage adapters: local filesystem (default) and optional S3-compatible."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.exceptions import ExternalServiceError
from app.core.security import safe_resolve_within


class LocalObjectStorage:
    """Stores exported documentation bundles and artifacts on local disk safely."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir.resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        clean_key = key.lstrip("/")
        return safe_resolve_within(self.base_dir, self.base_dir / clean_key)

    def put_bytes(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",  # noqa: ARG002
    ) -> str:
        target = self._resolve(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return str(target)

    def get_bytes(self, key: str) -> bytes | None:
        target = self._resolve(key)
        if not target.exists():
            return None
        return target.read_bytes()

    def delete(self, key: str) -> None:
        target = self._resolve(key)
        if target.exists():
            target.unlink()


class S3ObjectStorage:
    """Optional S3-compatible adapter (MinIO, Cloudflare R2, AWS S3) via boto3."""

    def __init__(
        self,
        *,
        bucket: str,
        endpoint_url: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.bucket = bucket
        self.endpoint_url = endpoint_url
        if client is not None:
            self._client = client
        else:
            try:
                import boto3  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ExternalServiceError(
                    "S3 storage requires `boto3`. Install it or set STORAGE_BACKEND=local."
                ) from exc
            self._client = boto3.client("s3", endpoint_url=endpoint_url)

    def put_bytes(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> str:
        self._client.put_object(
            Bucket=self.bucket,
            Key=key.lstrip("/"),
            Body=data,
            ContentType=content_type,
        )
        return f"s3://{self.bucket}/{key.lstrip('/')}"

    def get_bytes(self, key: str) -> bytes | None:
        try:
            resp = self._client.get_object(Bucket=self.bucket, Key=key.lstrip("/"))
            return bytes(resp["Body"].read())
        except Exception:
            return None

    def delete(self, key: str) -> None:
        self._client.delete_object(Bucket=self.bucket, Key=key.lstrip("/"))
