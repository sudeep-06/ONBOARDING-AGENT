"""Abstract storage protocol interfaces for metadata, vectors, and artifacts."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from app.rag.chunker import CodeChunk
from app.schemas.models import RepoMetadata, SearchResult


class MetadataStore(Protocol):
    """Protocol implemented by SQLiteStore and PostgresStore."""

    def upsert_repository(self, repo: RepoMetadata) -> None: ...

    def get_repository(self, repo_id: str) -> RepoMetadata | None: ...

    def list_repositories(self, *, owner_id: str | None = None) -> list[RepoMetadata]: ...

    def delete_repository(self, repo_id: str) -> bool: ...


class VectorStore(Protocol):
    """Protocol implemented by FAISSVectorStore and PgVectorStore."""

    def save(self, repo_id: str, chunks: list[CodeChunk], vectors: np.ndarray) -> int: ...

    def exists(self, repo_id: str) -> bool: ...

    def search(
        self,
        repo_id: str,
        query_vector: np.ndarray,
        *,
        top_k: int = 6,
    ) -> list[SearchResult]: ...

    def delete(self, repo_id: str) -> None: ...


class ObjectStorage(Protocol):
    """Protocol implemented by LocalObjectStorage and S3ObjectStorage."""

    def put_bytes(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> str: ...

    def get_bytes(self, key: str) -> bytes | None: ...

    def delete(self, key: str) -> None: ...
