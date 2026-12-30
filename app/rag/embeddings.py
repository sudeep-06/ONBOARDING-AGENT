"""Lazy-loaded local embeddings with batched calls and SHA-256 content-hash caching."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from app.config import Settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class EmbeddingProvider(Protocol):
    """Protocol implemented by local or test embedding providers."""

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return an L2-normalized float32 matrix of shape (len(texts), dim)."""
        ...


class EmbeddingCache:
    """Thread-safe SQLite content-hash cache storing float32 embedding vectors."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embedding_cache (
                    content_hash TEXT PRIMARY KEY,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL
                )
                """
            )
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=30.0)

    def get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        if not keys:
            return {}
        found: dict[str, np.ndarray] = {}
        chunk_size = 500
        with self._lock, self._connect() as conn:
            for start in range(0, len(keys), chunk_size):
                batch = keys[start : start + chunk_size]
                placeholders = ",".join("?" for _ in batch)
                rows = conn.execute(
                    f"SELECT content_hash, dim, vector FROM embedding_cache "  # noqa: S608
                    f"WHERE content_hash IN ({placeholders})",
                    batch,
                ).fetchall()
                for key, dim, blob in rows:
                    found[str(key)] = np.frombuffer(blob, dtype=np.float32, count=int(dim)).copy()
        return found

    def put_many(self, items: dict[str, np.ndarray]) -> None:
        if not items:
            return
        rows = [
            (key, int(vec.shape[0]), np.asarray(vec, dtype=np.float32).tobytes())
            for key, vec in items.items()
        ]
        with self._lock, self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO embedding_cache (content_hash, dim, vector)
                VALUES (?, ?, ?)
                """,
                rows,
            )
            conn.commit()


class CachedEmbedder:
    """Wraps an EmbeddingProvider with batched miss execution and content-hash caching."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        cache: EmbeddingCache,
        *,
        model_name: str = "default",
        batch_size: int = 32,
    ) -> None:
        self.provider = provider
        self.cache = cache
        self.model_name = model_name
        self.batch_size = max(1, batch_size)
        self.last_hits = 0
        self.last_misses = 0

    def _hash_key(self, text: str) -> str:
        raw = f"{self.model_name}\0{text}".encode("utf-8", errors="ignore")
        return hashlib.sha256(raw).hexdigest()

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            self.last_hits = 0
            self.last_misses = 0
            return np.zeros((0, 0), dtype=np.float32)

        keys = [self._hash_key(t) for t in texts]
        unique_keys = list(dict.fromkeys(keys))
        cached = self.cache.get_many(unique_keys)

        missing_keys: list[str] = []
        missing_texts: list[str] = []
        seen_missing: set[str] = set()
        for key, text in zip(keys, texts, strict=True):
            if key not in cached and key not in seen_missing:
                seen_missing.add(key)
                missing_keys.append(key)
                missing_texts.append(text)

        self.last_hits = len(keys) - len(missing_keys)
        self.last_misses = len(missing_keys)

        if missing_texts:
            new_entries: dict[str, np.ndarray] = {}
            for start in range(0, len(missing_texts), self.batch_size):
                batch_texts = missing_texts[start : start + self.batch_size]
                batch_keys = missing_keys[start : start + self.batch_size]
                vectors = np.asarray(self.provider.embed_texts(batch_texts), dtype=np.float32)
                for key, vec in zip(batch_keys, vectors, strict=True):
                    cached[key] = vec
                    new_entries[key] = vec
            self.cache.put_many(new_entries)

        return np.vstack([cached[k] for k in keys]).astype(np.float32, copy=False)


class SentenceTransformerEmbedder:
    """CPU-friendly wrapper around `sentence-transformers` with lazy model loading."""

    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.embedding_model
        self.batch_size = settings.embedding_batch_size
        self._model: Any = None
        self._lock = threading.Lock()

    def _load_model(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    logger.info("Loading local embedding model: %s", self.model_name)
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        model = self._load_model()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)
