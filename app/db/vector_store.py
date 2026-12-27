"""Local FAISS vector store with JSON metadata sidecar per repository."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import faiss
import numpy as np

from app.core.security import safe_resolve_within
from app.rag.chunker import CodeChunk
from app.schemas.models import SearchResult


class FAISSVectorStore:
    """Persists and queries normalized cosine-similarity FAISS indexes locally."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir.resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _repo_dir(self, repo_id: str) -> Path:
        return safe_resolve_within(self.base_dir, self.base_dir / repo_id)

    def save(self, repo_id: str, chunks: list[CodeChunk], vectors: np.ndarray) -> int:
        """Build and save a FAISS IndexFlatIP alongside chunk metadata."""
        repo_dir = self._repo_dir(repo_id)
        if repo_dir.exists():
            shutil.rmtree(repo_dir, ignore_errors=True)
        repo_dir.mkdir(parents=True, exist_ok=True)

        if not chunks or vectors.size == 0:
            return 0

        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            raise ValueError("Embedding vector count must match chunk count.")

        faiss.normalize_L2(matrix)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)

        faiss.write_index(index, str(repo_dir / "index.faiss"))
        meta = [
            {
                "chunk_id": c.chunk_id,
                "file_path": c.file_path,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "language": c.language,
                "symbol_name": c.symbol_name,
                "text": c.text,
            }
            for c in chunks
        ]
        (repo_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        return len(chunks)

    def exists(self, repo_id: str) -> bool:
        repo_dir = self._repo_dir(repo_id)
        return (repo_dir / "index.faiss").exists() and (repo_dir / "metadata.json").exists()

    def search(
        self,
        repo_id: str,
        query_vector: np.ndarray,
        *,
        top_k: int = 6,
    ) -> list[SearchResult]:
        """Return top-k semantically similar code chunks for `query_vector`."""
        repo_dir = self._repo_dir(repo_id)
        index_path = repo_dir / "index.faiss"
        meta_path = repo_dir / "metadata.json"
        if not index_path.exists() or not meta_path.exists():
            return []

        index = faiss.read_index(str(index_path))
        metadata: list[dict[str, object]] = json.loads(meta_path.read_text(encoding="utf-8"))
        if not metadata:
            return []

        q = np.asarray(query_vector, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        faiss.normalize_L2(q)

        k = min(top_k, len(metadata))
        scores, indices = index.search(q, k)

        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx < 0 or idx >= len(metadata):
                continue
            item = metadata[int(idx)]
            results.append(
                SearchResult(
                    chunk_id=str(item["chunk_id"]),
                    file_path=str(item["file_path"]),
                    start_line=int(item["start_line"]),
                    end_line=int(item["end_line"]),
                    symbol_name=(
                        str(item["symbol_name"]) if item.get("symbol_name") is not None else None
                    ),
                    language=str(item.get("language", "Unknown")),
                    score=round(float(score), 4),
                    snippet=str(item["text"]),
                )
            )
        return results

    def delete(self, repo_id: str) -> None:
        repo_dir = self._repo_dir(repo_id)
        if repo_dir.exists():
            shutil.rmtree(repo_dir, ignore_errors=True)
