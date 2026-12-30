"""Unit tests for batched embedding calls and content-hash caching."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.rag.embeddings import CachedEmbedder, EmbeddingCache


class _CountingEmbedder:
    """Records every batch passed to embed_texts."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.batches: list[list[str]] = []

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        self.batches.append(list(texts))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            out[i, len(text) % self.dim] = 1.0
        return out


def test_cached_embedder_batches_misses_and_never_reembeds_unchanged(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "embedding_cache.db")
    base = _CountingEmbedder(dim=8)
    cached = CachedEmbedder(base, cache, model_name="test-model", batch_size=2)

    texts = ["alpha", "beta", "gamma", "alpha"]  # 3 unique, 1 duplicate in same call
    vecs1 = cached.embed_texts(texts)
    assert vecs1.shape == (4, 8)
    assert cached.last_misses == 3
    assert cached.last_hits == 1
    assert [len(b) for b in base.batches] == [2, 1]  # batched with batch_size=2

    # Second call with identical chunks: zero provider calls
    base.batches.clear()
    vecs2 = cached.embed_texts(texts)
    assert np.allclose(vecs1, vecs2)
    assert cached.last_misses == 0
    assert cached.last_hits == 4
    assert base.batches == []

    # Incremental call: only the single new chunk is embedded
    vecs3 = cached.embed_texts(["alpha", "delta", "gamma"])
    assert vecs3.shape == (3, 8)
    assert cached.last_misses == 1
    assert cached.last_hits == 2
    assert base.batches == [["delta"]]


def test_cached_embedder_separates_models(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "embedding_cache.db")
    base = _CountingEmbedder(dim=4)
    m1 = CachedEmbedder(base, cache, model_name="model-a", batch_size=4)
    m2 = CachedEmbedder(base, cache, model_name="model-b", batch_size=4)

    m1.embed_texts(["hello"])
    m2.embed_texts(["hello"])
    assert len(base.batches) == 2
