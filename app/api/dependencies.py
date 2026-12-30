"""Dependency container wiring RepoMind backend services cleanly."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from app.analysis.pipeline import AnalysisPipeline
from app.config import Settings, get_settings
from app.core.security import RedisSlidingWindowRateLimiter, SlidingWindowRateLimiter
from app.db.object_storage import LocalObjectStorage, S3ObjectStorage
from app.db.sqlite import SQLiteStore
from app.db.vector_store import FAISSVectorStore
from app.docs.generator import DocumentationGenerator
from app.llm.qa_service import QAService
from app.rag.embeddings import (
    CachedEmbedder,
    EmbeddingCache,
    EmbeddingProvider,
    SentenceTransformerEmbedder,
)
from app.rag.retriever import CodeRetriever


@dataclass
class ServiceContainer:
    """Holds shared service instances for both FastAPI and embedded Streamlit modes."""

    settings: Settings
    store: SQLiteStore
    vector_store: FAISSVectorStore
    embedder: EmbeddingProvider
    retriever: CodeRetriever
    pipeline: AnalysisPipeline
    qa_service: QAService
    doc_generator: DocumentationGenerator
    rate_limiter: SlidingWindowRateLimiter | RedisSlidingWindowRateLimiter
    object_storage: object | None = None
    job_queue: object | None = None


def build_services(
    settings: Settings | None = None,
    *,
    embedder: EmbeddingProvider | None = None,
) -> ServiceContainer:
    from app.workers.queue import JobQueue

    cfg = settings or get_settings()
    cfg.ensure_directories()
    store = SQLiteStore(cfg.sqlite_db_path)
    vector_store = FAISSVectorStore(cfg.faiss_dir)
    if cfg.storage_backend == "s3" and cfg.s3_bucket:
        object_storage: object = S3ObjectStorage(
            bucket=cfg.s3_bucket, endpoint_url=cfg.s3_endpoint_url
        )
    else:
        object_storage = LocalObjectStorage(cfg.repomind_data_dir / "artifacts")
    base_emb: EmbeddingProvider = embedder or SentenceTransformerEmbedder(cfg)
    cache = EmbeddingCache(cfg.repomind_data_dir / "embedding_cache.db")
    emb: EmbeddingProvider = CachedEmbedder(
        base_emb,
        cache,
        model_name=getattr(base_emb, "model_name", cfg.embedding_model),
        batch_size=cfg.embedding_batch_size,
    )
    retriever = CodeRetriever(store, vector_store, emb)
    pipeline = AnalysisPipeline(cfg, store)
    qa_service = QAService(cfg, store, retriever)
    doc_generator = DocumentationGenerator(store, pipeline)
    rate_limiter: SlidingWindowRateLimiter | RedisSlidingWindowRateLimiter = (
        RedisSlidingWindowRateLimiter(
            cfg.repomind_rate_limit_per_minute,
            window_seconds=60,
            redis_url=cfg.redis_url,
        )
        if cfg.redis_url
        else SlidingWindowRateLimiter(
            max_requests=cfg.repomind_rate_limit_per_minute, window_seconds=60
        )
    )
    container = ServiceContainer(
        settings=cfg,
        store=store,
        vector_store=vector_store,
        embedder=emb,
        retriever=retriever,
        pipeline=pipeline,
        qa_service=qa_service,
        doc_generator=doc_generator,
        rate_limiter=rate_limiter,
        object_storage=object_storage,
    )
    container.job_queue = JobQueue(container)
    return container


@lru_cache(maxsize=1)
def get_services() -> ServiceContainer:
    return build_services()
