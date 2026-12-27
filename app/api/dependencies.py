"""Dependency container wiring RepoMind backend services cleanly."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from app.analysis.pipeline import AnalysisPipeline
from app.config import Settings, get_settings
from app.core.security import SlidingWindowRateLimiter
from app.db.sqlite import SQLiteStore
from app.db.vector_store import FAISSVectorStore
from app.docs.generator import DocumentationGenerator
from app.llm.qa_service import QAService
from app.rag.embeddings import EmbeddingProvider, SentenceTransformerEmbedder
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
    rate_limiter: SlidingWindowRateLimiter


def build_services(
    settings: Settings | None = None,
    *,
    embedder: EmbeddingProvider | None = None,
) -> ServiceContainer:
    cfg = settings or get_settings()
    cfg.ensure_directories()
    store = SQLiteStore(cfg.sqlite_db_path)
    vector_store = FAISSVectorStore(cfg.faiss_dir)
    emb: EmbeddingProvider = embedder or SentenceTransformerEmbedder(cfg)
    retriever = CodeRetriever(store, vector_store, emb)
    pipeline = AnalysisPipeline(cfg, store)
    qa_service = QAService(cfg, store, retriever)
    doc_generator = DocumentationGenerator(store, pipeline)
    rate_limiter = SlidingWindowRateLimiter(
        max_requests=cfg.repomind_rate_limit_per_minute, window_seconds=60
    )
    return ServiceContainer(
        settings=cfg,
        store=store,
        vector_store=vector_store,
        embedder=emb,
        retriever=retriever,
        pipeline=pipeline,
        qa_service=qa_service,
        doc_generator=doc_generator,
        rate_limiter=rate_limiter,
    )


@lru_cache(maxsize=1)
def get_services() -> ServiceContainer:
    return build_services()
