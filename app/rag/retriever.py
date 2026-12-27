"""Semantic retriever and source-citation verifier backed by FAISS + SQLite."""

from __future__ import annotations

from app.db.sqlite import SQLiteStore
from app.db.vector_store import FAISSVectorStore
from app.ingestion.scanner import ScannedFile
from app.rag.chunker import chunk_repository
from app.rag.embeddings import EmbeddingProvider
from app.schemas.models import Citation, SearchResult, SymbolRecord


class CodeRetriever:
    """Indexes repository chunks into FAISS and retrieves grounded code references."""

    def __init__(
        self,
        store: SQLiteStore,
        vector_store: FAISSVectorStore,
        embedder: EmbeddingProvider,
    ) -> None:
        self.store = store
        self.vector_store = vector_store
        self.embedder = embedder

    def index_repository(
        self,
        repo_id: str,
        scanned_files: list[ScannedFile],
        symbols: list[SymbolRecord],
    ) -> int:
        """Chunk, embed, and persist a repository's source code into FAISS."""
        chunks = chunk_repository(scanned_files, symbols)
        if not chunks:
            return 0
        texts = [
            f"File: {c.file_path}\nSymbol: {c.symbol_name or 'module'}\n{c.text}" for c in chunks
        ]
        vectors = self.embedder.embed_texts(texts)
        return self.vector_store.save(repo_id, chunks, vectors)

    def search(self, repo_id: str, query: str, *, top_k: int = 6) -> list[SearchResult]:
        """Run semantic similarity search over an indexed repository."""
        if not self.vector_store.exists(repo_id):
            return []
        query_vec = self.embedder.embed_texts([query])
        return self.vector_store.search(repo_id, query_vec, top_k=top_k)

    def verify_citations(self, repo_id: str, citations: list[Citation]) -> list[Citation]:
        """Verify that every cited file path and line range exists in the indexed repo."""
        files = {f.path: f for f in self.store.get_files(repo_id)}
        verified: list[Citation] = []
        for cite in citations:
            file_rec = files.get(cite.file_path)
            if file_rec is None:
                verified.append(
                    cite.model_copy(
                        update={"verified": False, "reason": "File not found in indexed repository"}
                    )
                )
                continue
            max_line = max(1, file_rec.line_count)
            if cite.start_line < 1 or cite.end_line < cite.start_line or cite.start_line > max_line:
                verified.append(
                    cite.model_copy(
                        update={
                            "verified": False,
                            "reason": f"Line range outside file bounds (1-{max_line})",
                        }
                    )
                )
                continue
            clamped_end = min(cite.end_line, max_line)
            verified.append(
                cite.model_copy(
                    update={"end_line": clamped_end, "verified": True, "reason": "Verified"}
                )
            )
        return verified
