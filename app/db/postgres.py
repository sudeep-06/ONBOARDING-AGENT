"""Optional PostgreSQL + pgvector adapter for multi-instance cloud deployments."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.core.exceptions import ExternalServiceError
from app.rag.chunker import CodeChunk
from app.schemas.models import SearchResult


def _import_psycopg() -> Any:
    try:
        import psycopg  # type: ignore[import-not-found]

        return psycopg
    except ImportError as exc:
        raise ExternalServiceError(
            "PostgreSQL/pgvector backend requires `psycopg[binary]`. "
            "Install it or keep DB_BACKEND=sqlite and VECTOR_BACKEND=faiss."
        ) from exc


class PgVectorStore:
    """pgvector-backed VectorStore using cosine distance (`<=>`)."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    def save(self, repo_id: str, chunks: list[CodeChunk], vectors: np.ndarray) -> int:
        psycopg = _import_psycopg()
        if not chunks or vectors.size == 0:
            return 0
        matrix = np.asarray(vectors, dtype=np.float32)
        with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM code_embeddings WHERE repo_id = %s", (repo_id,))
            rows = [
                (
                    chunk.chunk_id,
                    repo_id,
                    chunk.file_path,
                    chunk.start_line,
                    chunk.end_line,
                    chunk.language,
                    chunk.symbol_name,
                    chunk.text,
                    "[" + ",".join(f"{float(v):.6f}" for v in matrix[i]) + "]",
                )
                for i, chunk in enumerate(chunks)
            ]
            cur.executemany(
                """
                INSERT INTO code_embeddings (
                    chunk_id, repo_id, file_path, start_line, end_line,
                    language, symbol_name, snippet, embedding
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                """,
                rows,
            )
            conn.commit()
        return len(chunks)

    def exists(self, repo_id: str) -> bool:
        psycopg = _import_psycopg()
        with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM code_embeddings WHERE repo_id = %s LIMIT 1",
                (repo_id,),
            )
            return cur.fetchone() is not None

    def search(
        self,
        repo_id: str,
        query_vector: np.ndarray,
        *,
        top_k: int = 6,
    ) -> list[SearchResult]:
        psycopg = _import_psycopg()
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        vec_literal = "[" + ",".join(f"{float(v):.6f}" for v in q) + "]"
        with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT chunk_id, file_path, start_line, end_line, language, symbol_name,
                       snippet, 1 - (embedding <=> %s::vector) AS score
                FROM code_embeddings
                WHERE repo_id = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (vec_literal, repo_id, vec_literal, top_k),
            )
            rows = cur.fetchall()
        return [
            SearchResult(
                chunk_id=str(row[0]),
                file_path=str(row[1]),
                start_line=int(row[2]),
                end_line=int(row[3]),
                language=str(row[4]),
                symbol_name=str(row[5]) if row[5] is not None else None,
                snippet=str(row[6]),
                score=round(float(row[7]), 4),
            )
            for row in rows
        ]

    def delete(self, repo_id: str) -> None:
        psycopg = _import_psycopg()
        with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM code_embeddings WHERE repo_id = %s", (repo_id,))
            conn.commit()
