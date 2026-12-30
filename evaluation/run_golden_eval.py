"""Run the 50-question golden onboarding retrieval evaluation against 3 public repos."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from app.analysis.pipeline import AnalysisPipeline
from app.config import Settings
from app.db.sqlite import SQLiteStore
from app.db.vector_store import FAISSVectorStore
from app.rag.retriever import CodeRetriever
from app.schemas.models import Citation, RepoMetadata
from evaluation.evaluator import citation_verification_rate, precision_at_k

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOP_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "are",
        "how",
        "does",
        "where",
        "what",
        "with",
        "from",
        "that",
        "this",
        "into",
        "like",
        "such",
        "defined",
        "implemented",
        "located",
    }
)


class OllamaEmbedder:
    """Calls local Ollama `/api/embed` endpoint (e.g., `nomic-embed-text:latest`)."""

    def __init__(self, model: str, base_url: str = "http://127.0.0.1:11434") -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        vectors: list[list[float]] = []
        batch_size = 32
        with httpx.Client(timeout=120.0) as client:
            for idx in range(0, len(texts), batch_size):
                batch = [t[:2000] for t in texts[idx : idx + batch_size]]
                resp = client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.model, "input": batch},
                )
                resp.raise_for_status()
                data = resp.json()
                vectors.extend(data["embeddings"])
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms


class LexicalHashEmbedder:
    """Deterministic bag-of-tokens hash embedder fallback (zero external deps)."""

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            normalized = text.lower().replace("/", " ").replace(".", " ")
            for tok in _TOKEN_RE.findall(normalized):
                if len(tok) < 2 or tok in _STOP_WORDS:
                    continue
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
                idx = int.from_bytes(digest, "big") % self.dim
                vecs[i, idx] += 1.0
            norm = float(np.linalg.norm(vecs[i]))
            if norm > 0:
                vecs[i] /= norm
        return vecs


def recall_at_k(retrieved_paths: list[str], expected_files: set[str], *, k: int = 5) -> float:
    """Fraction of expected files retrieved within the top-K unique file paths."""
    if not expected_files:
        return 0.0
    top_unique = set(retrieved_paths[:k])
    return round(len(top_unique & expected_files) / len(expected_files), 4)


def run_evaluation(
    dataset_path: Path,
    repos_dir: Path,
    *,
    embedder_mode: str = "auto",
    ollama_model: str = "nomic-embed-text:latest",
    top_k: int = 5,
) -> dict[str, Any]:
    questions: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in questions:
        by_repo[str(item["repo"])].append(item)

    if embedder_mode == "ollama":
        embedder: Any = OllamaEmbedder(ollama_model)
        embedder_label = f"ollama:{ollama_model}"
    elif embedder_mode == "lexical":
        embedder = LexicalHashEmbedder()
        embedder_label = "lexical-hash-1024"
    else:
        try:
            probe = OllamaEmbedder(ollama_model)
            probe.embed_texts(["health check"])
            embedder = probe
            embedder_label = f"ollama:{ollama_model}"
        except Exception:
            embedder = LexicalHashEmbedder()
            embedder_label = "lexical-hash-1024"

    t_start = time.perf_counter()
    per_repo_stats: dict[str, dict[str, Any]] = {}
    all_recall: list[float] = []
    all_precision: list[float] = []
    all_cite_acc: list[float] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        settings = Settings(
            repomind_data_dir=tmp_path / "data",
            repomind_temp_dir=tmp_path / "tmp_repos",
            auth_required=False,
        )
        settings.ensure_directories()
        store = SQLiteStore(settings.sqlite_db_path)
        vec_store = FAISSVectorStore(settings.faiss_dir)
        retriever = CodeRetriever(store, vec_store, embedder)
        pipeline = AnalysisPipeline(settings, store)

        for repo_name, items in sorted(by_repo.items()):
            repo_path = repos_dir / repo_name
            if not repo_path.exists():
                raise FileNotFoundError(f"Expected cloned repo at {repo_path}")

            repo_url = str(items[0]["repo_url"])
            owner, name = repo_url.rstrip("/").split("/")[-2:]
            meta = RepoMetadata(
                repo_id=repo_name,
                owner=owner,
                name=name,
                canonical_url=repo_url,
            )
            t_repo = time.perf_counter()
            summary = pipeline.analyze_local_directory(
                repo_path, meta, index_callback=retriever.index_repository
            )
            repo_ms = int((time.perf_counter() - t_repo) * 1000)

            recalls: list[float] = []
            precisions: list[float] = []
            cite_rates: list[float] = []

            for q in items:
                expected = set(q["expected_files"])
                results = retriever.search(repo_name, str(q["question"]), top_k=top_k)
                retrieved_paths = [r.file_path for r in results]
                rec = recall_at_k(retrieved_paths, expected, k=top_k)
                prec = precision_at_k(results, expected, k=top_k)
                citations = [
                    Citation(
                        file_path=r.file_path,
                        start_line=r.start_line,
                        end_line=r.end_line,
                    )
                    for r in results
                ]
                verified = retriever.verify_citations(repo_name, citations)
                cite_acc = citation_verification_rate(verified)

                recalls.append(rec)
                precisions.append(prec)
                cite_rates.append(cite_acc)

            all_recall.extend(recalls)
            all_precision.extend(precisions)
            all_cite_acc.extend(cite_rates)
            per_repo_stats[f"{owner}/{name}"] = {
                "questions": len(items),
                "files_analyzed": summary.repo.total_files,
                "indexed_chunks": summary.repo.indexed_chunks,
                "index_time_ms": repo_ms,
                "recall_at_5": round(sum(recalls) / len(recalls), 4),
                "precision_at_5": round(sum(precisions) / len(precisions), 4),
                "citation_accuracy": round(sum(cite_rates) / len(cite_rates), 4),
            }

    total_ms = int((time.perf_counter() - t_start) * 1000)
    return {
        "embedder": embedder_label,
        "top_k": top_k,
        "total_questions": len(questions),
        "total_time_ms": total_ms,
        "overall": {
            "recall_at_5": round(sum(all_recall) / len(all_recall), 4),
            "precision_at_5": round(sum(all_precision) / len(all_precision), 4),
            "citation_accuracy": round(sum(all_cite_acc) / len(all_cite_acc), 4),
        },
        "per_repo": per_repo_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RepoMind 50-question golden retrieval eval.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evaluation/golden_dataset.json"),
    )
    parser.add_argument(
        "--repos-dir",
        type=Path,
        default=Path("/tmp/repomind_golden_repos"),  # noqa: S108
    )
    parser.add_argument(
        "--embedder",
        choices=["auto", "ollama", "lexical"],
        default="auto",
    )
    parser.add_argument("--ollama-model", default="nomic-embed-text:latest")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    report = run_evaluation(
        args.dataset,
        args.repos_dir,
        embedder_mode=args.embedder,
        ollama_model=args.ollama_model,
        top_k=args.top_k,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
