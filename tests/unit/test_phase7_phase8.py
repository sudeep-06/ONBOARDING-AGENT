"""Unit tests for Phase 7 (RAG & FAISS) and Phase 8 (LLM layer & Markdown docs)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pytest
from pydantic import BaseModel

from app.analysis.pipeline import AnalysisPipeline
from app.config import Settings
from app.core.exceptions import LLMOutputError
from app.db.sqlite import SQLiteStore
from app.db.vector_store import FAISSVectorStore
from app.docs.generator import DocumentationGenerator
from app.ingestion.scanner import ScannedFile
from app.llm.base import parse_structured_json
from app.llm.ollama_provider import OllamaProvider
from app.llm.openrouter_provider import OpenRouterProvider
from app.llm.qa_service import QAService, extract_citations_from_text
from app.rag.chunker import chunk_repository
from app.rag.retriever import CodeRetriever
from app.schemas.models import Citation, DocType, FileRecord, RepoMetadata, SymbolRecord


class _HashEmbedder:
    """Deterministic lightweight embedder for fast, offline unit tests."""

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in text.lower().split():
                idx = hash(word) % self.dim
                vecs[i, idx] += 1.0
            norm = float(np.linalg.norm(vecs[i]))
            if norm > 0:
                vecs[i] /= norm
        return vecs


class _FakeLLM:
    provider_name = "ollama"
    model_name = "fake-model"

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        assert "<repository_code" in user_prompt
        return "Routing is handled in `app/main.py:1-5` and math in `app/service.py:1-2`."


class _SummarySchema(BaseModel):
    title: str
    modules: list[str]


def _make_settings(tmp_path: Path) -> Settings:
    settings = Settings(
        repomind_data_dir=tmp_path / "data",
        repomind_temp_dir=tmp_path / "tmp_repos",
        openrouter_api_key="test-or-key",
    )
    settings.ensure_directories()
    return settings


def test_chunker_faiss_and_citation_verification(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    store = SQLiteStore(settings.sqlite_db_path)
    vec_store = FAISSVectorStore(settings.faiss_dir)
    retriever = CodeRetriever(store, vec_store, _HashEmbedder())

    repo_id = "repo_rag_1"
    store.upsert_repository(
        RepoMetadata(
            repo_id=repo_id,
            owner="acme",
            name="rag-demo",
            canonical_url="https://github.com/acme/rag-demo",
        )
    )
    files = [
        FileRecord(path="app/main.py", extension=".py", language="Python", line_count=10),
        FileRecord(path="app/service.py", extension=".py", language="Python", line_count=6),
    ]
    store.replace_files(repo_id, files)

    scanned = [
        ScannedFile(
            record=files[0],
            content="def health_check():\n    return {'status': 'ok'}\n",
        ),
        ScannedFile(
            record=files[1],
            content="def calculate_tax(amount):\n    return amount * 0.2\n",
        ),
    ]
    symbols = [
        SymbolRecord(
            file_path="app/main.py",
            name="health_check",
            kind="function",
            start_line=1,
            end_line=2,
        )
    ]

    chunks = chunk_repository(scanned, symbols)
    assert len(chunks) >= 2

    count = retriever.index_repository(repo_id, scanned, symbols)
    assert count == len(chunks)
    assert vec_store.exists(repo_id) is True

    results = retriever.search(repo_id, "health_check status", top_k=2)
    assert len(results) == 2
    assert results[0].file_path in {"app/main.py", "app/service.py"}

    checked = retriever.verify_citations(
        repo_id,
        [
            Citation(file_path="app/main.py", start_line=1, end_line=2),
            Citation(file_path="app/main.py", start_line=99, end_line=105),
            Citation(file_path="missing/file.py", start_line=1, end_line=2),
        ],
    )
    assert checked[0].verified is True
    assert checked[1].verified is False
    assert checked[2].verified is False

    vec_store.delete(repo_id)
    assert vec_store.exists(repo_id) is False


def test_parse_structured_json_and_citation_extractor() -> None:
    raw = 'Here is the result:\n```json\n{"title": "RepoMind", "modules": ["api", "rag"]}\n```'
    parsed = parse_structured_json(raw, _SummarySchema)
    assert parsed.title == "RepoMind"
    assert parsed.modules == ["api", "rag"]

    with pytest.raises(LLMOutputError):
        parse_structured_json("not json at all", _SummarySchema)

    cites = extract_citations_from_text("See `app/main.py:10-20` and `src/app.ts:4`.")
    assert len(cites) == 2
    assert (cites[0].file_path, cites[0].start_line, cites[0].end_line) == ("app/main.py", 10, 20)


async def test_ollama_and_openrouter_providers(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    ollama = OllamaProvider(settings)

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        return httpx.Response(200, json={"message": {"content": "Hello from Ollama"}})

    reply = await ollama.generate(
        "sys", "user", transport=httpx.MockTransport(ollama_handler)
    )
    assert reply == "Hello from Ollama"

    openrouter = OpenRouterProvider(settings)

    def or_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/chat/completions"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Hello from OpenRouter"}}]},
        )

    or_reply = await openrouter.generate(
        "sys", "user", transport=httpx.MockTransport(or_handler)
    )
    assert or_reply == "Hello from OpenRouter"


async def test_qa_service_and_doc_generator_export(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    store = SQLiteStore(settings.sqlite_db_path)
    vec_store = FAISSVectorStore(settings.faiss_dir)
    retriever = CodeRetriever(store, vec_store, _HashEmbedder())
    pipeline = AnalysisPipeline(settings, store)

    repo_dir = tmp_path / "fixture"
    (repo_dir / "app").mkdir(parents=True)
    (repo_dir / "app" / "service.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8"
    )
    (repo_dir / "app" / "main.py").write_text(
        "from fastapi import FastAPI\n"
        "from app.service import add\n\n"
        "app = FastAPI()\n"
        "@app.get('/add')\n"
        "def handle_add():\n"
        "    return {'sum': add(1, 2)}\n",
        encoding="utf-8",
    )

    meta = RepoMetadata(
        repo_id="docrepo1",
        owner="acme",
        name="calc",
        canonical_url="https://github.com/acme/calc",
    )
    pipeline.analyze_local_directory(repo_dir, meta, index_callback=retriever.index_repository)

    qa = QAService(settings, store, retriever)
    ans = await qa.ask(
        "docrepo1",
        "Where is routing implemented?",
        top_k=2,
        provider_instance=_FakeLLM(),
    )
    assert ans.citations
    assert all(c.verified for c in ans.citations)
    assert len(store.get_qa_history("docrepo1")) == 1

    gen = DocumentationGenerator(store, pipeline)
    docs = gen.generate_all("docrepo1")
    assert {d.doc_type for d in docs} == set(DocType)
    assert len(store.get_documents("docrepo1")) == 6

    zip_bytes = gen.export_zip("docrepo1")
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = set(zf.namelist())
        assert "project_overview.md" in names
        assert "api_reference.md" in names
        assert len(names) == 6
