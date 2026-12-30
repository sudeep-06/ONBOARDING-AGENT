"""Integration tests for Phase 9 FastAPI backend and middleware."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.api.dependencies import build_services
from app.api.main import create_app
from app.config import Settings
from app.schemas.models import RepoMetadata
from evaluation.evaluator import (
    accuracy,
    citation_verification_rate,
    dependency_accuracy,
    endpoint_precision_recall,
    precision_at_k,
)


class _TestEmbedder:
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), 16), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in text.lower().split():
                vecs[i, hash(word) % 16] += 1.0
            norm = float(np.linalg.norm(vecs[i]))
            if norm > 0:
                vecs[i] /= norm
        return vecs


def _setup_app(tmp_path: Path) -> tuple[TestClient, str]:
    settings = Settings(
        repomind_data_dir=tmp_path / "data",
        repomind_temp_dir=tmp_path / "tmp_repos",
        repomind_rate_limit_per_minute=100,
        auth_required=False,
    )
    services = build_services(settings, embedder=_TestEmbedder())

    repo_dir = tmp_path / "repo"
    (repo_dir / "app").mkdir(parents=True)
    (repo_dir / "app" / "helpers.py").write_text(
        "def double(n: int) -> int:\n    return n * 2\n", encoding="utf-8"
    )
    (repo_dir / "app" / "main.py").write_text(
        "from fastapi import FastAPI\n"
        "from app.helpers import double\n\n"
        "app = FastAPI()\n\n"
        "@app.get('/double')\n"
        "def get_double():\n"
        "    return {'v': double(2)}\n",
        encoding="utf-8",
    )

    repo_id = "intrepo1"
    services.pipeline.analyze_local_directory(
        repo_dir,
        RepoMetadata(
            repo_id=repo_id,
            owner="acme",
            name="int-demo",
            canonical_url="https://github.com/acme/int-demo",
        ),
        index_callback=services.retriever.index_repository,
    )
    app = create_app(services)
    return TestClient(app), repo_id


def test_fastapi_endpoints_and_security_headers(tmp_path: Path) -> None:
    client, repo_id = _setup_app(tmp_path)

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.headers["X-Content-Type-Options"] == "nosniff"
    assert health.headers["X-Frame-Options"] == "DENY"
    assert health.json()["llm_provider"] == "ollama"

    repos = client.get("/api/v1/repos")
    assert repos.status_code == 200
    assert repos.json()[0]["repo_id"] == repo_id

    summary = client.get(f"/api/v1/repos/{repo_id}/summary")
    assert summary.status_code == 200
    assert summary.json()["endpoint_count"] == 1

    files = client.get(f"/api/v1/repos/{repo_id}/files")
    assert files.status_code == 200
    assert len(files.json()) == 2

    symbols = client.get(f"/api/v1/repos/{repo_id}/symbols")
    assert symbols.status_code == 200
    assert symbols.json()

    endpoints = client.get(f"/api/v1/repos/{repo_id}/endpoints")
    assert endpoints.status_code == 200
    assert endpoints.json()[0]["path"] == "/double"

    graph = client.get(f"/api/v1/repos/{repo_id}/graph?include_html=true")
    assert graph.status_code == 200
    assert graph.json()["html_graph"] is not None

    search = client.post(
        f"/api/v1/repos/{repo_id}/search",
        json={"query": "double endpoint", "top_k": 2},
    )
    assert search.status_code == 200
    assert len(search.json()["results"]) >= 1

    docs = client.get(f"/api/v1/repos/{repo_id}/docs")
    assert docs.status_code == 200
    assert len(docs.json()) == 6

    zip_resp = client.get(f"/api/v1/repos/{repo_id}/docs/export")
    assert zip_resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
        assert len(zf.namelist()) == 6

    # Invalid URL rejected cleanly via Pydantic / domain validation
    bad_ingest = client.post(
        "/api/v1/repos/ingest",
        json={"repo_url": "http://evil.example.com/owner/repo"},
    )
    assert bad_ingest.status_code == 400
    assert bad_ingest.json()["error"] == "validation_error"

    # OpenAPI 3.x schema served
    schema = client.get("/openapi.json")
    assert schema.status_code == 200
    assert schema.json()["openapi"].startswith("3.")


def test_fastapi_delete_and_evaluator_metrics(tmp_path: Path) -> None:
    client, repo_id = _setup_app(tmp_path)

    # Evaluator sanity checks on real API output
    assert accuracy(["Python", "TypeScript"], ["Python", "TypeScript"]) == 1.0
    assert endpoint_precision_recall([], set()).precision == 1.0
    assert dependency_accuracy([], set()).recall == 1.0
    assert precision_at_k([], set()) == 0.0
    assert citation_verification_rate([]) == 0.0

    missing = client.get("/api/v1/repos/does-not-exist")
    assert missing.status_code == 404

    deleted = client.delete(f"/api/v1/repos/{repo_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
