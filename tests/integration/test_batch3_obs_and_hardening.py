"""Tests for Batch 3: observability (Prometheus, X-Request-ID), Redis limiter fallback, configs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import build_services
from app.api.main import create_app
from app.config import Settings
from app.core.exceptions import RateLimitError
from app.core.observability import new_request_id
from app.core.security import RedisSlidingWindowRateLimiter


class _TestEmbedder:
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 8), dtype=np.float32)


def test_request_id_and_prometheus_metrics(tmp_path: Path) -> None:
    settings = Settings(
        repomind_data_dir=tmp_path / "data",
        repomind_temp_dir=tmp_path / "tmp_repos",
        auth_required=False,
    )
    client = TestClient(create_app(build_services(settings, embedder=_TestEmbedder())))

    resp = client.get("/api/v1/health", headers={"X-Request-ID": "trace-abc-123"})
    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] == "trace-abc-123"

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    body = metrics_resp.text
    assert "repomind_uptime_seconds" in body
    assert "repomind_http_requests_total" in body
    assert 'path="/api/v1/health"' in body

    # Malicious/oversized request IDs are replaced cleanly
    assert new_request_id("bad id\nwith newline") != "bad id\nwith newline"


def test_redis_rate_limiter_falls_back_gracefully() -> None:
    limiter = RedisSlidingWindowRateLimiter(max_requests=2, window_seconds=60, redis_url=None)
    assert limiter.backend_name == "in-memory"
    limiter.check("client-1")
    limiter.check("client-1")
    with pytest.raises(RateLimitError):
        limiter.check("client-1")


def test_deployment_and_gitleaks_files_exist() -> None:
    for rel in (
        ".gitleaks.toml",
        "Dockerfile",
        ".dockerignore",
        "docker-compose.yml",
        "scripts/backup.sh",
        "scripts/restore.sh",
    ):
        assert Path(rel).exists(), f"Missing {rel}"
