"""Integration tests for Batch 1: Auth/RBAC/Multi-Tenancy & Background Job Queue."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import build_services
from app.api.main import create_app
from app.config import Settings
from app.core.auth import (
    create_access_token,
    decode_access_token,
    generate_api_key,
    hash_password,
    verify_password,
)
from app.core.exceptions import UnauthorizedError
from app.schemas.jobs import JobStatus
from app.schemas.models import RepoMetadata


class _TestEmbedder:
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 8), dtype=np.float32)


def _setup_client(tmp_path: Path) -> tuple[TestClient, object]:
    settings = Settings(
        repomind_data_dir=tmp_path / "data",
        repomind_temp_dir=tmp_path / "tmp_repos",
        auth_required=True,
        jwt_secret_key="unit-test-jwt-secret-key-value",
        repomind_rate_limit_per_minute=200,
    )
    services = build_services(settings, embedder=_TestEmbedder())
    app = create_app(services)
    return TestClient(app), services


def test_password_jwt_and_api_key_primitives() -> None:
    hashed = hash_password("S3curePass!")
    assert verify_password("S3curePass!", hashed) is True
    assert verify_password("wrong", hashed) is False

    token = create_access_token(subject="u1", role="member", secret="sec", expires_minutes=10)
    payload = decode_access_token(token, "sec")
    assert payload["sub"] == "u1"
    assert payload["role"] == "member"

    with pytest.raises(UnauthorizedError):
        decode_access_token(token, "wrong-secret")

    expired = create_access_token(subject="u1", role="member", secret="sec", expires_minutes=-1)
    with pytest.raises(UnauthorizedError):
        decode_access_token(expired, "sec")

    raw, prefix, digest = generate_api_key()
    assert raw.startswith("rm_")
    assert raw.startswith(prefix)
    assert len(digest) == 64


def test_auth_rbac_api_keys_and_tenant_isolation(tmp_path: Path) -> None:
    client, services = _setup_client(tmp_path)

    # Unauthenticated request rejected
    assert client.get("/api/v1/repos").status_code == 401

    # Register Alice (member), Bob (viewer), and Admin
    alice_resp = client.post(
        "/api/v1/auth/register",
        json={"email": "alice@example.com", "password": "password123", "role": "member"},
    )
    assert alice_resp.status_code == 201
    alice_token = alice_resp.json()["access_token"]
    alice_id = alice_resp.json()["user"]["user_id"]
    alice_headers = {"Authorization": f"Bearer {alice_token}"}

    # Duplicate email rejected
    dup = client.post(
        "/api/v1/auth/register",
        json={"email": "alice@example.com", "password": "password123"},
    )
    assert dup.status_code == 400

    # Login succeeds & wrong password fails
    bad_login = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "wrong"},
    )
    assert bad_login.status_code == 401
    good_login = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "password123"},
    )
    assert good_login.status_code == 200

    # Seed Alice's repository directly
    services.store.upsert_repository(
        RepoMetadata(
            repo_id="alice-repo-1",
            owner_id=alice_id,
            owner="alice",
            name="secret-app",
            canonical_url="https://github.com/alice/secret-app",
        )
    )
    assert len(client.get("/api/v1/repos", headers=alice_headers).json()) == 1

    # Register Bob (viewer) — cannot see Alice's repo or ingest/delete
    bob_resp = client.post(
        "/api/v1/auth/register",
        json={"email": "bob@example.com", "password": "password123", "role": "viewer"},
    )
    bob_headers = {"Authorization": f"Bearer {bob_resp.json()['access_token']}"}
    assert client.get("/api/v1/repos", headers=bob_headers).json() == []
    assert client.get("/api/v1/repos/alice-repo-1", headers=bob_headers).status_code == 403
    assert client.delete("/api/v1/repos/alice-repo-1", headers=bob_headers).status_code == 403
    assert (
        client.post(
            "/api/v1/repos/ingest",
            json={"repo_url": "https://github.com/acme/demo"},
            headers=bob_headers,
        ).status_code
        == 403
    )

    # Admin can access Alice's repo
    admin_resp = client.post(
        "/api/v1/auth/register",
        json={"email": "admin@example.com", "password": "password123", "role": "admin"},
    )
    admin_headers = {"Authorization": f"Bearer {admin_resp.json()['access_token']}"}
    assert client.get("/api/v1/repos/alice-repo-1", headers=admin_headers).status_code == 200

    # API key creation, usage, and revocation
    key_resp = client.post(
        "/api/v1/auth/api-keys",
        json={"name": "ci-key"},
        headers=alice_headers,
    )
    assert key_resp.status_code == 201
    raw_key = key_resp.json()["api_key"]
    key_id = key_resp.json()["key_id"]

    me_via_key = client.get("/api/v1/auth/me", headers={"X-API-Key": raw_key})
    assert me_via_key.status_code == 200
    assert me_via_key.json()["email"] == "alice@example.com"

    assert (
        client.delete(f"/api/v1/auth/api-keys/{key_id}", headers=alice_headers).status_code == 200
    )
    assert client.get("/api/v1/auth/me", headers={"X-API-Key": raw_key}).status_code == 401


def test_background_job_queue_and_websocket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, services = _setup_client(tmp_path)

    alice_resp = client.post(
        "/api/v1/auth/register",
        json={"email": "worker@example.com", "password": "password123", "role": "member"},
    )
    alice_headers = {"Authorization": f"Bearer {alice_resp.json()['access_token']}"}

    bob_resp = client.post(
        "/api/v1/auth/register",
        json={"email": "other@example.com", "password": "password123", "role": "member"},
    )
    bob_headers = {"Authorization": f"Bearer {bob_resp.json()['access_token']}"}

    # Stub pipeline ingestion so background thread finishes cleanly offline
    async def _fake_ingest(
        repo_url: str, *, owner_id=None, index_callback=None, progress_callback=None
    ):
        if progress_callback:
            progress_callback("cloning", 30, "Cloning")
            progress_callback("analyzing", 70, "Analyzing")
            progress_callback("completed", 100, "Done")
        from app.schemas.models import AnalysisSummary, RepoStatus

        repo = RepoMetadata(
            repo_id="jobrepo1",
            owner_id=owner_id,
            owner="acme",
            name="demo",
            canonical_url=repo_url,
            status=RepoStatus.READY,
            total_files=5,
        )
        services.store.upsert_repository(repo)
        return AnalysisSummary(repo=repo, endpoint_count=2)

    monkeypatch.setattr(services.pipeline, "ingest_and_analyze", _fake_ingest)

    enqueue = client.post(
        "/api/v1/jobs/ingest",
        json={"repo_url": "https://github.com/acme/demo", "build_embeddings": False},
        headers=alice_headers,
    )
    assert enqueue.status_code == 202
    job_id = enqueue.json()["job_id"]

    # Bob cannot inspect Alice's job
    assert client.get(f"/api/v1/jobs/{job_id}", headers=bob_headers).status_code == 403

    # Wait briefly for daemon thread to finish
    for _ in range(30):
        poll = client.get(f"/api/v1/jobs/{job_id}", headers=alice_headers)
        if poll.json()["status"] == JobStatus.COMPLETED.value:
            break
        time.sleep(0.05)

    final = client.get(f"/api/v1/jobs/{job_id}", headers=alice_headers).json()
    assert final["status"] == "completed"
    assert final["progress_pct"] == 100
    assert final["repo_id"] == "jobrepo1"

    # WebSocket emits final snapshot immediately and closes cleanly
    with client.websocket_connect(f"/api/v1/jobs/{job_id}/ws") as ws:
        msg = ws.receive_json()
        assert msg["job_id"] == job_id
        assert msg["status"] == "completed"
