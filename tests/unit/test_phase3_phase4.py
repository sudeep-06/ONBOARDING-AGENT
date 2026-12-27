"""Unit tests for Phase 3 (SQLiteStore) and Phase 4 (GitHubClient, Cloner, Scanner)."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from app.config import Settings
from app.core.exceptions import NotFoundError, RateLimitError, ResourceLimitError
from app.core.security import validate_github_url
from app.db.sqlite import SQLiteStore
from app.ingestion.cloner import SafeGitCloner, directory_size_bytes
from app.ingestion.github_client import GitHubClient
from app.ingestion.scanner import detect_language, scan_repository
from app.schemas.models import (
    ApiEndpointRecord,
    DependencyEdge,
    DocType,
    FileRecord,
    GeneratedDocument,
    RepoMetadata,
    RepoStatus,
    SecretFindingRecord,
    SymbolRecord,
)


def _make_settings(tmp_path: Path) -> Settings:
    settings = Settings(
        repomind_data_dir=tmp_path / "data",
        repomind_temp_dir=tmp_path / "tmp_repos",
        repomind_max_file_count=50,
        repomind_max_file_size_kb=16,
    )
    settings.ensure_directories()
    return settings


def test_sqlite_store_full_crud_cycle(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "repomind.db")
    repo = RepoMetadata(
        repo_id="abc123",
        owner="acme",
        name="demo",
        canonical_url="https://github.com/acme/demo",
        description="Demo repo",
        default_branch="main",
        stars=10,
        forks=2,
        primary_language="Python",
        size_kb=120,
        status=RepoStatus.READY,
        total_files=2,
        total_lines=40,
    )
    store.upsert_repository(repo)
    assert store.get_repository("abc123") is not None
    assert len(store.list_repositories()) == 1

    store.save_repo_stack("abc123", frameworks=["FastAPI"], dependencies=["pydantic"])
    fw, deps = store.get_repo_stack("abc123")
    assert fw == ["FastAPI"]
    assert deps == ["pydantic"]

    store.replace_files(
        "abc123",
        [FileRecord(path="app/main.py", extension=".py", language="Python", line_count=20)],
    )
    assert len(store.get_files("abc123")) == 1

    store.replace_symbols(
        "abc123",
        [
            SymbolRecord(
                file_path="app/main.py",
                name="health",
                kind="function",
                start_line=5,
                end_line=8,
                signature="def health() -> dict",
            )
        ],
    )
    assert store.get_symbols("abc123", file_path="app/main.py")[0].name == "health"

    store.replace_endpoints(
        "abc123",
        [
            ApiEndpointRecord(
                file_path="app/main.py",
                method="GET",
                path="/health",
                handler_name="health",
                framework="FastAPI",
                line_number=5,
            )
        ],
    )
    assert store.get_endpoints("abc123")[0].path == "/health"

    store.replace_dependencies(
        "abc123",
        [DependencyEdge(source="app/main.py", target="app/config.py", import_name="app.config")],
    )
    assert len(store.get_dependencies("abc123")) == 1

    store.replace_secret_findings(
        "abc123",
        [
            SecretFindingRecord(
                file_path="app/config.py",
                line_number=3,
                rule_id="generic_assignment",
                severity="medium",
                redacted_preview="abcd...wxyz",
            )
        ],
    )
    assert len(store.get_secret_findings("abc123")) == 1

    store.save_document(
        "abc123",
        GeneratedDocument(
            doc_type=DocType.PROJECT_OVERVIEW,
            title="Project Overview",
            content_markdown="# Overview\nDemo.",
        ),
    )
    assert store.get_documents("abc123")[0].title == "Project Overview"

    store.append_qa_history(
        "abc123",
        question="What is this?",
        answer="A demo app.",
        provider="ollama",
        model="qwen2.5-coder:3b",
        citations=[],
        latency_ms=120,
    )
    assert len(store.get_qa_history("abc123")) == 1

    # Cascade delete clears child records cleanly
    assert store.delete_repository("abc123") is True
    assert store.get_repository("abc123") is None
    assert store.get_files("abc123") == []


async def test_github_client_metadata_and_errors(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    client = GitHubClient(settings)
    parsed = validate_github_url("https://github.com/acme/demo")

    def ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/repos/acme/demo"
        return httpx.Response(
            200,
            json={
                "description": "Awesome demo",
                "default_branch": "main",
                "stargazers_count": 42,
                "forks_count": 7,
                "language": "Python",
                "size": 512,
                "private": False,
            },
        )

    meta = await client.fetch_metadata(parsed, transport=httpx.MockTransport(ok_handler))
    assert meta.stars == 42
    assert meta.primary_language == "Python"
    assert meta.default_branch == "main"

    def not_found_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"message": "Not Found"})

    with pytest.raises(NotFoundError):
        await client.fetch_metadata(parsed, transport=httpx.MockTransport(not_found_handler))

    def rate_limit_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"message": "rate limit exceeded"})

    with pytest.raises(RateLimitError):
        await client.fetch_metadata(parsed, transport=httpx.MockTransport(rate_limit_handler))


def test_cloner_rejects_oversized_repo_metadata(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    cloner = SafeGitCloner(settings)
    parsed = validate_github_url("https://github.com/acme/huge-repo")
    with pytest.raises(ResourceLimitError):
        cloner.clone(parsed, expected_size_kb=500_000)


def test_scanner_filters_secrets_binaries_symlinks_and_detects_languages(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "node_modules" / "pkg").mkdir(parents=True)

    (repo / "src" / "main.py").write_text("def hello():\n    return 'hi'\n", encoding="utf-8")
    (repo / "src" / "app.ts").write_text("export const x = 1;\n", encoding="utf-8")
    (repo / "Dockerfile").write_text("FROM python:3.11\n", encoding="utf-8")
    (repo / ".env").write_text("SECRET=should_not_be_read\n", encoding="utf-8")
    (repo / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    (repo / "node_modules" / "pkg" / "index.js").write_text("module.exports = {}\n")

    fake_aws = "AKIA" + "1234567890ABCDEF"
    (repo / "src" / "leaked.py").write_text(f"KEY = '{fake_aws}'\n", encoding="utf-8")

    # Symlink pointing outside the repo must be skipped
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    (repo / "src" / "link.py").symlink_to(outside)

    # Oversized file must be skipped
    (repo / "src" / "big.txt").write_text("a" * (20 * 1024), encoding="utf-8")

    result = scan_repository(repo, settings)
    paths = {f.record.path for f in result.files}
    assert "src/main.py" in paths
    assert "src/app.ts" in paths
    assert "Dockerfile" in paths
    assert ".env" not in paths
    assert "image.png" not in paths
    assert "src/link.py" not in paths
    assert "src/big.txt" not in paths
    assert "node_modules/pkg/index.js" not in paths

    assert result.skipped_sensitive >= 1
    assert result.skipped_binary >= 1
    assert result.skipped_symlinks >= 1
    assert result.skipped_large >= 1
    assert len(result.secret_findings) == 1
    assert fake_aws not in result.secret_findings[0].redacted_preview

    assert detect_language(Path("Dockerfile")) == "Dockerfile"
    assert detect_language(Path("app.tsx")) == "TypeScript"
    assert directory_size_bytes(repo) > 0
