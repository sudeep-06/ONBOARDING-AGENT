"""Parameterized SQLite metadata store for RepoMind."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.schemas.auth import ApiKeyInfo, UserProfile, UserRole
from app.schemas.jobs import JobRecord, JobStatus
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

_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS repositories (
    repo_id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    name TEXT NOT NULL,
    canonical_url TEXT NOT NULL UNIQUE,
    description TEXT,
    default_branch TEXT,
    stars INTEGER NOT NULL DEFAULT 0,
    forks INTEGER NOT NULL DEFAULT 0,
    primary_language TEXT,
    size_kb INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'pending',
    error_message TEXT,
    total_files INTEGER NOT NULL DEFAULT 0,
    total_lines INTEGER NOT NULL DEFAULT 0,
    indexed_chunks INTEGER NOT NULL DEFAULT 0,
    processing_time_ms INTEGER NOT NULL DEFAULT 0,
    frameworks_json TEXT NOT NULL DEFAULT '[]',
    dependencies_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id TEXT NOT NULL,
    path TEXT NOT NULL,
    extension TEXT NOT NULL DEFAULT '',
    language TEXT NOT NULL DEFAULT 'Unknown',
    role TEXT NOT NULL DEFAULT 'other',
    size_bytes INTEGER NOT NULL DEFAULT 0,
    line_count INTEGER NOT NULL DEFAULT 0,
    is_entry_point INTEGER NOT NULL DEFAULT 0,
    sha256 TEXT NOT NULL DEFAULT '',
    UNIQUE(repo_id, path),
    FOREIGN KEY(repo_id) REFERENCES repositories(repo_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS symbols (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id TEXT NOT NULL,
    file_path TEXT NOT NULL,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    signature TEXT,
    docstring TEXT,
    FOREIGN KEY(repo_id) REFERENCES repositories(repo_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS api_endpoints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id TEXT NOT NULL,
    file_path TEXT NOT NULL,
    method TEXT NOT NULL,
    path TEXT NOT NULL,
    handler_name TEXT,
    framework TEXT NOT NULL,
    line_number INTEGER NOT NULL,
    FOREIGN KEY(repo_id) REFERENCES repositories(repo_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS dependencies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id TEXT NOT NULL,
    source TEXT NOT NULL,
    target TEXT NOT NULL,
    import_name TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'import',
    FOREIGN KEY(repo_id) REFERENCES repositories(repo_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS secret_findings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id TEXT NOT NULL,
    file_path TEXT NOT NULL,
    line_number INTEGER NOT NULL,
    rule_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    redacted_preview TEXT NOT NULL,
    FOREIGN KEY(repo_id) REFERENCES repositories(repo_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS documents (
    repo_id TEXT NOT NULL,
    doc_type TEXT NOT NULL,
    title TEXT NOT NULL,
    content_markdown TEXT NOT NULL,
    generated_at TEXT NOT NULL,
    PRIMARY KEY(repo_id, doc_type),
    FOREIGN KEY(repo_id) REFERENCES repositories(repo_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS qa_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    citations_json TEXT NOT NULL DEFAULT '[]',
    latency_ms INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY(repo_id) REFERENCES repositories(repo_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_files_repo ON files(repo_id);
CREATE INDEX IF NOT EXISTS idx_symbols_repo ON symbols(repo_id);
CREATE INDEX IF NOT EXISTS idx_symbols_file ON symbols(repo_id, file_path);
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'member',
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS api_keys (
    key_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    name TEXT NOT NULL,
    key_prefix TEXT NOT NULL,
    key_hash TEXT NOT NULL UNIQUE,
    revoked INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY(user_id) REFERENCES users(user_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    repo_url TEXT NOT NULL,
    repo_id TEXT,
    status TEXT NOT NULL DEFAULT 'queued',
    stage TEXT NOT NULL DEFAULT 'queued',
    progress_pct INTEGER NOT NULL DEFAULT 0,
    message TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_endpoints_repo ON api_endpoints(repo_id);
CREATE INDEX IF NOT EXISTS idx_deps_repo ON dependencies(repo_id);
CREATE INDEX IF NOT EXISTS idx_qa_repo ON qa_history(repo_id);
CREATE INDEX IF NOT EXISTS idx_api_keys_user ON api_keys(user_id);
CREATE INDEX IF NOT EXISTS idx_jobs_owner ON jobs(owner_id);
"""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value)


class SQLiteStore:
    """Thread-safe SQLite metadata repository using parameterized queries exclusively."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        """Create tables and indexes if they do not exist, applying safe migrations."""
        with self._lock, self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(repositories)").fetchall()
            }
            if "owner_id" not in cols:
                conn.execute("ALTER TABLE repositories ADD COLUMN owner_id TEXT")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_repos_owner ON repositories(owner_id)")

    def upsert_repository(self, repo: RepoMetadata) -> None:
        """Insert or update a repository metadata record."""
        now = _utc_now_iso()
        created_at = repo.created_at.isoformat() if repo.created_at else now
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO repositories (
                    repo_id, owner_id, owner, name, canonical_url, description, default_branch,
                    stars, forks, primary_language, size_kb, status, error_message,
                    total_files, total_lines, indexed_chunks, processing_time_ms,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(repo_id) DO UPDATE SET
                    owner_id = COALESCE(excluded.owner_id, repositories.owner_id),
                    description = excluded.description,
                    default_branch = excluded.default_branch,
                    stars = excluded.stars,
                    forks = excluded.forks,
                    primary_language = excluded.primary_language,
                    size_kb = excluded.size_kb,
                    status = excluded.status,
                    error_message = excluded.error_message,
                    total_files = excluded.total_files,
                    total_lines = excluded.total_lines,
                    indexed_chunks = excluded.indexed_chunks,
                    processing_time_ms = excluded.processing_time_ms,
                    updated_at = excluded.updated_at
                """,
                (
                    repo.repo_id,
                    repo.owner_id,
                    repo.owner,
                    repo.name,
                    repo.canonical_url,
                    repo.description,
                    repo.default_branch,
                    repo.stars,
                    repo.forks,
                    repo.primary_language,
                    repo.size_kb,
                    repo.status.value,
                    repo.error_message,
                    repo.total_files,
                    repo.total_lines,
                    repo.indexed_chunks,
                    repo.processing_time_ms,
                    created_at,
                    now,
                ),
            )

    def update_repo_status(
        self,
        repo_id: str,
        status: RepoStatus,
        *,
        error_message: str | None = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE repositories
                SET status = ?, error_message = ?, updated_at = ?
                WHERE repo_id = ?
                """,
                (status.value, error_message, _utc_now_iso(), repo_id),
            )

    def save_repo_stack(
        self,
        repo_id: str,
        *,
        frameworks: list[str],
        dependencies: list[str],
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE repositories
                SET frameworks_json = ?, dependencies_json = ?, updated_at = ?
                WHERE repo_id = ?
                """,
                (json.dumps(frameworks), json.dumps(dependencies), _utc_now_iso(), repo_id),
            )

    def get_repo_stack(self, repo_id: str) -> tuple[list[str], list[str]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT frameworks_json, dependencies_json FROM repositories WHERE repo_id = ?",
                (repo_id,),
            ).fetchone()
        if row is None:
            return [], []
        return json.loads(row["frameworks_json"]), json.loads(row["dependencies_json"])

    def _row_to_repo(self, row: sqlite3.Row) -> RepoMetadata:
        row_keys = row.keys()
        return RepoMetadata(
            repo_id=row["repo_id"],
            owner_id=row["owner_id"] if "owner_id" in row_keys else None,
            owner=row["owner"],
            name=row["name"],
            canonical_url=row["canonical_url"],
            description=row["description"],
            default_branch=row["default_branch"],
            stars=row["stars"],
            forks=row["forks"],
            primary_language=row["primary_language"],
            size_kb=row["size_kb"],
            status=RepoStatus(row["status"]),
            error_message=row["error_message"],
            total_files=row["total_files"],
            total_lines=row["total_lines"],
            indexed_chunks=row["indexed_chunks"],
            processing_time_ms=row["processing_time_ms"],
            created_at=_parse_iso(row["created_at"]),
            updated_at=_parse_iso(row["updated_at"]),
        )

    def get_repository(self, repo_id: str) -> RepoMetadata | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM repositories WHERE repo_id = ?",
                (repo_id,),
            ).fetchone()
        return self._row_to_repo(row) if row is not None else None

    def list_repositories(self, *, owner_id: str | None = None) -> list[RepoMetadata]:
        with self._connect() as conn:
            if owner_id is not None:
                rows = conn.execute(
                    "SELECT * FROM repositories WHERE owner_id = ? ORDER BY updated_at DESC",
                    (owner_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM repositories ORDER BY updated_at DESC",
                ).fetchall()
        return [self._row_to_repo(row) for row in rows]

    def delete_repository(self, repo_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cursor = conn.execute("DELETE FROM repositories WHERE repo_id = ?", (repo_id,))
        return cursor.rowcount > 0

    def replace_files(self, repo_id: str, files: list[FileRecord]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM files WHERE repo_id = ?", (repo_id,))
            conn.executemany(
                """
                INSERT INTO files (
                    repo_id, path, extension, language, role, size_bytes,
                    line_count, is_entry_point, sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        repo_id,
                        f.path,
                        f.extension,
                        f.language,
                        f.role,
                        f.size_bytes,
                        f.line_count,
                        1 if f.is_entry_point else 0,
                        f.sha256,
                    )
                    for f in files
                ],
            )

    def get_files(self, repo_id: str) -> list[FileRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM files WHERE repo_id = ? ORDER BY path ASC",
                (repo_id,),
            ).fetchall()
        return [
            FileRecord(
                path=row["path"],
                extension=row["extension"],
                language=row["language"],
                role=row["role"],
                size_bytes=row["size_bytes"],
                line_count=row["line_count"],
                is_entry_point=bool(row["is_entry_point"]),
                sha256=row["sha256"],
            )
            for row in rows
        ]

    def replace_symbols(self, repo_id: str, symbols: list[SymbolRecord]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM symbols WHERE repo_id = ?", (repo_id,))
            conn.executemany(
                """
                INSERT INTO symbols (
                    repo_id, file_path, name, kind, start_line, end_line, signature, docstring
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        repo_id,
                        s.file_path,
                        s.name,
                        s.kind,
                        s.start_line,
                        s.end_line,
                        s.signature,
                        s.docstring,
                    )
                    for s in symbols
                ],
            )

    def get_symbols(self, repo_id: str, *, file_path: str | None = None) -> list[SymbolRecord]:
        with self._connect() as conn:
            if file_path is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM symbols
                    WHERE repo_id = ? AND file_path = ?
                    ORDER BY start_line ASC
                    """,
                    (repo_id, file_path),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM symbols WHERE repo_id = ? ORDER BY file_path, start_line ASC",
                    (repo_id,),
                ).fetchall()
        return [
            SymbolRecord(
                file_path=row["file_path"],
                name=row["name"],
                kind=row["kind"],
                start_line=row["start_line"],
                end_line=row["end_line"],
                signature=row["signature"],
                docstring=row["docstring"],
            )
            for row in rows
        ]

    def replace_endpoints(self, repo_id: str, endpoints: list[ApiEndpointRecord]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM api_endpoints WHERE repo_id = ?", (repo_id,))
            conn.executemany(
                """
                INSERT INTO api_endpoints (
                    repo_id, file_path, method, path, handler_name, framework, line_number
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        repo_id,
                        e.file_path,
                        e.method,
                        e.path,
                        e.handler_name,
                        e.framework,
                        e.line_number,
                    )
                    for e in endpoints
                ],
            )

    def get_endpoints(self, repo_id: str) -> list[ApiEndpointRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM api_endpoints
                WHERE repo_id = ?
                ORDER BY file_path, line_number ASC
                """,
                (repo_id,),
            ).fetchall()
        return [
            ApiEndpointRecord(
                file_path=row["file_path"],
                method=row["method"],
                path=row["path"],
                handler_name=row["handler_name"],
                framework=row["framework"],
                line_number=row["line_number"],
            )
            for row in rows
        ]

    def replace_dependencies(self, repo_id: str, edges: list[DependencyEdge]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM dependencies WHERE repo_id = ?", (repo_id,))
            conn.executemany(
                """
                INSERT INTO dependencies (repo_id, source, target, import_name, kind)
                VALUES (?, ?, ?, ?, ?)
                """,
                [(repo_id, e.source, e.target, e.import_name, e.kind) for e in edges],
            )

    def get_dependencies(self, repo_id: str) -> list[DependencyEdge]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM dependencies WHERE repo_id = ? ORDER BY source, target ASC",
                (repo_id,),
            ).fetchall()
        return [
            DependencyEdge(
                source=row["source"],
                target=row["target"],
                import_name=row["import_name"],
                kind=row["kind"],
            )
            for row in rows
        ]

    def replace_secret_findings(
        self,
        repo_id: str,
        findings: list[SecretFindingRecord],
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM secret_findings WHERE repo_id = ?", (repo_id,))
            conn.executemany(
                """
                INSERT INTO secret_findings (
                    repo_id, file_path, line_number, rule_id, severity, redacted_preview
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        repo_id,
                        f.file_path,
                        f.line_number,
                        f.rule_id,
                        f.severity,
                        f.redacted_preview,
                    )
                    for f in findings
                ],
            )

    def get_secret_findings(self, repo_id: str) -> list[SecretFindingRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM secret_findings
                WHERE repo_id = ?
                ORDER BY severity DESC, file_path, line_number ASC
                """,
                (repo_id,),
            ).fetchall()
        return [
            SecretFindingRecord(
                file_path=row["file_path"],
                line_number=row["line_number"],
                rule_id=row["rule_id"],
                severity=row["severity"],
                redacted_preview=row["redacted_preview"],
            )
            for row in rows
        ]

    def save_document(self, repo_id: str, doc: GeneratedDocument) -> None:
        generated_at = doc.generated_at.isoformat() if doc.generated_at else _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (repo_id, doc_type, title, content_markdown, generated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(repo_id, doc_type) DO UPDATE SET
                    title = excluded.title,
                    content_markdown = excluded.content_markdown,
                    generated_at = excluded.generated_at
                """,
                (repo_id, doc.doc_type.value, doc.title, doc.content_markdown, generated_at),
            )

    def get_documents(self, repo_id: str) -> list[GeneratedDocument]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE repo_id = ? ORDER BY doc_type ASC",
                (repo_id,),
            ).fetchall()
        return [
            GeneratedDocument(
                doc_type=DocType(row["doc_type"]),
                title=row["title"],
                content_markdown=row["content_markdown"],
                generated_at=_parse_iso(row["generated_at"]),
            )
            for row in rows
        ]

    def append_qa_history(
        self,
        repo_id: str,
        *,
        question: str,
        answer: str,
        provider: str,
        model: str,
        citations: list[dict[str, Any]],
        latency_ms: int,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO qa_history (
                    repo_id, question, answer, provider, model,
                    citations_json, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    repo_id,
                    question,
                    answer,
                    provider,
                    model,
                    json.dumps(citations),
                    latency_ms,
                    _utc_now_iso(),
                ),
            )

    def get_qa_history(self, repo_id: str, *, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM qa_history
                WHERE repo_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (repo_id, limit),
            ).fetchall()
        return [
            {
                "question": row["question"],
                "answer": row["answer"],
                "provider": row["provider"],
                "model": row["model"],
                "citations": json.loads(row["citations_json"]),
                "latency_ms": row["latency_ms"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    # --- Users & RBAC ---

    def create_user(
        self,
        *,
        user_id: str,
        email: str,
        password_hash: str,
        role: UserRole = UserRole.MEMBER,
    ) -> UserProfile:
        now = _utc_now_iso()
        normalized_email = email.strip().lower()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO users (user_id, email, password_hash, role, is_active, created_at)
                VALUES (?, ?, ?, ?, 1, ?)
                """,
                (user_id, normalized_email, password_hash, role.value, now),
            )
        return UserProfile(
            user_id=user_id,
            email=normalized_email,
            role=role,
            is_active=True,
            created_at=_parse_iso(now),
        )

    def get_user_by_email(self, email: str) -> tuple[UserProfile, str] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE email = ?",
                (email.strip().lower(),),
            ).fetchone()
        if row is None:
            return None
        profile = UserProfile(
            user_id=row["user_id"],
            email=row["email"],
            role=UserRole(row["role"]),
            is_active=bool(row["is_active"]),
            created_at=_parse_iso(row["created_at"]),
        )
        return profile, str(row["password_hash"])

    def get_user_by_id(self, user_id: str) -> UserProfile | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        if row is None:
            return None
        return UserProfile(
            user_id=row["user_id"],
            email=row["email"],
            role=UserRole(row["role"]),
            is_active=bool(row["is_active"]),
            created_at=_parse_iso(row["created_at"]),
        )

    # --- API Keys ---

    def create_api_key(
        self,
        *,
        key_id: str,
        user_id: str,
        name: str,
        key_prefix: str,
        key_hash: str,
    ) -> ApiKeyInfo:
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO api_keys (
                    key_id, user_id, name, key_prefix, key_hash, revoked, created_at
                ) VALUES (?, ?, ?, ?, ?, 0, ?)
                """,
                (key_id, user_id, name, key_prefix, key_hash, now),
            )
        return ApiKeyInfo(
            key_id=key_id,
            name=name,
            key_prefix=key_prefix,
            created_at=_parse_iso(now),
            revoked=False,
        )

    def get_user_by_api_key_hash(self, key_hash: str) -> UserProfile | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT u.* FROM api_keys k
                JOIN users u ON u.user_id = k.user_id
                WHERE k.key_hash = ? AND k.revoked = 0 AND u.is_active = 1
                """,
                (key_hash,),
            ).fetchone()
        if row is None:
            return None
        return UserProfile(
            user_id=row["user_id"],
            email=row["email"],
            role=UserRole(row["role"]),
            is_active=bool(row["is_active"]),
            created_at=_parse_iso(row["created_at"]),
        )

    def list_api_keys(self, user_id: str) -> list[ApiKeyInfo]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM api_keys WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
        return [
            ApiKeyInfo(
                key_id=row["key_id"],
                name=row["name"],
                key_prefix=row["key_prefix"],
                created_at=_parse_iso(row["created_at"]),
                revoked=bool(row["revoked"]),
            )
            for row in rows
        ]

    def revoke_api_key(self, key_id: str, *, user_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "UPDATE api_keys SET revoked = 1 WHERE key_id = ? AND user_id = ?",
                (key_id, user_id),
            )
        return cursor.rowcount > 0

    # --- Background Jobs ---

    def _row_to_job(self, row: sqlite3.Row) -> JobRecord:
        return JobRecord(
            job_id=row["job_id"],
            owner_id=row["owner_id"],
            repo_url=row["repo_url"],
            repo_id=row["repo_id"],
            status=JobStatus(row["status"]),
            stage=row["stage"],
            progress_pct=int(row["progress_pct"]),
            message=row["message"],
            error_message=row["error_message"],
            created_at=_parse_iso(row["created_at"]),
            updated_at=_parse_iso(row["updated_at"]),
        )

    def create_job(self, *, job_id: str, owner_id: str, repo_url: str) -> JobRecord:
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, owner_id, repo_url, status, stage, progress_pct,
                    created_at, updated_at
                ) VALUES (?, ?, ?, 'queued', 'queued', 0, ?, ?)
                """,
                (job_id, owner_id, repo_url, now, now),
            )
        return JobRecord(
            job_id=job_id,
            owner_id=owner_id,
            repo_url=repo_url,
            status=JobStatus.QUEUED,
            stage="queued",
            progress_pct=0,
            created_at=_parse_iso(now),
            updated_at=_parse_iso(now),
        )

    def update_job(
        self,
        job_id: str,
        *,
        status: JobStatus | None = None,
        stage: str | None = None,
        progress_pct: int | None = None,
        repo_id: str | None = None,
        message: str | None = None,
        error_message: str | None = None,
    ) -> JobRecord | None:
        existing = self.get_job(job_id)
        if existing is None:
            return None
        new_status = status or existing.status
        new_stage = stage if stage is not None else existing.stage
        new_pct = progress_pct if progress_pct is not None else existing.progress_pct
        new_repo_id = repo_id if repo_id is not None else existing.repo_id
        new_msg = message if message is not None else existing.message
        new_err = error_message if error_message is not None else existing.error_message
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, stage = ?, progress_pct = ?, repo_id = ?,
                    message = ?, error_message = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (new_status.value, new_stage, new_pct, new_repo_id, new_msg, new_err, now, job_id),
            )
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return self._row_to_job(row) if row is not None else None

    def list_jobs(self, *, owner_id: str | None = None, limit: int = 50) -> list[JobRecord]:
        with self._connect() as conn:
            if owner_id is not None:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE owner_id = ? ORDER BY created_at DESC LIMIT ?",
                    (owner_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_job(row) for row in rows]
