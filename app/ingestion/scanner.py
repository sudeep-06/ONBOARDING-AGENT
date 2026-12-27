"""Repository file scanner with language detection, filtering, and secret scanning."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

from app.config import Settings
from app.core.exceptions import ResourceLimitError, SecurityError
from app.core.logging import get_logger
from app.core.security import (
    ensure_not_symlink,
    is_sensitive_filename,
    safe_resolve_within,
    scan_text_for_secrets,
)
from app.schemas.models import FileRecord, SecretFindingRecord

logger = get_logger(__name__)

EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        "env",
        "dist",
        "build",
        ".next",
        ".nuxt",
        "out",
        "target",
        "coverage",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "vendor",
    }
)

EXCLUDED_FILENAMES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "uv.lock",
        "cargo.lock",
        "composer.lock",
    }
)

BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".svg",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".7z",
        ".whl",
        ".so",
        ".dylib",
        ".dll",
        ".exe",
        ".bin",
        ".wasm",
        ".pyc",
        ".pyo",
        ".class",
        ".jar",
        ".ttf",
        ".otf",
        ".woff",
        ".woff2",
        ".mp3",
        ".mp4",
        ".wav",
        ".mov",
        ".db",
        ".sqlite",
        ".sqlite3",
        ".faiss",
    }
)

EXTENSION_LANGUAGE_MAP: dict[str, str] = {
    ".py": "Python",
    ".pyi": "Python",
    ".js": "JavaScript",
    ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".jsx": "JavaScript",
    ".ts": "TypeScript",
    ".mts": "TypeScript",
    ".tsx": "TypeScript",
    ".java": "Java",
    ".kt": "Kotlin",
    ".go": "Go",
    ".rs": "Rust",
    ".rb": "Ruby",
    ".php": "PHP",
    ".c": "C",
    ".h": "C",
    ".cpp": "C++",
    ".hpp": "C++",
    ".cs": "C#",
    ".swift": "Swift",
    ".sql": "SQL",
    ".sh": "Shell",
    ".bash": "Shell",
    ".zsh": "Shell",
    ".html": "HTML",
    ".css": "CSS",
    ".scss": "SCSS",
    ".json": "JSON",
    ".yaml": "YAML",
    ".yml": "YAML",
    ".toml": "TOML",
    ".xml": "XML",
    ".md": "Markdown",
    ".rst": "reStructuredText",
    ".txt": "Text",
}

SPECIAL_FILENAME_LANGUAGE_MAP: dict[str, str] = {
    "dockerfile": "Dockerfile",
    "makefile": "Makefile",
    "procfile": "Procfile",
    "gemfile": "Ruby",
    "rakefile": "Ruby",
}


@dataclass
class ScannedFile:
    """In-memory representation of a scanned source file (never persisted raw if sensitive)."""

    record: FileRecord
    content: str


@dataclass
class ScanResult:
    """Aggregated output from scanning a cloned repository."""

    files: list[ScannedFile] = field(default_factory=list)
    secret_findings: list[SecretFindingRecord] = field(default_factory=list)
    skipped_binary: int = 0
    skipped_sensitive: int = 0
    skipped_large: int = 0
    skipped_symlinks: int = 0
    total_lines: int = 0


def detect_language(path: Path) -> str:
    """Detect programming or markup language from filename or extension."""
    special = SPECIAL_FILENAME_LANGUAGE_MAP.get(path.name.lower())
    if special:
        return special
    return EXTENSION_LANGUAGE_MAP.get(path.suffix.lower(), "Unknown")


def _is_binary_bytes(sample: bytes) -> bool:
    return b"\x00" in sample


def scan_repository(repo_root: Path, settings: Settings) -> ScanResult:
    """Walk `repo_root`, exclude unsafe/binary/generated files, and detect secrets."""
    resolved_root = repo_root.resolve()
    result = ScanResult()
    file_count = 0

    for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        current_dir = Path(dirpath)
        dirnames[:] = sorted(
            d for d in dirnames if d not in EXCLUDED_DIRS and not (current_dir / d).is_symlink()
        )

        for filename in sorted(filenames):
            candidate = current_dir / filename
            try:
                ensure_not_symlink(candidate)
                safe_path = safe_resolve_within(resolved_root, candidate)
            except SecurityError:
                result.skipped_symlinks += 1
                continue

            if is_sensitive_filename(safe_path):
                result.skipped_sensitive += 1
                continue

            name_lower = safe_path.name.lower()
            ext_lower = safe_path.suffix.lower()
            if name_lower in EXCLUDED_FILENAMES or ext_lower in BINARY_EXTENSIONS:
                result.skipped_binary += 1
                continue

            try:
                size_bytes = safe_path.stat().st_size
            except OSError:
                continue

            if size_bytes > settings.max_file_size_bytes:
                result.skipped_large += 1
                continue

            file_count += 1
            if file_count > settings.repomind_max_file_count:
                raise ResourceLimitError(
                    f"Repository exceeds max file limit ({settings.repomind_max_file_count})."
                )

            try:
                raw_bytes = safe_path.read_bytes()
            except OSError:
                continue

            if _is_binary_bytes(raw_bytes[:4096]):
                result.skipped_binary += 1
                continue

            content = raw_bytes.decode("utf-8", errors="ignore")
            rel_path = safe_path.relative_to(resolved_root).as_posix()
            line_count = len(content.splitlines())
            result.total_lines += line_count

            for finding in scan_text_for_secrets(rel_path, content):
                result.secret_findings.append(
                    SecretFindingRecord(
                        file_path=finding.file_path,
                        line_number=finding.line_number,
                        rule_id=finding.rule_id,
                        severity=finding.severity,
                        redacted_preview=finding.redacted_preview,
                    )
                )

            record = FileRecord(
                path=rel_path,
                extension=ext_lower,
                language=detect_language(safe_path),
                size_bytes=size_bytes,
                line_count=line_count,
                sha256=hashlib.sha256(raw_bytes).hexdigest(),
            )
            result.files.append(ScannedFile(record=record, content=content))

    logger.info(
        "Scanned %d files (%d lines), %d secret findings, skipped binary=%d sensitive=%d large=%d",
        len(result.files),
        result.total_lines,
        len(result.secret_findings),
        result.skipped_binary,
        result.skipped_sensitive,
        result.skipped_large,
    )
    return result
