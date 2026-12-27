"""Symbol-aware and line-preserving source code chunker for RAG indexing."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from app.ingestion.scanner import ScannedFile
from app.schemas.models import SymbolRecord

_CHUNKABLE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".pyi",
        ".js",
        ".mjs",
        ".cjs",
        ".jsx",
        ".ts",
        ".mts",
        ".tsx",
        ".java",
        ".kt",
        ".go",
        ".rs",
        ".rb",
        ".php",
        ".c",
        ".h",
        ".cpp",
        ".hpp",
        ".cs",
        ".swift",
        ".sql",
        ".sh",
        ".md",
        ".toml",
        ".yaml",
        ".yml",
        ".json",
    }
)


@dataclass(frozen=True)
class CodeChunk:
    """Meaningful chunk of repository code preserving exact file path and line numbers."""

    chunk_id: str
    file_path: str
    start_line: int
    end_line: int
    language: str
    symbol_name: str | None
    text: str


def _make_chunk_id(file_path: str, start_line: int, end_line: int) -> str:
    raw = f"{file_path}:{start_line}-{end_line}".encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def _window_lines(
    file_path: str,
    lines: list[str],
    language: str,
    *,
    max_lines: int = 80,
    overlap: int = 12,
    start_offset: int = 1,
    symbol_name: str | None = None,
) -> list[CodeChunk]:
    chunks: list[CodeChunk] = []
    if not lines:
        return chunks
    step = max(1, max_lines - overlap)
    idx = 0
    while idx < len(lines):
        window = lines[idx : idx + max_lines]
        text = "\n".join(window).strip()
        if text:
            start_line = start_offset + idx
            end_line = start_offset + idx + len(window) - 1
            chunks.append(
                CodeChunk(
                    chunk_id=_make_chunk_id(file_path, start_line, end_line),
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    language=language,
                    symbol_name=symbol_name,
                    text=text,
                )
            )
        if idx + max_lines >= len(lines):
            break
        idx += step
    return chunks


def chunk_repository(
    scanned_files: list[ScannedFile],
    symbols: list[SymbolRecord],
    *,
    max_lines: int = 80,
    overlap: int = 12,
    max_chunks: int = 2500,
) -> list[CodeChunk]:
    """Split repository files into symbol-aligned chunks with line-number provenance."""
    symbols_by_file: dict[str, list[SymbolRecord]] = {}
    for sym in symbols:
        if sym.kind in {"function", "async_function", "class", "model", "config"}:
            symbols_by_file.setdefault(sym.file_path, []).append(sym)

    chunks: list[CodeChunk] = []
    for item in scanned_files:
        rec = item.record
        if rec.extension not in _CHUNKABLE_EXTENSIONS and rec.language == "Unknown":
            continue
        lines = item.content.splitlines()
        if not lines:
            continue

        file_symbols = sorted(
            symbols_by_file.get(rec.path, []),
            key=lambda s: (s.start_line, -s.end_line),
        )

        if file_symbols:
            covered_until = 0
            for sym in file_symbols:
                start = max(1, sym.start_line)
                end = min(len(lines), max(start, sym.end_line))
                if end <= covered_until:
                    continue
                sym_lines = lines[start - 1 : end]
                chunks.extend(
                    _window_lines(
                        rec.path,
                        sym_lines,
                        rec.language,
                        max_lines=max_lines,
                        overlap=overlap,
                        start_offset=start,
                        symbol_name=sym.name,
                    )
                )
                covered_until = max(covered_until, end)
                if len(chunks) >= max_chunks:
                    return chunks[:max_chunks]

            # Add file-level header context if symbols didn't start at line 1
            first_start = file_symbols[0].start_line
            if first_start > 10:
                header_lines = lines[: min(first_start - 1, max_lines)]
                header_chunks = _window_lines(
                    rec.path,
                    header_lines,
                    rec.language,
                    max_lines=max_lines,
                    overlap=0,
                    start_offset=1,
                    symbol_name="module_header",
                )
                chunks.extend(header_chunks)
        else:
            chunks.extend(
                _window_lines(
                    rec.path,
                    lines,
                    rec.language,
                    max_lines=max_lines,
                    overlap=overlap,
                    start_offset=1,
                )
            )

        if len(chunks) >= max_chunks:
            return chunks[:max_chunks]

    return chunks
