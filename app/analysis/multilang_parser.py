"""Expanded multi-language parsers for Java, Go, Rust, and C++ (optional Tree-sitter)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.schemas.models import SymbolRecord


@dataclass
class MultiLangParseResult:
    """Extracted symbols, imports, and entry-point status for Java, Go, Rust, or C++."""

    symbols: list[SymbolRecord] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    is_entry_point: bool = False
    parser_backend: str = "regex"


_JAVA_IMPORT_RE = re.compile(r"^\s*import\s+(?:static\s+)?([A-Za-z0-9_.*]+)\s*;")
_JAVA_CLASS_RE = re.compile(
    r"^\s*(?:public|private|protected|abstract|final|\s)*\b(class|interface|enum|record)\s+([A-Za-z_]\w*)"
)
_JAVA_METHOD_RE = re.compile(
    r"^\s*(?:public|private|protected|static|final|synchronized|abstract|\s)+"
    r"[A-Za-z0-9_<>\[\]]+\s+([A-Za-z_]\w*)\s*\([^;]*\)\s*(?:throws\s+[^{]+)?\{"
)

_GO_IMPORT_SINGLE_RE = re.compile(r'^\s*import\s+"([^"]+)"')
_GO_IMPORT_LINE_RE = re.compile(r'^\s*(?:[A-Za-z_]\w*\s+)?"([^"]+)"')
_GO_FUNC_RE = re.compile(r"^\s*func\s+(?:\([^)]+\)\s*)?([A-Za-z_]\w*)\s*\(")
_GO_TYPE_RE = re.compile(r"^\s*type\s+([A-Za-z_]\w*)\s+(struct|interface)\b")

_RUST_USE_RE = re.compile(r"^\s*(?:pub\s+)?use\s+([A-Za-z0-9_:{}*,\s]+);")
_RUST_FN_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w*)")
_RUST_TYPE_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(struct|enum|trait)\s+([A-Za-z_]\w*)")

_CPP_INCLUDE_RE = re.compile(r'^\s*#\s*include\s+[<"]([^>"]+)[>"]')
_CPP_CLASS_RE = re.compile(r"^\s*(?:class|struct)\s+([A-Za-z_]\w*)")
_CPP_FUNC_RE = re.compile(
    r"^\s*(?:inline\s+|static\s+|virtual\s+|constexpr\s+)*"
    r"[A-Za-z0-9_:<>~*&]+\s+([A-Za-z_]\w*(?:::[A-Za-z_]\w*)?)\s*\([^;]*\)\s*(?:const\s*)?\{"
)


def parse_java_source(file_path: str, content: str) -> MultiLangParseResult:
    result = MultiLangParseResult()
    for line_no, line in enumerate(content.splitlines(), start=1):
        if m := _JAVA_IMPORT_RE.match(line):
            imp = m.group(1)
            result.imports.append(imp)
            result.symbols.append(
                SymbolRecord(
                    file_path=file_path,
                    name=imp,
                    kind="import",
                    start_line=line_no,
                    end_line=line_no,
                    signature=line.strip()[:160],
                )
            )
        elif m := _JAVA_CLASS_RE.match(line):
            kind = "model" if m.group(1) in {"interface", "record"} else "class"
            result.symbols.append(
                SymbolRecord(
                    file_path=file_path,
                    name=m.group(2),
                    kind=kind,
                    start_line=line_no,
                    end_line=line_no,
                    signature=line.strip()[:160],
                )
            )
        elif m := _JAVA_METHOD_RE.match(line):
            name = m.group(1)
            if name not in {"if", "for", "while", "switch", "catch"}:
                result.symbols.append(
                    SymbolRecord(
                        file_path=file_path,
                        name=name,
                        kind="method",
                        start_line=line_no,
                        end_line=line_no,
                        signature=line.strip()[:160],
                    )
                )
                if name == "main" and "static void main" in line:
                    result.is_entry_point = True
    return result


def parse_go_source(file_path: str, content: str) -> MultiLangParseResult:
    result = MultiLangParseResult()
    in_import_block = False
    for line_no, line in enumerate(content.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("import ("):
            in_import_block = True
            continue
        if in_import_block:
            if stripped.startswith(")"):
                in_import_block = False
                continue
            if m := _GO_IMPORT_LINE_RE.match(line):
                result.imports.append(m.group(1))
                result.symbols.append(
                    SymbolRecord(
                        file_path=file_path,
                        name=m.group(1),
                        kind="import",
                        start_line=line_no,
                        end_line=line_no,
                        signature=f'import "{m.group(1)}"',
                    )
                )
            continue

        if m := _GO_IMPORT_SINGLE_RE.match(line):
            result.imports.append(m.group(1))
            result.symbols.append(
                SymbolRecord(
                    file_path=file_path,
                    name=m.group(1),
                    kind="import",
                    start_line=line_no,
                    end_line=line_no,
                    signature=stripped[:160],
                )
            )
        elif m := _GO_TYPE_RE.match(line):
            kind = "model" if m.group(2) == "interface" else "class"
            result.symbols.append(
                SymbolRecord(
                    file_path=file_path,
                    name=m.group(1),
                    kind=kind,
                    start_line=line_no,
                    end_line=line_no,
                    signature=stripped[:160],
                )
            )
        elif m := _GO_FUNC_RE.match(line):
            name = m.group(1)
            result.symbols.append(
                SymbolRecord(
                    file_path=file_path,
                    name=name,
                    kind="function",
                    start_line=line_no,
                    end_line=line_no,
                    signature=stripped[:160],
                )
            )
            if name == "main":
                result.is_entry_point = True
    return result


def parse_rust_source(file_path: str, content: str) -> MultiLangParseResult:
    result = MultiLangParseResult()
    for line_no, line in enumerate(content.splitlines(), start=1):
        stripped = line.strip()
        if m := _RUST_USE_RE.match(line):
            imp = m.group(1).strip()
            result.imports.append(imp)
            result.symbols.append(
                SymbolRecord(
                    file_path=file_path,
                    name=imp,
                    kind="import",
                    start_line=line_no,
                    end_line=line_no,
                    signature=stripped[:160],
                )
            )
        elif m := _RUST_TYPE_RE.match(line):
            kind = "model" if m.group(1) in {"struct", "enum", "trait"} else "class"
            result.symbols.append(
                SymbolRecord(
                    file_path=file_path,
                    name=m.group(2),
                    kind=kind,
                    start_line=line_no,
                    end_line=line_no,
                    signature=stripped[:160],
                )
            )
        elif m := _RUST_FN_RE.match(line):
            name = m.group(1)
            kind = "async_function" if "async fn" in line else "function"
            result.symbols.append(
                SymbolRecord(
                    file_path=file_path,
                    name=name,
                    kind=kind,
                    start_line=line_no,
                    end_line=line_no,
                    signature=stripped[:160],
                )
            )
            if name == "main":
                result.is_entry_point = True
    return result


def parse_cpp_source(file_path: str, content: str) -> MultiLangParseResult:
    result = MultiLangParseResult()
    for line_no, line in enumerate(content.splitlines(), start=1):
        stripped = line.strip()
        if m := _CPP_INCLUDE_RE.match(line):
            imp = m.group(1)
            result.imports.append(imp)
            result.symbols.append(
                SymbolRecord(
                    file_path=file_path,
                    name=imp,
                    kind="import",
                    start_line=line_no,
                    end_line=line_no,
                    signature=stripped[:160],
                )
            )
        elif m := _CPP_CLASS_RE.match(line):
            result.symbols.append(
                SymbolRecord(
                    file_path=file_path,
                    name=m.group(1),
                    kind="class",
                    start_line=line_no,
                    end_line=line_no,
                    signature=stripped[:160],
                )
            )
        elif m := _CPP_FUNC_RE.match(line):
            name = m.group(1)
            if name not in {"if", "for", "while", "switch", "catch", "namespace"}:
                result.symbols.append(
                    SymbolRecord(
                        file_path=file_path,
                        name=name,
                        kind="function",
                        start_line=line_no,
                        end_line=line_no,
                        signature=stripped[:160],
                    )
                )
                if name == "main":
                    result.is_entry_point = True
    return result


def parse_extended_language(
    file_path: str,
    language: str,
    content: str,
) -> MultiLangParseResult | None:
    """Dispatch Java, Go, Rust, or C/C++ files to their respective static parsers."""
    if language == "Java":
        return parse_java_source(file_path, content)
    if language == "Go":
        return parse_go_source(file_path, content)
    if language == "Rust":
        return parse_rust_source(file_path, content)
    if language in {"C++", "C"}:
        return parse_cpp_source(file_path, content)
    return None
