"""Tree-sitter static analyzer for JavaScript, TypeScript, and TSX files."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import tree_sitter_javascript as tsjs
import tree_sitter_typescript as tsts
from tree_sitter import Language, Node, Parser

from app.schemas.models import SymbolRecord

_JS_LANGUAGE = Language(tsjs.language())
_TS_LANGUAGE = Language(tsts.language_typescript())
_TSX_LANGUAGE = Language(tsts.language_tsx())

_IMPORT_SPEC_RE = re.compile(r"""(?:from\s+|require\(\s*)['"]([^'"]+)['"]""")


@dataclass
class TSParseResult:
    """Extracted symbols and import specifiers from a JS/TS/TSX file."""

    symbols: list[SymbolRecord] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    is_entry_point: bool = False


def _select_language(extension: str) -> Language | None:
    ext = extension.lower()
    if ext in {".js", ".mjs", ".cjs", ".jsx"}:
        return _JS_LANGUAGE
    if ext in {".ts", ".mts"}:
        return _TS_LANGUAGE
    if ext == ".tsx":
        return _TSX_LANGUAGE
    return None


def _node_text(node: Node, source_bytes: bytes) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="ignore")


def _child_text(node: Node, field_name: str, source_bytes: bytes) -> str | None:
    child = node.child_by_field_name(field_name)
    if child is None:
        return None
    return _node_text(child, source_bytes).strip()


def parse_js_ts_source(file_path: str, extension: str, content: str) -> TSParseResult:
    """Parse JavaScript/TypeScript/TSX source code using Tree-sitter."""
    result = TSParseResult()
    language = _select_language(extension)
    if language is None:
        return result

    parser = Parser(language)
    source_bytes = content.encode("utf-8", errors="ignore")
    tree = parser.parse(source_bytes)
    root = tree.root_node

    def visit(node: Node) -> None:
        ntype = node.type
        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1

        if ntype in {"import_statement", "import_clause"}:
            text = _node_text(node, source_bytes)
            for match in _IMPORT_SPEC_RE.findall(text):
                if match not in result.imports:
                    result.imports.append(match)
                    result.symbols.append(
                        SymbolRecord(
                            file_path=file_path,
                            name=match,
                            kind="import",
                            start_line=start_line,
                            end_line=end_line,
                            signature=text.splitlines()[0][:160],
                        )
                    )
            return

        if ntype == "function_declaration":
            name = _child_text(node, "name", source_bytes)
            if name:
                result.symbols.append(
                    SymbolRecord(
                        file_path=file_path,
                        name=name,
                        kind="function",
                        start_line=start_line,
                        end_line=end_line,
                        signature=f"function {name}(...)",
                    )
                )

        elif ntype == "class_declaration":
            name = _child_text(node, "name", source_bytes)
            if name:
                result.symbols.append(
                    SymbolRecord(
                        file_path=file_path,
                        name=name,
                        kind="class",
                        start_line=start_line,
                        end_line=end_line,
                        signature=f"class {name}",
                    )
                )

        elif ntype in {"interface_declaration", "type_alias_declaration"}:
            name = _child_text(node, "name", source_bytes)
            if name:
                result.symbols.append(
                    SymbolRecord(
                        file_path=file_path,
                        name=name,
                        kind="model",
                        start_line=start_line,
                        end_line=end_line,
                        signature=f"{ntype.split('_')[0]} {name}",
                    )
                )

        elif ntype == "lexical_declaration":
            for child in node.children:
                if child.type != "variable_declarator":
                    continue
                name = _child_text(child, "name", source_bytes)
                value = child.child_by_field_name("value")
                if name and value and value.type == "arrow_function":
                    result.symbols.append(
                        SymbolRecord(
                            file_path=file_path,
                            name=name,
                            kind="function",
                            start_line=start_line,
                            end_line=end_line,
                            signature=f"const {name} = (...) => ...",
                        )
                    )

        for child in node.children:
            visit(child)

    visit(root)

    # CommonJS require() fallback
    for match in _IMPORT_SPEC_RE.findall(content):
        if match not in result.imports:
            result.imports.append(match)

    lower_name = file_path.rsplit("/", maxsplit=1)[-1].lower()
    if lower_name in {"index.js", "index.ts", "server.js", "server.ts", "app.js", "app.ts"}:
        result.is_entry_point = True

    return result
