"""Python AST-based static analyzer for symbols, imports, models, configs, and entry points."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

from app.schemas.models import SymbolRecord

_MODEL_BASES: frozenset[str] = frozenset(
    {"BaseModel", "Base", "Model", "SQLModel", "Document", "TypedDict"}
)
_CONFIG_BASES: frozenset[str] = frozenset({"BaseSettings", "Settings"})


@dataclass
class ParsedImport:
    """Extracted import statement with resolved module text."""

    module: str
    names: list[str] = field(default_factory=list)
    level: int = 0
    line_number: int = 1


@dataclass
class PythonParseResult:
    """Structured output of parsing a single Python source file."""

    symbols: list[SymbolRecord] = field(default_factory=list)
    imports: list[ParsedImport] = field(default_factory=list)
    is_entry_point: bool = False
    parse_error: str | None = None


def _base_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _format_function_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    args = [arg.arg for arg in node.args.args]
    if node.args.vararg:
        args.append(f"*{node.args.vararg.arg}")
    for kw in node.args.kwonlyargs:
        args.append(kw.arg)
    if node.args.kwarg:
        args.append(f"**{node.args.kwarg.arg}")
    returns = ""
    if node.returns is not None:
        try:
            returns = f" -> {ast.unparse(node.returns)}"
        except Exception:
            returns = ""
    return f"{prefix} {node.name}({', '.join(args)}){returns}"


def _clean_docstring(node: ast.AST) -> str | None:
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
        return None
    doc = ast.get_docstring(node)
    if not doc:
        return None
    return doc.strip().splitlines()[0][:200]


def _is_main_guard(node: ast.If) -> bool:
    test = node.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return False
    if not isinstance(test.ops[0], ast.Eq):
        return False
    left = test.left
    right = test.comparators[0]
    return (
        isinstance(left, ast.Name)
        and left.id == "__name__"
        and isinstance(right, ast.Constant)
        and right.value == "__main__"
    )


def parse_python_source(file_path: str, content: str) -> PythonParseResult:
    """Safely parse Python source using `ast` without executing any code."""
    result = PythonParseResult()
    try:
        tree = ast.parse(content, filename=file_path)
    except SyntaxError as exc:
        result.parse_error = f"SyntaxError at line {exc.lineno}: {exc.msg}"
        return result

    for node in tree.body:
        if isinstance(node, ast.If) and _is_main_guard(node):
            result.is_entry_point = True
            continue

        if isinstance(node, ast.Import):
            for alias in node.names:
                result.imports.append(
                    ParsedImport(module=alias.name, names=[], level=0, line_number=node.lineno)
                )
                result.symbols.append(
                    SymbolRecord(
                        file_path=file_path,
                        name=alias.name,
                        kind="import",
                        start_line=node.lineno,
                        end_line=node.end_lineno or node.lineno,
                        signature=f"import {alias.name}",
                    )
                )
            continue

        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            names = [alias.name for alias in node.names]
            result.imports.append(
                ParsedImport(module=module, names=names, level=node.level, line_number=node.lineno)
            )
            prefix = "." * node.level
            sig_mod = f"{prefix}{module}"
            result.symbols.append(
                SymbolRecord(
                    file_path=file_path,
                    name=sig_mod or ",".join(names[:3]),
                    kind="import",
                    start_line=node.lineno,
                    end_line=node.end_lineno or node.lineno,
                    signature=f"from {sig_mod} import {', '.join(names[:5])}",
                )
            )
            continue

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            kind = "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function"
            result.symbols.append(
                SymbolRecord(
                    file_path=file_path,
                    name=node.name,
                    kind=kind,
                    start_line=node.lineno,
                    end_line=node.end_lineno or node.lineno,
                    signature=_format_function_signature(node),
                    docstring=_clean_docstring(node),
                )
            )
            continue

        if isinstance(node, ast.ClassDef):
            bases = [_base_name(b) for b in node.bases]
            if any(b in _CONFIG_BASES for b in bases) or node.name.endswith("Settings"):
                kind = "config"
            elif any(b in _MODEL_BASES for b in bases):
                kind = "model"
            else:
                kind = "class"

            base_text = f"({', '.join(b for b in bases if b)})" if any(bases) else ""
            result.symbols.append(
                SymbolRecord(
                    file_path=file_path,
                    name=node.name,
                    kind=kind,
                    start_line=node.lineno,
                    end_line=node.end_lineno or node.lineno,
                    signature=f"class {node.name}{base_text}",
                    docstring=_clean_docstring(node),
                )
            )
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    result.symbols.append(
                        SymbolRecord(
                            file_path=file_path,
                            name=f"{node.name}.{item.name}",
                            kind="method",
                            start_line=item.lineno,
                            end_line=item.end_lineno or item.lineno,
                            signature=_format_function_signature(item),
                            docstring=_clean_docstring(item),
                        )
                    )

    return result
