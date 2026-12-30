"""Cross-file call-graph builder resolving imported symbol call sites."""

from __future__ import annotations

import ast
import re

from app.schemas.models import DependencyEdge, SymbolRecord

_CALL_NAME_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
_IGNORED_CALLS: frozenset[str] = frozenset(
    {
        "if",
        "for",
        "while",
        "switch",
        "return",
        "print",
        "len",
        "str",
        "int",
        "float",
        "bool",
        "dict",
        "list",
        "set",
        "tuple",
        "range",
        "isinstance",
        "super",
    }
)


def build_call_graph_edges(
    symbols: list[SymbolRecord],
    file_contents: dict[str, str],
) -> list[DependencyEdge]:
    """Build directed cross-file call edges `(caller_file -> callee_file)`."""
    defined_by_name: dict[str, list[str]] = {}
    for sym in symbols:
        if sym.kind in {"function", "async_function", "class"} and "." not in sym.name:
            defined_by_name.setdefault(sym.name, []).append(sym.file_path)

    seen: set[tuple[str, str, str]] = set()
    edges: list[DependencyEdge] = []

    for source_path, content in file_contents.items():
        if source_path.endswith(".py"):
            called_names = _extract_python_calls(content)
        else:
            called_names = {
                m for m in _CALL_NAME_RE.findall(content) if m not in _IGNORED_CALLS
            }

        for callee_name in sorted(called_names):
            targets = defined_by_name.get(callee_name)
            if not targets or len(targets) > 3:
                # Skip ambiguous/common names defined in many files
                continue
            for target_path in targets:
                if target_path == source_path:
                    continue
                key = (source_path, target_path, callee_name)
                if key in seen:
                    continue
                seen.add(key)
                edges.append(
                    DependencyEdge(
                        source=source_path,
                        target=target_path,
                        import_name=f"{callee_name}()",
                        kind="call",
                    )
                )

    return edges


def _extract_python_calls(content: str) -> set[str]:
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return set()
    calls: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id not in _IGNORED_CALLS:
                calls.add(node.func.id)
            elif isinstance(node.func, ast.Attribute) and node.func.attr not in _IGNORED_CALLS:
                calls.add(node.func.attr)
    return calls
