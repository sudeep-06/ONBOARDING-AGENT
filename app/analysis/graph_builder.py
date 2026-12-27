"""NetworkX dependency graph builder and Pyvis interactive HTML exporter."""

from __future__ import annotations

import html
import posixpath

import networkx as nx

from app.schemas.models import DependencyEdge, DependencyGraphResponse, FileRecord, GraphNode

_ROLE_COLORS: dict[str, str] = {
    "entrypoint": "#f59e0b",
    "api": "#3b82f6",
    "service": "#10b981",
    "data_model": "#8b5cf6",
    "ui": "#ec4899",
    "config": "#64748b",
    "test": "#94a3b8",
    "documentation": "#6b7280",
    "module": "#06b6d4",
    "other": "#475569",
}


def _build_python_module_index(file_paths: set[str]) -> dict[str, str]:
    index: dict[str, str] = {}
    for path in file_paths:
        if not path.endswith((".py", ".pyi")):
            continue
        without_ext = path.rsplit(".", maxsplit=1)[0]
        dotted = without_ext.replace("/", ".")
        index[dotted] = path
        if dotted.endswith(".__init__"):
            index[dotted[: -len(".__init__")]] = path
    return index


def resolve_python_import(
    source_path: str,
    module: str,
    level: int,
    module_index: dict[str, str],
) -> str | None:
    """Resolve a Python import statement to an internal repository file path."""
    if level > 0:
        source_dir = posixpath.dirname(source_path)
        parts = [p for p in source_dir.split("/") if p]
        ascend = max(0, level - 1)
        base_parts = parts[: max(0, len(parts) - ascend)]
        candidate = ".".join(base_parts + module.split(".")) if module else ".".join(base_parts)
        return module_index.get(candidate)

    if module in module_index:
        return module_index[module]

    # Try stripping trailing imported attribute (e.g., pkg.mod.Symbol -> pkg.mod)
    parts = module.split(".")
    while len(parts) > 1:
        parts.pop()
        joined = ".".join(parts)
        if joined in module_index:
            return module_index[joined]
    return None


def resolve_js_import(source_path: str, specifier: str, file_paths: set[str]) -> str | None:
    """Resolve a relative JS/TS import specifier to an internal repository file path."""
    if not specifier.startswith("."):
        return None
    base_dir = posixpath.dirname(source_path)
    joined = posixpath.normpath(posixpath.join(base_dir, specifier))
    candidates = [
        joined,
        f"{joined}.ts",
        f"{joined}.tsx",
        f"{joined}.js",
        f"{joined}.jsx",
        f"{joined}.mjs",
        f"{joined}/index.ts",
        f"{joined}/index.tsx",
        f"{joined}/index.js",
        f"{joined}/index.jsx",
    ]
    for candidate in candidates:
        if candidate in file_paths:
            return candidate
    return None


def build_dependency_edges(
    file_paths: set[str],
    python_imports: dict[str, list[tuple[str, int]]],
    js_imports: dict[str, list[str]],
) -> list[DependencyEdge]:
    """Build deduplicated internal module dependency edges."""
    module_index = _build_python_module_index(file_paths)
    seen: set[tuple[str, str]] = set()
    edges: list[DependencyEdge] = []

    for source, imports in python_imports.items():
        for module, level in imports:
            target = resolve_python_import(source, module, level, module_index)
            if target and target != source and (source, target) not in seen:
                seen.add((source, target))
                edges.append(
                    DependencyEdge(
                        source=source,
                        target=target,
                        import_name=f"{'.' * level}{module}" or ".",
                        kind="python_import",
                    )
                )

    for source, specs in js_imports.items():
        for spec in specs:
            target = resolve_js_import(source, spec, file_paths)
            if target and target != source and (source, target) not in seen:
                seen.add((source, target))
                edges.append(
                    DependencyEdge(
                        source=source,
                        target=target,
                        import_name=spec,
                        kind="js_import",
                    )
                )

    return edges


def build_graph_response(
    repo_id: str,
    files: list[FileRecord],
    edges: list[DependencyEdge],
    *,
    include_html: bool = False,
) -> DependencyGraphResponse:
    """Compute NetworkX centrality metrics and optionally render a Pyvis HTML graph."""
    graph: nx.DiGraph = nx.DiGraph()
    file_map = {f.path: f for f in files}

    for f in files:
        if f.role in {"documentation", "config"}:
            continue
        graph.add_node(f.path, language=f.language, role=f.role, is_entry_point=f.is_entry_point)

    for edge in edges:
        if edge.source not in graph:
            meta = file_map.get(edge.source)
            graph.add_node(
                edge.source,
                language=meta.language if meta else "Unknown",
                role=meta.role if meta else "module",
                is_entry_point=meta.is_entry_point if meta else False,
            )
        if edge.target not in graph:
            meta = file_map.get(edge.target)
            graph.add_node(
                edge.target,
                language=meta.language if meta else "Unknown",
                role=meta.role if meta else "module",
                is_entry_point=meta.is_entry_point if meta else False,
            )
        graph.add_edge(edge.source, edge.target, import_name=edge.import_name)

    centrality = nx.degree_centrality(graph) if len(graph.nodes) > 1 else dict.fromkeys(graph, 0.0)
    nodes: list[GraphNode] = []
    for node_id, attrs in graph.nodes(data=True):
        label = posixpath.basename(node_id)
        nodes.append(
            GraphNode(
                id=node_id,
                label=label,
                language=str(attrs.get("language", "Unknown")),
                role=str(attrs.get("role", "module")),
                in_degree=int(graph.in_degree(node_id)),
                out_degree=int(graph.out_degree(node_id)),
                centrality=round(float(centrality.get(node_id, 0.0)), 4),
                is_entry_point=bool(attrs.get("is_entry_point", False)),
            )
        )

    nodes.sort(key=lambda n: (-n.centrality, -n.in_degree, n.id))
    central_modules = [n.id for n in nodes[:10] if n.in_degree + n.out_degree > 0]
    entry_points = [n.id for n in nodes if n.is_entry_point]

    html_graph = render_pyvis_html(nodes, edges) if include_html else None
    return DependencyGraphResponse(
        repo_id=repo_id,
        nodes=nodes,
        edges=edges,
        central_modules=central_modules,
        entry_points=entry_points,
        html_graph=html_graph,
    )


def render_pyvis_html(nodes: list[GraphNode], edges: list[DependencyEdge]) -> str:
    """Render an interactive Pyvis network HTML string safely with escaped labels."""
    from pyvis.network import Network

    net = Network(
        height="620px",
        width="100%",
        directed=True,
        bgcolor="#0f172a",
        font_color="#e2e8f0",
        cdn_resources="in_line",
    )
    net.barnes_hut(gravity=-3000, central_gravity=0.25, spring_length=120)

    node_ids = {n.id for n in nodes}
    for n in nodes:
        color = _ROLE_COLORS.get(n.role, "#06b6d4")
        size = 16 + min(26, int(n.in_degree * 4 + n.out_degree * 1.5))
        title = (
            f"{html.escape(n.id)}\n"
            f"Role: {html.escape(n.role)} | Lang: {html.escape(n.language)}\n"
            f"In: {n.in_degree} | Out: {n.out_degree} | Centrality: {n.centrality}"
        )
        net.add_node(
            n.id,
            label=html.escape(n.label),
            title=title,
            color=color,
            size=size,
            shape="star" if n.is_entry_point else "dot",
        )

    for e in edges:
        if e.source in node_ids and e.target in node_ids:
            net.add_edge(e.source, e.target, title=html.escape(e.import_name), color="#64748b")

    return str(net.generate_html(notebook=False))
