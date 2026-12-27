"""Static API endpoint extraction for Python and JavaScript/TypeScript frameworks."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from app.schemas.models import ApiEndpointRecord

_PYTHON_HTTP_METHODS: frozenset[str] = frozenset(
    {"get", "post", "put", "patch", "delete", "options", "head", "route", "api_route"}
)

_EXPRESS_ROUTE_RE = re.compile(
    r"""\b(?:app|router)\.(get|post|put|patch|delete|options|head|all)\s*\(\s*['"]([^'"]+)['"]""",
    re.IGNORECASE,
)
_NEXT_METHOD_RE = re.compile(
    r"""export\s+(?:async\s+)?function\s+(GET|POST|PUT|PATCH|DELETE|OPTIONS|HEAD)\b"""
)
_DJANGO_PATH_RE = re.compile(r"""\b(?:re_)?path\s*\(\s*['"]([^'"]*)['"]\s*,\s*([A-Za-z0-9_.]+)""")


def extract_python_endpoints(file_path: str, content: str) -> list[ApiEndpointRecord]:
    """Extract FastAPI/Flask/Starlette and Django route definitions using AST + regex."""
    endpoints: list[ApiEndpointRecord] = []
    try:
        tree = ast.parse(content, filename=file_path)
    except SyntaxError:
        return endpoints

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call):
                continue
            func = decorator.func
            if not isinstance(func, ast.Attribute):
                continue
            attr = func.attr.lower()
            if attr not in _PYTHON_HTTP_METHODS:
                continue
            if not decorator.args:
                continue
            first_arg = decorator.args[0]
            if not isinstance(first_arg, ast.Constant) or not isinstance(first_arg.value, str):
                continue
            route_path = first_arg.value
            owner = func.value.id.lower() if isinstance(func.value, ast.Name) else ""

            if attr == "route":
                framework = "Flask"
                methods = ["GET"]
                for kw in decorator.keywords:
                    if kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple)):
                        extracted = [
                            str(elt.value).upper()
                            for elt in kw.value.elts
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                        ]
                        if extracted:
                            methods = extracted
            elif attr == "api_route":
                framework = "FastAPI"
                methods = ["GET"]
                for kw in decorator.keywords:
                    if kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple)):
                        extracted = [
                            str(elt.value).upper()
                            for elt in kw.value.elts
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                        ]
                        if extracted:
                            methods = extracted
            else:
                framework = "FastAPI" if "router" in owner or "app" in owner else "Python API"
                methods = [attr.upper()]

            for method in methods:
                endpoints.append(
                    ApiEndpointRecord(
                        file_path=file_path,
                        method=method,
                        path=route_path,
                        handler_name=node.name,
                        framework=framework,
                        line_number=decorator.lineno,
                    )
                )

    # Lightweight Django urls.py pattern support
    if Path(file_path).name == "urls.py":
        for line_no, line in enumerate(content.splitlines(), start=1):
            for route_path, handler in _DJANGO_PATH_RE.findall(line):
                endpoints.append(
                    ApiEndpointRecord(
                        file_path=file_path,
                        method="ANY",
                        path="/" + route_path.lstrip("/"),
                        handler_name=handler,
                        framework="Django",
                        line_number=line_no,
                    )
                )

    return endpoints


def extract_js_ts_endpoints(file_path: str, content: str) -> list[ApiEndpointRecord]:
    """Extract Express/Fastify and Next.js App Router API routes."""
    endpoints: list[ApiEndpointRecord] = []

    for line_no, line in enumerate(content.splitlines(), start=1):
        for method, route_path in _EXPRESS_ROUTE_RE.findall(line):
            endpoints.append(
                ApiEndpointRecord(
                    file_path=file_path,
                    method=method.upper(),
                    path=route_path,
                    handler_name=None,
                    framework="Express.js",
                    line_number=line_no,
                )
            )

    normalized = file_path.replace("\\", "/")
    if "/api/" in normalized and normalized.endswith(("route.ts", "route.js")):
        api_segment = normalized.split("/api/", maxsplit=1)[1]
        route_path = "/api/" + api_segment.rsplit("/", maxsplit=1)[0]
        for line_no, line in enumerate(content.splitlines(), start=1):
            for method in _NEXT_METHOD_RE.findall(line):
                endpoints.append(
                    ApiEndpointRecord(
                        file_path=file_path,
                        method=method.upper(),
                        path=route_path.rstrip("/") or "/api",
                        handler_name=method.upper(),
                        framework="Next.js",
                        line_number=line_no,
                    )
                )

    return endpoints
