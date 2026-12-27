"""Framework, dependency, and file-responsibility detection."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

from app.ingestion.scanner import ScannedFile

_FRAMEWORK_MAP: dict[str, str] = {
    "fastapi": "FastAPI",
    "flask": "Flask",
    "django": "Django",
    "starlette": "Starlette",
    "streamlit": "Streamlit",
    "sqlalchemy": "SQLAlchemy",
    "sqlmodel": "SQLModel",
    "pydantic": "Pydantic",
    "pytest": "Pytest",
    "celery": "Celery",
    "torch": "PyTorch",
    "tensorflow": "TensorFlow",
    "scikit-learn": "scikit-learn",
    "sentence-transformers": "Sentence Transformers",
    "faiss-cpu": "FAISS",
    "langchain": "LangChain",
    "react": "React",
    "next": "Next.js",
    "vue": "Vue.js",
    "nuxt": "Nuxt",
    "angular": "Angular",
    "svelte": "Svelte",
    "express": "Express.js",
    "fastify": "Fastify",
    "nestjs": "NestJS",
    "@nestjs/core": "NestJS",
    "tailwindcss": "Tailwind CSS",
    "prisma": "Prisma",
    "mongoose": "Mongoose",
}

_DEP_NAME_RE = re.compile(r"^([A-Za-z0-9_.\-@/]+)")


def _normalize_dep(raw: str) -> str:
    match = _DEP_NAME_RE.match(raw.strip())
    return match.group(1).lower() if match else ""


def extract_dependencies(files: list[ScannedFile]) -> list[str]:
    """Extract declared dependencies from Python and Node manifest files."""
    deps: set[str] = set()

    for item in files:
        name = Path(item.record.path).name.lower()

        if name.startswith("requirements") and name.endswith(".txt"):
            for line in item.content.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith(("#", "-")):
                    continue
                dep = _normalize_dep(stripped.split("[")[0])
                if dep:
                    deps.add(dep)

        elif name == "pyproject.toml":
            try:
                data = tomllib.loads(item.content)
            except tomllib.TOMLDecodeError:
                continue
            project_deps = data.get("project", {}).get("dependencies", [])
            if isinstance(project_deps, list):
                for entry in project_deps:
                    if isinstance(entry, str):
                        dep = _normalize_dep(entry.split("[")[0])
                        if dep:
                            deps.add(dep)
            optional = data.get("project", {}).get("optional-dependencies", {})
            if isinstance(optional, dict):
                for group in optional.values():
                    if isinstance(group, list):
                        for entry in group:
                            if isinstance(entry, str):
                                dep = _normalize_dep(entry.split("[")[0])
                                if dep:
                                    deps.add(dep)
            poetry_deps = data.get("tool", {}).get("poetry", {}).get("dependencies", {})
            if isinstance(poetry_deps, dict):
                for key in poetry_deps:
                    if key.lower() != "python":
                        deps.add(key.lower())

        elif name == "package.json":
            try:
                data = json.loads(item.content)
            except json.JSONDecodeError:
                continue
            for section in ("dependencies", "devDependencies"):
                block = data.get(section, {})
                if isinstance(block, dict):
                    for key in block:
                        deps.add(key.lower())

    return sorted(deps)


def detect_frameworks(dependencies: list[str], files: list[ScannedFile]) -> list[str]:
    """Detect frameworks and major libraries from dependencies and marker files."""
    found: set[str] = set()
    for dep in dependencies:
        label = _FRAMEWORK_MAP.get(dep)
        if label:
            found.add(label)

    filenames = {Path(f.record.path).name.lower() for f in files}
    if "manage.py" in filenames:
        found.add("Django")
    if filenames & {"next.config.js", "next.config.mjs", "next.config.ts"}:
        found.add("Next.js")
    if "dockerfile" in filenames:
        found.add("Docker")
    return sorted(found)


def classify_file_role(rel_path: str) -> str:
    """Classify a file's architectural responsibility using path & naming conventions."""
    lower = rel_path.lower()
    parts = set(lower.split("/"))
    filename = lower.rsplit("/", maxsplit=1)[-1]

    if "tests" in parts or "test" in parts or filename.startswith("test_") or ".spec." in filename:
        return "test"
    if filename.endswith((".md", ".rst")) or "docs" in parts:
        return "documentation"
    if filename in {
        "dockerfile",
        "docker-compose.yml",
        "docker-compose.yaml",
        "makefile",
        "pyproject.toml",
        "requirements.txt",
        "package.json",
        "tsconfig.json",
        ".gitignore",
        ".env.example",
    } or ".github" in parts:
        return "config"
    if any(k in parts for k in ("routes", "routers", "api", "endpoints", "controllers")):
        return "api"
    if any(k in parts for k in ("models", "schemas", "entities", "migrations", "db", "database")):
        return "data_model"
    if any(k in parts for k in ("frontend", "ui", "views", "pages", "components", "templates")):
        return "ui"
    if any(k in parts for k in ("services", "core", "utils", "lib", "helpers")):
        return "service"
    if filename in {"main.py", "app.py", "server.py", "wsgi.py", "asgi.py", "manage.py"}:
        return "entrypoint"
    if filename in {"index.js", "index.ts", "server.js", "server.ts", "app.js", "app.ts"}:
        return "entrypoint"
    if "config" in filename or "settings" in filename:
        return "config"
    return "module"
