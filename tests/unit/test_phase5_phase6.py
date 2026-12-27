"""Unit & integration tests for Phase 5 (static analysis) and Phase 6 (graph & pipeline)."""

from __future__ import annotations

from pathlib import Path

from app.analysis.api_extractor import extract_js_ts_endpoints, extract_python_endpoints
from app.analysis.detector import classify_file_role, detect_frameworks, extract_dependencies
from app.analysis.graph_builder import build_dependency_edges, build_graph_response
from app.analysis.pipeline import AnalysisPipeline
from app.analysis.python_parser import parse_python_source
from app.analysis.treesitter_parser import parse_js_ts_source
from app.config import Settings
from app.db.sqlite import SQLiteStore
from app.ingestion.scanner import scan_repository
from app.schemas.models import RepoMetadata


def _make_settings(tmp_path: Path) -> Settings:
    settings = Settings(
        repomind_data_dir=tmp_path / "data",
        repomind_temp_dir=tmp_path / "tmp_repos",
    )
    settings.ensure_directories()
    return settings


def test_python_parser_extracts_symbols_models_configs_and_entrypoint() -> None:
    code = '''
from fastapi import APIRouter
from app.config import Settings

class AppSettings(Settings):
    debug: bool = False

class User(BaseModel):
    name: str

class UserService:
    def get_user(self, user_id: str) -> str:
        """Fetch user by ID."""
        return user_id

async def run_job() -> None:
    """Background task."""
    return None

if __name__ == "__main__":
    print("start")
'''
    result = parse_python_source("app/main.py", code)
    assert result.parse_error is None
    assert result.is_entry_point is True
    kinds = {(s.name, s.kind) for s in result.symbols}
    assert ("AppSettings", "config") in kinds
    assert ("User", "model") in kinds
    assert ("UserService", "class") in kinds
    assert ("UserService.get_user", "method") in kinds
    assert ("run_job", "async_function") in kinds
    assert len(result.imports) == 2


def test_treesitter_parser_js_and_ts() -> None:
    ts_code = """
import express from 'express';
import { helper } from './utils';

export interface Item {
  id: string;
}

export class ItemService {}

export function listItems() {
  return [];
}

export const createItem = (name: string) => ({ name });
"""
    parsed = parse_js_ts_source("src/index.ts", ".ts", ts_code)
    assert parsed.is_entry_point is True
    assert "express" in parsed.imports
    assert "./utils" in parsed.imports
    names = {s.name for s in parsed.symbols}
    assert {"Item", "ItemService", "listItems", "createItem"}.issubset(names)


def test_api_extractor_fastapi_flask_django_express_nextjs() -> None:
    py_code = """
@router.get("/items")
async def get_items():
    return []

@app.route("/login", methods=["GET", "POST"])
def login():
    return "ok"
"""
    py_eps = extract_python_endpoints("app/api/items.py", py_code)
    assert {(e.method, e.path) for e in py_eps} == {
        ("GET", "/items"),
        ("GET", "/login"),
        ("POST", "/login"),
    }

    django_urls = 'path("users/", views.users_view)\n'
    dj_eps = extract_python_endpoints("myproj/urls.py", django_urls)
    assert dj_eps[0].framework == "Django"
    assert dj_eps[0].path == "/users/"

    express_code = "router.post('/orders', createOrder);\n"
    ex_eps = extract_js_ts_endpoints("src/routes/orders.ts", express_code)
    assert (ex_eps[0].method, ex_eps[0].path, ex_eps[0].framework) == (
        "POST",
        "/orders",
        "Express.js",
    )

    next_code = "export async function GET() { return new Response('ok'); }\n"
    nx_eps = extract_js_ts_endpoints("src/app/api/health/route.ts", next_code)
    assert (nx_eps[0].method, nx_eps[0].path, nx_eps[0].framework) == (
        "GET",
        "/api/health",
        "Next.js",
    )


def test_pipeline_end_to_end_on_local_fixture(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    store = SQLiteStore(settings.sqlite_db_path)
    repo_dir = tmp_path / "sample_repo"
    (repo_dir / "app").mkdir(parents=True)
    (repo_dir / "frontend").mkdir(parents=True)
    (repo_dir / "tests").mkdir(parents=True)

    (repo_dir / "pyproject.toml").write_text(
        '[project]\nname = "demo"\ndependencies = ["fastapi>=0.115", "pydantic>=2"]\n',
        encoding="utf-8",
    )
    (repo_dir / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "app" / "service.py").write_text(
        "def compute(x: int) -> int:\n    return x + 1\n", encoding="utf-8"
    )
    (repo_dir / "app" / "main.py").write_text(
        "from fastapi import FastAPI\n"
        "from app.service import compute\n\n"
        "app = FastAPI()\n\n"
        "@app.get('/compute')\n"
        "def run_compute():\n"
        "    return {'v': compute(1)}\n\n"
        "if __name__ == '__main__':\n"
        "    pass\n",
        encoding="utf-8",
    )
    (repo_dir / "frontend" / "utils.ts").write_text(
        "export const fmt = (n: number) => String(n);\n", encoding="utf-8"
    )
    (repo_dir / "frontend" / "index.ts").write_text(
        "import { fmt } from './utils';\nexport const render = () => fmt(1);\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_demo.py").write_text("def test_ok(): assert True\n")

    scan = scan_repository(repo_dir, settings)
    deps = extract_dependencies(scan.files)
    assert "fastapi" in deps
    assert "FastAPI" in detect_frameworks(deps, scan.files)
    assert classify_file_role("tests/test_demo.py") == "test"

    pipeline = AnalysisPipeline(settings, store)
    meta = RepoMetadata(
        repo_id="fixture01",
        owner="acme",
        name="sample",
        canonical_url="https://github.com/acme/sample",
    )
    summary = pipeline.analyze_local_directory(repo_dir, meta)
    assert summary.repo.status.value == "ready"
    assert summary.endpoint_count == 1
    assert "FastAPI" in summary.frameworks
    assert "app/main.py" in summary.entry_points

    edges = store.get_dependencies("fixture01")
    edge_pairs = {(e.source, e.target) for e in edges}
    assert ("app/main.py", "app/service.py") in edge_pairs
    assert ("frontend/index.ts", "frontend/utils.ts") in edge_pairs

    graph = build_graph_response(
        "fixture01", store.get_files("fixture01"), edges, include_html=True
    )
    assert graph.html_graph is not None
    assert "vis-network" in graph.html_graph or "html" in graph.html_graph.lower()

    # Direct helper check
    built = build_dependency_edges(
        {"app/main.py", "app/service.py"},
        {"app/main.py": [("app.service", 0)]},
        {},
    )
    assert len(built) == 1
