"""End-to-end repository analysis pipeline orchestrator."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from app.analysis.api_extractor import extract_js_ts_endpoints, extract_python_endpoints
from app.analysis.call_graph import build_call_graph_edges
from app.analysis.detector import classify_file_role, detect_frameworks, extract_dependencies
from app.analysis.graph_builder import build_dependency_edges, build_graph_response
from app.analysis.multilang_parser import parse_extended_language
from app.analysis.python_parser import parse_python_source
from app.analysis.treesitter_parser import parse_js_ts_source
from app.config import Settings
from app.core.logging import get_logger
from app.core.security import validate_github_url
from app.db.sqlite import SQLiteStore
from app.ingestion.cloner import SafeGitCloner
from app.ingestion.github_client import GitHubClient
from app.ingestion.scanner import ScannedFile, scan_repository
from app.schemas.models import (
    AnalysisSummary,
    ApiEndpointRecord,
    RepoMetadata,
    RepoStatus,
    SymbolRecord,
)

logger = get_logger(__name__)

# Optional callback signature: (repo_id, scanned_files, symbols) -> indexed_chunk_count
IndexCallback = Callable[[str, list[ScannedFile], list[SymbolRecord]], int]


class AnalysisPipeline:
    """Coordinates ingestion, static analysis, graph generation, and persistence."""

    def __init__(self, settings: Settings, store: SQLiteStore) -> None:
        self.settings = settings
        self.store = store
        self.github = GitHubClient(settings)
        self.cloner = SafeGitCloner(settings)

    def analyze_local_directory(
        self,
        repo_path: Path,
        repo_meta: RepoMetadata,
        *,
        index_callback: IndexCallback | None = None,
    ) -> AnalysisSummary:
        """Analyze an already-cloned local repository directory and persist all results."""
        start = time.perf_counter()
        scan = scan_repository(repo_path, self.settings)

        all_symbols: list[SymbolRecord] = []
        all_endpoints: list[ApiEndpointRecord] = []
        python_imports: dict[str, list[tuple[str, int]]] = {}
        js_imports: dict[str, list[str]] = {}

        for scanned in scan.files:
            rec = scanned.record
            rec.role = classify_file_role(rec.path)

            if rec.language == "Python":
                parsed_py = parse_python_source(rec.path, scanned.content)
                all_symbols.extend(parsed_py.symbols)
                python_imports[rec.path] = [(imp.module, imp.level) for imp in parsed_py.imports]
                if parsed_py.is_entry_point or rec.role == "entrypoint":
                    rec.is_entry_point = True
                all_endpoints.extend(extract_python_endpoints(rec.path, scanned.content))

            elif rec.language in {"JavaScript", "TypeScript"}:
                parsed_ts = parse_js_ts_source(rec.path, rec.extension, scanned.content)
                all_symbols.extend(parsed_ts.symbols)
                js_imports[rec.path] = parsed_ts.imports
                if parsed_ts.is_entry_point or rec.role == "entrypoint":
                    rec.is_entry_point = True
                all_endpoints.extend(extract_js_ts_endpoints(rec.path, scanned.content))

            elif (parsed_ext := parse_extended_language(rec.path, rec.language, scanned.content)):
                all_symbols.extend(parsed_ext.symbols)
                if parsed_ext.is_entry_point or rec.role == "entrypoint":
                    rec.is_entry_point = True

        file_records = [f.record for f in scan.files]
        file_paths = {f.path for f in file_records}
        edges = build_dependency_edges(file_paths, python_imports, js_imports)
        call_edges = build_call_graph_edges(
            all_symbols, {f.record.path: f.content for f in scan.files}
        )
        edges.extend(call_edges)
        dependencies = extract_dependencies(scan.files)
        frameworks = detect_frameworks(dependencies, scan.files)

        indexed_chunks = 0
        if index_callback is not None:
            indexed_chunks = index_callback(repo_meta.repo_id, scan.files, all_symbols)

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        repo_meta.status = RepoStatus.READY
        repo_meta.error_message = None
        repo_meta.total_files = len(file_records)
        repo_meta.total_lines = scan.total_lines
        repo_meta.indexed_chunks = indexed_chunks
        repo_meta.processing_time_ms = elapsed_ms

        self.store.upsert_repository(repo_meta)
        self.store.save_repo_stack(
            repo_meta.repo_id, frameworks=frameworks, dependencies=dependencies
        )
        self.store.replace_files(repo_meta.repo_id, file_records)
        self.store.replace_symbols(repo_meta.repo_id, all_symbols)
        self.store.replace_endpoints(repo_meta.repo_id, all_endpoints)
        self.store.replace_dependencies(repo_meta.repo_id, edges)
        self.store.replace_secret_findings(repo_meta.repo_id, scan.secret_findings)

        logger.info(
            "Analyzed repo %s in %d ms: %d files, %d symbols, %d endpoints, %d edges",
            repo_meta.repo_id,
            elapsed_ms,
            len(file_records),
            len(all_symbols),
            len(all_endpoints),
            len(edges),
        )
        return self.build_summary(repo_meta.repo_id)

    async def ingest_and_analyze(
        self,
        repo_url: str,
        *,
        owner_id: str | None = None,
        index_callback: IndexCallback | None = None,
        progress_callback: Callable[[str, int, str], None] | None = None,
    ) -> AnalysisSummary:
        """Validate URL, fetch GitHub metadata, safely clone, analyze, and clean up."""
        def _report(stage: str, pct: int, msg: str) -> None:
            if progress_callback is not None:
                progress_callback(stage, pct, msg)

        _report("validating", 10, "Validating GitHub URL and fetching metadata")
        parsed = validate_github_url(repo_url)
        meta = await self.github.fetch_metadata(parsed)
        meta.owner_id = owner_id
        meta.status = RepoStatus.ANALYZING
        self.store.upsert_repository(meta)

        try:
            _report("cloning", 25, f"Cloning {parsed.owner}/{parsed.repo} safely")
            with self.cloner.cloned_repo(parsed, expected_size_kb=meta.size_kb) as repo_path:
                _report("analyzing", 55, "Scanning files, AST, endpoints, and dependency graph")
                summary = self.analyze_local_directory(
                    repo_path, meta, index_callback=index_callback
                )
                _report("completed", 100, "Analysis complete")
                return summary
        except Exception as exc:
            self.store.update_repo_status(
                meta.repo_id,
                RepoStatus.FAILED,
                error_message=str(exc)[:500],
            )
            raise

    def build_summary(self, repo_id: str) -> AnalysisSummary:
        """Construct an aggregated AnalysisSummary directly from SQLite."""
        repo = self.store.get_repository(repo_id)
        if repo is None:
            raise KeyError(f"Repository {repo_id} not found")

        files = self.store.get_files(repo_id)
        symbols = self.store.get_symbols(repo_id)
        endpoints = self.store.get_endpoints(repo_id)
        edges = self.store.get_dependencies(repo_id)
        secrets = self.store.get_secret_findings(repo_id)
        frameworks, dependencies = self.store.get_repo_stack(repo_id)

        languages = dict(
            Counter(f.language for f in files if f.language != "Unknown").most_common()
        )
        role_counts = dict(Counter(f.role for f in files).most_common())
        symbol_counts = dict(Counter(s.kind for s in symbols).most_common())

        graph_resp = build_graph_response(repo_id, files, edges, include_html=False)
        return AnalysisSummary(
            repo=repo,
            languages=languages,
            frameworks=frameworks,
            dependencies=dependencies,
            role_counts=role_counts,
            symbol_counts=symbol_counts,
            endpoint_count=len(endpoints),
            secret_finding_count=len(secrets),
            entry_points=graph_resp.entry_points,
            central_modules=graph_resp.central_modules,
        )
