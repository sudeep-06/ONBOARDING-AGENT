"""Generates the 6 core RepoMind technical Markdown documents and ZIP bundles."""

from __future__ import annotations

import io
import zipfile
from datetime import UTC, datetime

from app.analysis.pipeline import AnalysisPipeline
from app.core.exceptions import NotFoundError
from app.db.sqlite import SQLiteStore
from app.schemas.models import DocType, GeneratedDocument

_DOC_TITLES: dict[DocType, str] = {
    DocType.PROJECT_OVERVIEW: "Project Overview",
    DocType.ARCHITECTURE: "Architecture Documentation",
    DocType.API_REFERENCE: "API Reference",
    DocType.DEPENDENCIES: "Dependency Documentation",
    DocType.GETTING_STARTED: "Getting Started Guide",
    DocType.TECH_STACK: "Technology Stack Report",
}


class DocumentationGenerator:
    """Builds structured, verifiable Markdown documentation from persisted analysis."""

    def __init__(self, store: SQLiteStore, pipeline: AnalysisPipeline) -> None:
        self.store = store
        self.pipeline = pipeline

    def generate_all(self, repo_id: str) -> list[GeneratedDocument]:
        """Generate and persist all 6 documentation artifacts for a repository."""
        repo = self.store.get_repository(repo_id)
        if repo is None:
            raise NotFoundError(f"Repository '{repo_id}' was not found.")

        summary = self.pipeline.build_summary(repo_id)
        files = self.store.get_files(repo_id)
        endpoints = self.store.get_endpoints(repo_id)
        edges = self.store.get_dependencies(repo_id)
        secrets = self.store.get_secret_findings(repo_id)
        now = datetime.now(UTC)

        lang_lines = [f"- **{lang}**: {count} files" for lang, count in summary.languages.items()]
        fw_lines = [f"- {fw}" for fw in summary.frameworks] or ["- None explicitly detected"]
        entry_lines = [f"- `{ep}`" for ep in summary.entry_points] or ["- None detected"]
        hub_lines = [f"- `{m}`" for m in summary.central_modules] or ["- None detected"]

        overview_md = "\n".join(
            [
                f"# {repo.owner}/{repo.name} — Project Overview",
                "",
                f"- **Repository:** {repo.canonical_url}",
                f"- **Default Branch:** `{repo.default_branch or 'unknown'}`",
                f"- **Primary Language:** {repo.primary_language or 'Unknown'}",
                f"- **Stars / Forks:** {repo.stars} / {repo.forks}",
                f"- **Files Analyzed:** {repo.total_files} ({repo.total_lines} lines)",
                f"- **Indexed Code Chunks:** {repo.indexed_chunks}",
                "",
                "## Description",
                repo.description or "No repository description provided.",
                "",
                "## Security Scan Summary",
                f"- Potential secret findings (redacted): **{len(secrets)}**",
            ]
        )

        role_lines = [f"- **{role}**: {count} files" for role, count in summary.role_counts.items()]
        arch_md = "\n".join(
            [
                f"# {repo.owner}/{repo.name} — Architecture Documentation",
                "",
                "## Entry Points",
                *entry_lines,
                "",
                "## Central Modules (Highest Dependency Centrality)",
                *hub_lines,
                "",
                "## File Responsibility Breakdown",
                *(role_lines or ["- No files categorized"]),
                "",
                "## Internal Module Edges",
                f"Total internal dependency edges detected: **{len(edges)}**.",
            ]
        )

        if endpoints:
            ep_rows = [
                "| Method | Path | Framework | Handler | Source |",
                "| --- | --- | --- | --- | --- |",
            ]
            for ep in endpoints:
                ep_rows.append(
                    f"| `{ep.method}` | `{ep.path}` | {ep.framework} | "
                    f"`{ep.handler_name or '-'}` | `{ep.file_path}:{ep.line_number}` |"
                )
        else:
            ep_rows = ["No HTTP API endpoints were statically detected in this repository."]

        api_md = "\n".join(
            [f"# {repo.owner}/{repo.name} — API Reference", "", *ep_rows]
        )

        dep_lines = [f"- `{d}`" for d in summary.dependencies[:100]] or [
            "- No manifest dependencies detected"
        ]
        edge_lines = [
            f"- `{e.source}` → `{e.target}` (`{e.import_name}`)" for e in edges[:100]
        ] or ["- No internal import edges detected"]
        deps_md = "\n".join(
            [
                f"# {repo.owner}/{repo.name} — Dependency Documentation",
                "",
                "## Declared External Dependencies",
                *dep_lines,
                "",
                "## Internal Import Relationships (sample up to 100)",
                *edge_lines,
            ]
        )

        install_hint = (
            "```bash\npip install -r requirements.txt\n```"
            if any(f.path.endswith("requirements.txt") for f in files)
            else "```bash\n# Inspect pyproject.toml or package.json for setup steps\n```"
        )
        getting_started_md = "\n".join(
            [
                f"# {repo.owner}/{repo.name} — Getting Started Guide",
                "",
                "## 1. Clone the Repository",
                f"```bash\ngit clone {repo.canonical_url}.git\ncd {repo.name}\n```",
                "",
                "## 2. Review Detected Entry Points",
                *entry_lines,
                "",
                "## 3. Install Dependencies",
                install_hint,
                "",
                "> Always review untrusted third-party scripts before executing them.",
            ]
        )

        tech_md = "\n".join(
            [
                f"# {repo.owner}/{repo.name} — Technology Stack Report",
                "",
                "## Languages",
                *(lang_lines or ["- Unknown"]),
                "",
                "## Detected Frameworks & Tooling",
                *fw_lines,
                "",
                "## Symbol Counts",
                *(
                    [f"- **{kind}**: {count}" for kind, count in summary.symbol_counts.items()]
                    or ["- No symbols extracted"]
                ),
            ]
        )

        contents: dict[DocType, str] = {
            DocType.PROJECT_OVERVIEW: overview_md,
            DocType.ARCHITECTURE: arch_md,
            DocType.API_REFERENCE: api_md,
            DocType.DEPENDENCIES: deps_md,
            DocType.GETTING_STARTED: getting_started_md,
            DocType.TECH_STACK: tech_md,
        }

        docs: list[GeneratedDocument] = []
        for doc_type, md in contents.items():
            doc = GeneratedDocument(
                doc_type=doc_type,
                title=_DOC_TITLES[doc_type],
                content_markdown=md,
                generated_at=now,
            )
            self.store.save_document(repo_id, doc)
            docs.append(doc)
        return docs

    def export_zip(self, repo_id: str) -> bytes:
        """Bundle all generated Markdown docs into an in-memory ZIP archive."""
        docs = self.store.get_documents(repo_id)
        if not docs:
            docs = self.generate_all(repo_id)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for doc in docs:
                zf.writestr(f"{doc.doc_type.value}.md", doc.content_markdown)
        return buf.getvalue()
