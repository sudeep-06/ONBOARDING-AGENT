"""Dual-mode client supporting FastAPI HTTP mode (local) and embedded mode (Streamlit Cloud)."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from app.analysis.graph_builder import build_graph_response
from app.api.dependencies import ServiceContainer, get_services
from app.config import get_settings


class RepoMindClient:
    """Unified frontend adapter over HTTP (FastAPI) or direct local Python services."""

    def __init__(self, *, mode: str | None = None, api_url: str | None = None) -> None:
        settings = get_settings()
        self.mode = (mode or settings.repomind_mode).lower()
        self.api_url = (api_url or settings.repomind_api_url).rstrip("/")
        self._services: ServiceContainer | None = (
            get_services() if self.mode == "embedded" else None
        )

    def _run_async(self, coro: Any) -> Any:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()

    def _get(self, path: str, *, params: dict[str, Any] | None = None) -> Any:
        with httpx.Client(timeout=60.0) as client:
            resp = client.get(f"{self.api_url}/api/v1{path}", params=params)
            resp.raise_for_status()
            return resp.json()

    def _post(self, path: str, *, json_body: dict[str, Any] | None = None) -> Any:
        with httpx.Client(timeout=180.0) as client:
            resp = client.post(f"{self.api_url}/api/v1{path}", json=json_body or {})
            resp.raise_for_status()
            return resp.json()

    def health(self) -> dict[str, Any]:
        if self._services is not None:
            cfg = self._services.settings
            return {
                "status": "ok",
                "app_name": cfg.app_name,
                "version": cfg.app_version,
                "llm_provider": cfg.llm_provider,
                "ollama_configured": bool(cfg.ollama_base_url),
                "openrouter_configured": cfg.openrouter_api_key is not None,
            }
        return self._get("/health")

    def list_repos(self) -> list[dict[str, Any]]:
        if self._services is not None:
            return [r.model_dump(mode="json") for r in self._services.store.list_repositories()]
        return self._get("/repos")

    def ingest_repo(self, repo_url: str, *, build_embeddings: bool = True) -> dict[str, Any]:
        if self._services is not None:
            cb = self._services.retriever.index_repository if build_embeddings else None
            summary = self._run_async(
                self._services.pipeline.ingest_and_analyze(repo_url, index_callback=cb)
            )
            return {
                "repo_id": summary.repo.repo_id,
                "canonical_url": summary.repo.canonical_url,
                "status": summary.repo.status.value,
                "message": (
                    f"Analyzed {summary.repo.total_files} files "
                    f"({summary.endpoint_count} endpoints, {summary.repo.indexed_chunks} chunks)."
                ),
            }
        return self._post(
            "/repos/ingest",
            json_body={"repo_url": repo_url, "build_embeddings": build_embeddings},
        )

    def get_summary(self, repo_id: str) -> dict[str, Any]:
        if self._services is not None:
            return self._services.pipeline.build_summary(repo_id).model_dump(mode="json")
        return self._get(f"/repos/{repo_id}/summary")

    def get_files(self, repo_id: str) -> list[dict[str, Any]]:
        if self._services is not None:
            return [f.model_dump(mode="json") for f in self._services.store.get_files(repo_id)]
        return self._get(f"/repos/{repo_id}/files")

    def get_symbols(self, repo_id: str, *, file_path: str | None = None) -> list[dict[str, Any]]:
        if self._services is not None:
            syms = self._services.store.get_symbols(repo_id, file_path=file_path)
            return [s.model_dump(mode="json") for s in syms]
        params = {"file_path": file_path} if file_path else None
        return self._get(f"/repos/{repo_id}/symbols", params=params)

    def get_endpoints(self, repo_id: str) -> list[dict[str, Any]]:
        if self._services is not None:
            return [e.model_dump(mode="json") for e in self._services.store.get_endpoints(repo_id)]
        return self._get(f"/repos/{repo_id}/endpoints")

    def get_secrets(self, repo_id: str) -> list[dict[str, Any]]:
        if self._services is not None:
            rows = self._services.store.get_secret_findings(repo_id)
            return [r.model_dump(mode="json") for r in rows]
        return self._get(f"/repos/{repo_id}/secrets")

    def get_graph(self, repo_id: str, *, include_html: bool = True) -> dict[str, Any]:
        if self._services is not None:
            files = self._services.store.get_files(repo_id)
            edges = self._services.store.get_dependencies(repo_id)
            return build_graph_response(
                repo_id, files, edges, include_html=include_html
            ).model_dump(mode="json")
        return self._get(f"/repos/{repo_id}/graph", params={"include_html": include_html})

    def search(self, repo_id: str, query: str, *, top_k: int = 6) -> dict[str, Any]:
        if self._services is not None:
            results = self._services.retriever.search(repo_id, query, top_k=top_k)
            return {
                "repo_id": repo_id,
                "query": query,
                "results": [r.model_dump(mode="json") for r in results],
            }
        return self._post(f"/repos/{repo_id}/search", json_body={"query": query, "top_k": top_k})

    def ask(
        self,
        repo_id: str,
        question: str,
        *,
        top_k: int = 6,
        provider: str | None = None,
    ) -> dict[str, Any]:
        if self._services is not None:
            resp = self._run_async(
                self._services.qa_service.ask(
                    repo_id, question, top_k=top_k, provider_override=provider
                )
            )
            return resp.model_dump(mode="json")
        return self._post(
            f"/repos/{repo_id}/ask",
            json_body={"question": question, "top_k": top_k, "provider": provider},
        )

    def get_docs(self, repo_id: str) -> list[dict[str, Any]]:
        if self._services is not None:
            docs = self._services.store.get_documents(repo_id)
            if not docs:
                docs = self._services.doc_generator.generate_all(repo_id)
            return [d.model_dump(mode="json") for d in docs]
        return self._get(f"/repos/{repo_id}/docs")

    def export_docs_zip(self, repo_id: str) -> bytes:
        if self._services is not None:
            return self._services.doc_generator.export_zip(repo_id)
        with httpx.Client(timeout=60.0) as client:
            resp = client.get(f"{self.api_url}/api/v1/repos/{repo_id}/docs/export")
            resp.raise_for_status()
            return resp.content
