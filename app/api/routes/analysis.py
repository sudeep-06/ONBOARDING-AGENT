"""Static analysis, files, symbols, endpoints, secrets, and dependency graph routes."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request

from app.analysis.graph_builder import build_graph_response
from app.api.dependencies import ServiceContainer
from app.core.exceptions import NotFoundError
from app.schemas.models import (
    AnalysisSummary,
    ApiEndpointRecord,
    DependencyGraphResponse,
    FileRecord,
    SecretFindingRecord,
    SymbolRecord,
)

router = APIRouter(prefix="/repos/{repo_id}", tags=["analysis"])


def _ensure_repo_exists(services: ServiceContainer, repo_id: str) -> None:
    if services.store.get_repository(repo_id) is None:
        raise NotFoundError(f"Repository '{repo_id}' was not found.")


@router.get("/summary", response_model=AnalysisSummary)
async def get_analysis_summary(repo_id: str, request: Request) -> AnalysisSummary:
    services: ServiceContainer = request.app.state.services
    _ensure_repo_exists(services, repo_id)
    return services.pipeline.build_summary(repo_id)


@router.get("/files", response_model=list[FileRecord])
async def get_repo_files(repo_id: str, request: Request) -> list[FileRecord]:
    services: ServiceContainer = request.app.state.services
    _ensure_repo_exists(services, repo_id)
    return services.store.get_files(repo_id)


@router.get("/symbols", response_model=list[SymbolRecord])
async def get_repo_symbols(
    repo_id: str,
    request: Request,
    file_path: str | None = Query(default=None),
) -> list[SymbolRecord]:
    services: ServiceContainer = request.app.state.services
    _ensure_repo_exists(services, repo_id)
    return services.store.get_symbols(repo_id, file_path=file_path)


@router.get("/endpoints", response_model=list[ApiEndpointRecord])
async def get_repo_endpoints(repo_id: str, request: Request) -> list[ApiEndpointRecord]:
    services: ServiceContainer = request.app.state.services
    _ensure_repo_exists(services, repo_id)
    return services.store.get_endpoints(repo_id)


@router.get("/secrets", response_model=list[SecretFindingRecord])
async def get_repo_secret_findings(repo_id: str, request: Request) -> list[SecretFindingRecord]:
    services: ServiceContainer = request.app.state.services
    _ensure_repo_exists(services, repo_id)
    return services.store.get_secret_findings(repo_id)


@router.get("/graph", response_model=DependencyGraphResponse)
async def get_dependency_graph(
    repo_id: str,
    request: Request,
    include_html: bool = Query(default=False),
) -> DependencyGraphResponse:
    services: ServiceContainer = request.app.state.services
    _ensure_repo_exists(services, repo_id)
    files = services.store.get_files(repo_id)
    edges = services.store.get_dependencies(repo_id)
    return build_graph_response(repo_id, files, edges, include_html=include_html)
