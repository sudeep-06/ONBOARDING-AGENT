"""Static analysis, files, symbols, endpoints, secrets, and dependency graph routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request

from app.analysis.graph_builder import build_graph_response
from app.api.auth_deps import ensure_repo_access, get_current_user
from app.api.dependencies import ServiceContainer
from app.schemas.auth import UserProfile
from app.schemas.models import (
    AnalysisSummary,
    ApiEndpointRecord,
    DependencyGraphResponse,
    FileRecord,
    SecretFindingRecord,
    SymbolRecord,
)

router = APIRouter(prefix="/repos/{repo_id}", tags=["analysis"])


@router.get("/summary", response_model=AnalysisSummary)
async def get_analysis_summary(
    repo_id: str,
    request: Request,
    user: UserProfile = Depends(get_current_user),  # noqa: B008
) -> AnalysisSummary:
    services: ServiceContainer = request.app.state.services
    ensure_repo_access(services, repo_id, user)
    return services.pipeline.build_summary(repo_id)


@router.get("/files", response_model=list[FileRecord])
async def get_repo_files(
    repo_id: str,
    request: Request,
    user: UserProfile = Depends(get_current_user),  # noqa: B008
) -> list[FileRecord]:
    services: ServiceContainer = request.app.state.services
    ensure_repo_access(services, repo_id, user)
    return services.store.get_files(repo_id)


@router.get("/symbols", response_model=list[SymbolRecord])
async def get_repo_symbols(
    repo_id: str,
    request: Request,
    file_path: str | None = Query(default=None),
    user: UserProfile = Depends(get_current_user),  # noqa: B008
) -> list[SymbolRecord]:
    services: ServiceContainer = request.app.state.services
    ensure_repo_access(services, repo_id, user)
    return services.store.get_symbols(repo_id, file_path=file_path)


@router.get("/endpoints", response_model=list[ApiEndpointRecord])
async def get_repo_endpoints(
    repo_id: str,
    request: Request,
    user: UserProfile = Depends(get_current_user),  # noqa: B008
) -> list[ApiEndpointRecord]:
    services: ServiceContainer = request.app.state.services
    ensure_repo_access(services, repo_id, user)
    return services.store.get_endpoints(repo_id)


@router.get("/secrets", response_model=list[SecretFindingRecord])
async def get_repo_secret_findings(
    repo_id: str,
    request: Request,
    user: UserProfile = Depends(get_current_user),  # noqa: B008
) -> list[SecretFindingRecord]:
    services: ServiceContainer = request.app.state.services
    ensure_repo_access(services, repo_id, user)
    return services.store.get_secret_findings(repo_id)


@router.get("/graph", response_model=DependencyGraphResponse)
async def get_dependency_graph(
    repo_id: str,
    request: Request,
    include_html: bool = Query(default=False),
    graph_type: str = Query(default="all", pattern="^(all|import|call)$"),
    user: UserProfile = Depends(get_current_user),  # noqa: B008
) -> DependencyGraphResponse:
    services: ServiceContainer = request.app.state.services
    ensure_repo_access(services, repo_id, user)
    files = services.store.get_files(repo_id)
    edges = services.store.get_dependencies(repo_id)
    if graph_type == "call":
        edges = [e for e in edges if e.kind == "call"]
    elif graph_type == "import":
        edges = [e for e in edges if e.kind != "call"]
    return build_graph_response(repo_id, files, edges, include_html=include_html)
