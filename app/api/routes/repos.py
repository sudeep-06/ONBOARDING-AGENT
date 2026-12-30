"""Repository ingestion, listing, detail, and deletion routes (tenant-scoped)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from app.api.auth_deps import ensure_repo_access, get_current_user, require_write_role
from app.api.dependencies import ServiceContainer
from app.schemas.auth import UserProfile, UserRole
from app.schemas.models import IngestRequest, IngestResponse, RepoMetadata

router = APIRouter(prefix="/repos", tags=["repositories"])


@router.get("", response_model=list[RepoMetadata])
async def list_repositories(
    request: Request,
    user: UserProfile = Depends(get_current_user),  # noqa: B008
) -> list[RepoMetadata]:
    services: ServiceContainer = request.app.state.services
    owner_filter = None if user.role == UserRole.ADMIN else user.user_id
    return services.store.list_repositories(owner_id=owner_filter)


@router.post("/ingest", response_model=IngestResponse)
async def ingest_repository(
    payload: IngestRequest,
    request: Request,
    user: UserProfile = Depends(require_write_role),  # noqa: B008
) -> IngestResponse:
    services: ServiceContainer = request.app.state.services
    index_cb = services.retriever.index_repository if payload.build_embeddings else None
    summary = await services.pipeline.ingest_and_analyze(
        payload.repo_url,
        owner_id=user.user_id,
        index_callback=index_cb,
    )
    return IngestResponse(
        repo_id=summary.repo.repo_id,
        canonical_url=summary.repo.canonical_url,
        status=summary.repo.status,
        message=(
            f"Analyzed {summary.repo.total_files} files "
            f"({summary.endpoint_count} endpoints, {summary.repo.indexed_chunks} chunks)."
        ),
    )


@router.get("/{repo_id}", response_model=RepoMetadata)
async def get_repository(
    repo_id: str,
    request: Request,
    user: UserProfile = Depends(get_current_user),  # noqa: B008
) -> RepoMetadata:
    services: ServiceContainer = request.app.state.services
    return ensure_repo_access(services, repo_id, user)


@router.delete("/{repo_id}")
async def delete_repository(
    repo_id: str,
    request: Request,
    user: UserProfile = Depends(require_write_role),  # noqa: B008
) -> dict[str, bool]:
    services: ServiceContainer = request.app.state.services
    ensure_repo_access(services, repo_id, user)
    services.store.delete_repository(repo_id)
    services.vector_store.delete(repo_id)
    return {"deleted": True}
