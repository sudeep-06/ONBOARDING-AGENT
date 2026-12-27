"""Repository ingestion, listing, detail, and deletion routes."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.api.dependencies import ServiceContainer
from app.core.exceptions import NotFoundError
from app.schemas.models import IngestRequest, IngestResponse, RepoMetadata

router = APIRouter(prefix="/repos", tags=["repositories"])


@router.get("", response_model=list[RepoMetadata])
async def list_repositories(request: Request) -> list[RepoMetadata]:
    services: ServiceContainer = request.app.state.services
    return services.store.list_repositories()


@router.post("/ingest", response_model=IngestResponse)
async def ingest_repository(payload: IngestRequest, request: Request) -> IngestResponse:
    services: ServiceContainer = request.app.state.services
    index_cb = services.retriever.index_repository if payload.build_embeddings else None
    summary = await services.pipeline.ingest_and_analyze(
        payload.repo_url,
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
async def get_repository(repo_id: str, request: Request) -> RepoMetadata:
    services: ServiceContainer = request.app.state.services
    repo = services.store.get_repository(repo_id)
    if repo is None:
        raise NotFoundError(f"Repository '{repo_id}' was not found.")
    return repo


@router.delete("/{repo_id}")
async def delete_repository(repo_id: str, request: Request) -> dict[str, bool]:
    services: ServiceContainer = request.app.state.services
    deleted = services.store.delete_repository(repo_id)
    if not deleted:
        raise NotFoundError(f"Repository '{repo_id}' was not found.")
    services.vector_store.delete(repo_id)
    return {"deleted": True}
