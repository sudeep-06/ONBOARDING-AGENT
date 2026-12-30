"""Semantic code search route backed by FAISS (tenant-scoped)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from app.api.auth_deps import ensure_repo_access, get_current_user
from app.api.dependencies import ServiceContainer
from app.schemas.auth import UserProfile
from app.schemas.models import SearchRequest, SearchResponse

router = APIRouter(prefix="/repos/{repo_id}", tags=["search"])


@router.post("/search", response_model=SearchResponse)
async def semantic_search(
    repo_id: str,
    payload: SearchRequest,
    request: Request,
    user: UserProfile = Depends(get_current_user),  # noqa: B008
) -> SearchResponse:
    services: ServiceContainer = request.app.state.services
    ensure_repo_access(services, repo_id, user)
    results = services.retriever.search(repo_id, payload.query, top_k=payload.top_k)
    return SearchResponse(repo_id=repo_id, query=payload.query, results=results)
