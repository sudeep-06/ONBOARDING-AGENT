"""Semantic code search route backed by FAISS."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.api.dependencies import ServiceContainer
from app.core.exceptions import NotFoundError
from app.schemas.models import SearchRequest, SearchResponse

router = APIRouter(prefix="/repos/{repo_id}", tags=["search"])


@router.post("/search", response_model=SearchResponse)
async def semantic_search(
    repo_id: str,
    payload: SearchRequest,
    request: Request,
) -> SearchResponse:
    services: ServiceContainer = request.app.state.services
    if services.store.get_repository(repo_id) is None:
        raise NotFoundError(f"Repository '{repo_id}' was not found.")
    results = services.retriever.search(repo_id, payload.query, top_k=payload.top_k)
    return SearchResponse(repo_id=repo_id, query=payload.query, results=results)
