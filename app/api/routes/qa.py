"""Natural-language repository Q&A and history routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request

from app.api.dependencies import ServiceContainer
from app.core.exceptions import NotFoundError
from app.schemas.models import AskRequest, AskResponse

router = APIRouter(prefix="/repos/{repo_id}", tags=["qa"])


@router.post("/ask", response_model=AskResponse)
async def ask_repository(
    repo_id: str,
    payload: AskRequest,
    request: Request,
) -> AskResponse:
    services: ServiceContainer = request.app.state.services
    return await services.qa_service.ask(
        repo_id,
        payload.question,
        top_k=payload.top_k,
        provider_override=payload.provider,
    )


@router.get("/qa-history")
async def get_qa_history(
    repo_id: str,
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
) -> list[dict[str, Any]]:
    services: ServiceContainer = request.app.state.services
    if services.store.get_repository(repo_id) is None:
        raise NotFoundError(f"Repository '{repo_id}' was not found.")
    return services.store.get_qa_history(repo_id, limit=limit)
