"""Natural-language repository Q&A and history routes (tenant-scoped)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query, Request

from app.api.auth_deps import ensure_repo_access, get_current_user
from app.api.dependencies import ServiceContainer
from app.schemas.auth import UserProfile
from app.schemas.models import AskRequest, AskResponse

router = APIRouter(prefix="/repos/{repo_id}", tags=["qa"])


@router.post("/ask", response_model=AskResponse)
async def ask_repository(
    repo_id: str,
    payload: AskRequest,
    request: Request,
    user: UserProfile = Depends(get_current_user),  # noqa: B008
) -> AskResponse:
    services: ServiceContainer = request.app.state.services
    ensure_repo_access(services, repo_id, user)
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
    user: UserProfile = Depends(get_current_user),  # noqa: B008
) -> list[dict[str, Any]]:
    services: ServiceContainer = request.app.state.services
    ensure_repo_access(services, repo_id, user)
    return services.store.get_qa_history(repo_id, limit=limit)
