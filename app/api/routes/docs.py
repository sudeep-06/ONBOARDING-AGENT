"""Automated Markdown documentation generation and ZIP export routes (tenant-scoped)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response

from app.api.auth_deps import ensure_repo_access, get_current_user, require_write_role
from app.api.dependencies import ServiceContainer
from app.schemas.auth import UserProfile
from app.schemas.models import GeneratedDocument

router = APIRouter(prefix="/repos/{repo_id}/docs", tags=["documentation"])


@router.get("", response_model=list[GeneratedDocument])
async def get_documents(
    repo_id: str,
    request: Request,
    user: UserProfile = Depends(get_current_user),  # noqa: B008
) -> list[GeneratedDocument]:
    services: ServiceContainer = request.app.state.services
    ensure_repo_access(services, repo_id, user)
    docs = services.store.get_documents(repo_id)
    if not docs:
        docs = services.doc_generator.generate_all(repo_id)
    return docs


@router.post("/generate", response_model=list[GeneratedDocument])
async def regenerate_documents(
    repo_id: str,
    request: Request,
    user: UserProfile = Depends(require_write_role),  # noqa: B008
) -> list[GeneratedDocument]:
    services: ServiceContainer = request.app.state.services
    ensure_repo_access(services, repo_id, user)
    return services.doc_generator.generate_all(repo_id)


@router.get("/export")
async def export_documents_zip(
    repo_id: str,
    request: Request,
    user: UserProfile = Depends(get_current_user),  # noqa: B008
) -> Response:
    services: ServiceContainer = request.app.state.services
    repo = ensure_repo_access(services, repo_id, user)
    zip_bytes = services.doc_generator.export_zip(repo_id)
    filename = f"{repo.name}-repomind-docs.zip"
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
