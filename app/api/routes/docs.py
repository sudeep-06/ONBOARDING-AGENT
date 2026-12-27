"""Automated Markdown documentation generation and ZIP export routes."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import Response

from app.api.dependencies import ServiceContainer
from app.core.exceptions import NotFoundError
from app.schemas.models import GeneratedDocument

router = APIRouter(prefix="/repos/{repo_id}/docs", tags=["documentation"])


@router.get("", response_model=list[GeneratedDocument])
async def get_documents(repo_id: str, request: Request) -> list[GeneratedDocument]:
    services: ServiceContainer = request.app.state.services
    if services.store.get_repository(repo_id) is None:
        raise NotFoundError(f"Repository '{repo_id}' was not found.")
    docs = services.store.get_documents(repo_id)
    if not docs:
        docs = services.doc_generator.generate_all(repo_id)
    return docs


@router.post("/generate", response_model=list[GeneratedDocument])
async def regenerate_documents(repo_id: str, request: Request) -> list[GeneratedDocument]:
    services: ServiceContainer = request.app.state.services
    return services.doc_generator.generate_all(repo_id)


@router.get("/export")
async def export_documents_zip(repo_id: str, request: Request) -> Response:
    services: ServiceContainer = request.app.state.services
    repo = services.store.get_repository(repo_id)
    if repo is None:
        raise NotFoundError(f"Repository '{repo_id}' was not found.")
    zip_bytes = services.doc_generator.export_zip(repo_id)
    filename = f"{repo.name}-repomind-docs.zip"
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
