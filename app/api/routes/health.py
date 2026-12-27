"""Health and provider status endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.api.dependencies import ServiceContainer
from app.schemas.models import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    services: ServiceContainer = request.app.state.services
    cfg = services.settings
    return HealthResponse(
        status="ok",
        app_name=cfg.app_name,
        version=cfg.app_version,
        llm_provider=cfg.llm_provider,
        ollama_configured=bool(cfg.ollama_base_url),
        openrouter_configured=cfg.openrouter_api_key is not None,
    )
