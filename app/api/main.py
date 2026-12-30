"""FastAPI application entrypoint with CORS, size limits, rate limits, and error handling."""

from __future__ import annotations

import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse

from app.api.dependencies import ServiceContainer, get_services
from app.api.routes import analysis, auth, docs, health, jobs, qa, repos, search
from app.core.exceptions import RateLimitError, RepoMindError
from app.core.logging import configure_logging, get_logger
from app.core.observability import MetricsRegistry, new_request_id

logger = get_logger(__name__)


def create_app(services: ServiceContainer | None = None) -> FastAPI:
    """Create and configure the RepoMind FastAPI application."""
    container = services or get_services()
    cfg = container.settings
    configure_logging(cfg.log_level)

    app = FastAPI(
        title="RepoMind API",
        version=cfg.app_version,
        description="AI-Powered Codebase Intelligence Platform (OpenAPI 3.x)",
        openapi_url="/openapi.json",
        docs_url="/docs",
    )
    app.state.services = container
    metrics = MetricsRegistry()
    app.state.metrics = metrics

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-API-Key", "X-Request-ID"],
    )

    @app.middleware("http")
    async def security_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        req_id = new_request_id(request.headers.get("x-request-id"))
        start = time.perf_counter()

        # 1. Request size limit
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > cfg.max_request_size_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "error": "request_too_large",
                            "detail": "Request payload exceeds allowed size limit.",
                        },
                        headers={"X-Request-ID": req_id},
                    )
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"error": "invalid_content_length", "detail": "Invalid header."},
                    headers={"X-Request-ID": req_id},
                )

        # 2. Sliding-window rate limit (skip health & metrics probes)
        if request.url.path not in {"/api/v1/health", "/metrics"}:
            client_ip = request.client.host if request.client else "unknown"
            try:
                container.rate_limiter.check(client_ip)
            except RateLimitError as exc:
                return JSONResponse(
                    status_code=exc.status_code,
                    content={"error": exc.error_code, "detail": exc.message},
                    headers={"X-Request-ID": req_id},
                )

        response = await call_next(request)
        duration = time.perf_counter() - start
        metrics.record_http(request.method, request.url.path, response.status_code, duration)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/metrics", include_in_schema=False)
    async def prometheus_metrics() -> PlainTextResponse:
        return PlainTextResponse(
            content=metrics.render_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.exception_handler(RepoMindError)
    async def repomind_error_handler(_: Request, exc: RepoMindError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.error_code, "detail": exc.message},
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(_: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled server error: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"error": "internal_server_error", "detail": "An unexpected error occurred."},
        )

    prefix = "/api/v1"
    app.include_router(health.router, prefix=prefix)
    app.include_router(auth.router, prefix=prefix)
    app.include_router(jobs.router, prefix=prefix)
    app.include_router(repos.router, prefix=prefix)
    app.include_router(analysis.router, prefix=prefix)
    app.include_router(search.router, prefix=prefix)
    app.include_router(qa.router, prefix=prefix)
    app.include_router(docs.router, prefix=prefix)
    return app


app = create_app()
