"""Background ingestion job polling and WebSocket live progress routes."""

from __future__ import annotations

import asyncio
import contextlib

from fastapi import APIRouter, Depends, Request, WebSocket, WebSocketDisconnect

from app.api.auth_deps import get_current_user, require_write_role
from app.api.dependencies import ServiceContainer
from app.core.exceptions import ForbiddenError, NotFoundError
from app.schemas.auth import UserProfile, UserRole
from app.schemas.jobs import JobRecord, JobStatus
from app.schemas.models import IngestRequest

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.post("/ingest", response_model=JobRecord, status_code=202)
async def enqueue_ingest_job(
    payload: IngestRequest,
    request: Request,
    user: UserProfile = Depends(require_write_role),  # noqa: B008
) -> JobRecord:
    services: ServiceContainer = request.app.state.services
    return services.job_queue.enqueue_ingestion(
        owner_id=user.user_id,
        repo_url=payload.repo_url,
        build_embeddings=payload.build_embeddings,
    )


@router.get("", response_model=list[JobRecord])
async def list_jobs(
    request: Request,
    user: UserProfile = Depends(get_current_user),  # noqa: B008
) -> list[JobRecord]:
    services: ServiceContainer = request.app.state.services
    owner_filter = None if user.role == UserRole.ADMIN else user.user_id
    return services.store.list_jobs(owner_id=owner_filter)


@router.get("/{job_id}", response_model=JobRecord)
async def get_job(
    job_id: str,
    request: Request,
    user: UserProfile = Depends(get_current_user),  # noqa: B008
) -> JobRecord:
    services: ServiceContainer = request.app.state.services
    job = services.store.get_job(job_id)
    if job is None:
        raise NotFoundError(f"Job '{job_id}' was not found.")
    if user.role != UserRole.ADMIN and job.owner_id != user.user_id:
        raise ForbiddenError("Access denied: you do not own this job.")
    return job


@router.websocket("/{job_id}/ws")
async def stream_job_progress(websocket: WebSocket, job_id: str) -> None:
    """Stream real-time ingestion job status snapshots until completion or failure."""
    services: ServiceContainer = websocket.app.state.services
    await websocket.accept()
    last_snapshot: tuple[str, str, int] | None = None
    try:
        while True:
            job = services.store.get_job(job_id)
            if job is None:
                await websocket.send_json({"error": "not_found", "job_id": job_id})
                break
            snapshot = (job.status.value, job.stage, job.progress_pct)
            if snapshot != last_snapshot:
                await websocket.send_json(job.model_dump(mode="json"))
                last_snapshot = snapshot
            if job.status in {JobStatus.COMPLETED, JobStatus.FAILED}:
                break
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        return
    finally:
        with contextlib.suppress(RuntimeError):
            await websocket.close()
