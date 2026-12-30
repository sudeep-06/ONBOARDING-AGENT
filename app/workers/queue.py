"""Pluggable background ingestion job queue with RQ/Redis and local thread fallback."""

from __future__ import annotations

import asyncio
import threading
import uuid
from typing import Any

from app.api.dependencies import ServiceContainer
from app.core.logging import get_logger
from app.schemas.jobs import JobRecord, JobStatus

logger = get_logger(__name__)


def run_ingestion_job(
    services: ServiceContainer,
    job_id: str,
    repo_url: str,
    *,
    owner_id: str,
    build_embeddings: bool = True,
) -> None:
    """Execute a repository ingestion job and persist live stage progress."""
    services.store.update_job(
        job_id,
        status=JobStatus.RUNNING,
        stage="validating",
        progress_pct=5,
        message="Starting repository analysis",
    )

    def on_progress(stage: str, pct: int, message: str) -> None:
        services.store.update_job(
            job_id,
            status=JobStatus.RUNNING,
            stage=stage,
            progress_pct=pct,
            message=message,
        )

    index_cb = services.retriever.index_repository if build_embeddings else None
    try:
        summary = asyncio.run(
            services.pipeline.ingest_and_analyze(
                repo_url,
                owner_id=owner_id,
                index_callback=index_cb,
                progress_callback=on_progress,
            )
        )
        services.store.update_job(
            job_id,
            status=JobStatus.COMPLETED,
            stage="completed",
            progress_pct=100,
            repo_id=summary.repo.repo_id,
            message=(
                f"Analyzed {summary.repo.total_files} files "
                f"({summary.endpoint_count} endpoints, {summary.repo.indexed_chunks} chunks)."
            ),
        )
    except Exception as exc:
        logger.error("Background job %s failed: %s", job_id, type(exc).__name__)
        services.store.update_job(
            job_id,
            status=JobStatus.FAILED,
            stage="failed",
            error_message=str(exc)[:500],
            message="Repository analysis failed",
        )


class JobQueue:
    """Dispatches ingestion jobs to RQ/Redis when configured or daemon threads locally."""

    def __init__(self, services: ServiceContainer) -> None:
        self.services = services
        self.redis_url = services.settings.redis_url

    @property
    def backend_name(self) -> str:
        return "redis-rq" if self.redis_url else "in-process-thread"

    def enqueue_ingestion(
        self,
        *,
        owner_id: str,
        repo_url: str,
        build_embeddings: bool = True,
    ) -> JobRecord:
        job_id = uuid.uuid4().hex[:16]
        job = self.services.store.create_job(
            job_id=job_id,
            owner_id=owner_id,
            repo_url=repo_url,
        )

        if self.redis_url:
            try:
                from redis import Redis  # type: ignore[import-not-found]
                from rq import Queue  # type: ignore[import-not-found]

                conn: Any = Redis.from_url(self.redis_url)
                queue = Queue("repomind", connection=conn)
                queue.enqueue(
                    "app.workers.queue.run_rq_task",
                    job_id,
                    repo_url,
                    owner_id,
                    build_embeddings,
                )
                logger.info("Enqueued job %s on Redis/RQ", job_id)
                return job
            except Exception as exc:
                logger.warning(
                    "Redis/RQ unavailable (%s); falling back to in-process thread.",
                    type(exc).__name__,
                )

        thread = threading.Thread(
            target=run_ingestion_job,
            kwargs={
                "services": self.services,
                "job_id": job_id,
                "repo_url": repo_url,
                "owner_id": owner_id,
                "build_embeddings": build_embeddings,
            },
            daemon=True,
            name=f"repomind-job-{job_id}",
        )
        thread.start()
        return job


def run_rq_task(
    job_id: str,
    repo_url: str,
    owner_id: str,
    build_embeddings: bool = True,
) -> None:
    """Entrypoint invoked by external RQ worker processes."""
    from app.api.dependencies import get_services

    run_ingestion_job(
        get_services(),
        job_id,
        repo_url,
        owner_id=owner_id,
        build_embeddings=build_embeddings,
    )
