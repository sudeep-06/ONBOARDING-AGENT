"""Pydantic v2 schemas for background ingestion jobs and live progress tracking."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class JobStatus(StrEnum):
    """Lifecycle states for asynchronous ingestion jobs."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class JobRecord(BaseModel):
    job_id: str
    owner_id: str
    repo_url: str
    repo_id: str | None = None
    status: JobStatus = JobStatus.QUEUED
    stage: str = "queued"
    progress_pct: int = Field(default=0, ge=0, le=100)
    message: str | None = None
    error_message: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
