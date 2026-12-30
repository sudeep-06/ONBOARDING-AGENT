"""Pydantic v2 data contracts for RepoMind APIs, persistence, and LLM outputs."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class RepoStatus(StrEnum):
    """Lifecycle states for an ingested repository."""

    PENDING = "pending"
    ANALYZING = "analyzing"
    READY = "ready"
    FAILED = "failed"


class DocType(StrEnum):
    """Supported automated Markdown documentation artifacts."""

    PROJECT_OVERVIEW = "project_overview"
    ARCHITECTURE = "architecture"
    API_REFERENCE = "api_reference"
    DEPENDENCIES = "dependencies"
    GETTING_STARTED = "getting_started"
    TECH_STACK = "tech_stack"


class HealthResponse(BaseModel):
    status: str = "ok"
    app_name: str
    version: str
    llm_provider: str
    ollama_configured: bool
    openrouter_configured: bool


class IngestRequest(BaseModel):
    repo_url: str = Field(..., min_length=19, max_length=300, description="Public GitHub HTTPS URL")
    build_embeddings: bool = Field(
        default=True, description="Whether to generate local FAISS embeddings during ingestion"
    )


class IngestResponse(BaseModel):
    repo_id: str
    canonical_url: str
    status: RepoStatus
    message: str


class RepoMetadata(BaseModel):
    repo_id: str
    owner_id: str | None = None
    owner: str
    name: str
    canonical_url: str
    description: str | None = None
    default_branch: str | None = None
    stars: int = 0
    forks: int = 0
    primary_language: str | None = None
    size_kb: int = 0
    status: RepoStatus = RepoStatus.PENDING
    error_message: str | None = None
    total_files: int = 0
    total_lines: int = 0
    indexed_chunks: int = 0
    processing_time_ms: int = 0
    created_at: datetime | None = None
    updated_at: datetime | None = None


class FileRecord(BaseModel):
    path: str
    extension: str = ""
    language: str = "Unknown"
    role: str = "other"
    size_bytes: int = 0
    line_count: int = 0
    is_entry_point: bool = False
    sha256: str = ""


class SymbolRecord(BaseModel):
    file_path: str
    name: str
    kind: str  # function, async_function, class, method, model, config, import
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    signature: str | None = None
    docstring: str | None = None


class ApiEndpointRecord(BaseModel):
    file_path: str
    method: str
    path: str
    handler_name: str | None = None
    framework: str
    line_number: int = Field(ge=1)


class SecretFindingRecord(BaseModel):
    file_path: str
    line_number: int = Field(ge=1)
    rule_id: str
    severity: str
    redacted_preview: str


class GraphNode(BaseModel):
    id: str
    label: str
    language: str = "Unknown"
    role: str = "other"
    in_degree: int = 0
    out_degree: int = 0
    centrality: float = 0.0
    is_entry_point: bool = False


class DependencyEdge(BaseModel):
    source: str
    target: str
    import_name: str
    kind: str = "import"


class DependencyGraphResponse(BaseModel):
    repo_id: str
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[DependencyEdge] = Field(default_factory=list)
    central_modules: list[str] = Field(default_factory=list)
    entry_points: list[str] = Field(default_factory=list)
    html_graph: str | None = None


class AnalysisSummary(BaseModel):
    repo: RepoMetadata
    languages: dict[str, int] = Field(default_factory=dict)
    frameworks: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    role_counts: dict[str, int] = Field(default_factory=dict)
    symbol_counts: dict[str, int] = Field(default_factory=dict)
    endpoint_count: int = 0
    secret_finding_count: int = 0
    entry_points: list[str] = Field(default_factory=list)
    central_modules: list[str] = Field(default_factory=list)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=6, ge=1, le=20)


class SearchResult(BaseModel):
    chunk_id: str
    file_path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    symbol_name: str | None = None
    language: str = "Unknown"
    score: float
    snippet: str


class SearchResponse(BaseModel):
    repo_id: str
    query: str
    results: list[SearchResult] = Field(default_factory=list)


class Citation(BaseModel):
    file_path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    verified: bool = False
    reason: str | None = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    top_k: int = Field(default=6, ge=1, le=15)
    provider: str | None = Field(default=None, description="Optional override: ollama | openrouter")


class AskResponse(BaseModel):
    repo_id: str
    question: str
    answer: str
    provider: str
    model: str
    citations: list[Citation] = Field(default_factory=list)
    retrieved_chunks: list[SearchResult] = Field(default_factory=list)
    latency_ms: int = 0


class GeneratedDocument(BaseModel):
    doc_type: DocType
    title: str
    content_markdown: str
    generated_at: datetime | None = None
