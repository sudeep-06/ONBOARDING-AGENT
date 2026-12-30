"""Typed domain exceptions for RepoMind."""

from __future__ import annotations


class RepoMindError(Exception):
    """Base exception for all RepoMind domain errors."""

    status_code: int = 500
    error_code: str = "repomind_error"

    def __init__(self, message: str, *, error_code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if error_code is not None:
            self.error_code = error_code


class ValidationError(RepoMindError):
    """Raised when user input or repository URL validation fails."""

    status_code = 400
    error_code = "validation_error"


class SecurityError(RepoMindError):
    """Raised when a security policy check fails (traversal, symlink, size limit)."""

    status_code = 403
    error_code = "security_violation"


class NotFoundError(RepoMindError):
    """Raised when a requested repository, file, or resource is not found."""

    status_code = 404
    error_code = "not_found"


class RateLimitError(RepoMindError):
    """Raised when API or upstream rate limits are exceeded."""

    status_code = 429
    error_code = "rate_limit_exceeded"


class ExternalServiceError(RepoMindError):
    """Raised when GitHub, Git, Ollama, or OpenRouter calls fail."""

    status_code = 502
    error_code = "external_service_error"


class LLMOutputError(RepoMindError):
    """Raised when LLM output fails schema or safety validation."""

    status_code = 502
    error_code = "invalid_llm_output"


class ResourceLimitError(RepoMindError):
    """Raised when repository size, file count, or request limits are exceeded."""

    status_code = 413
    error_code = "resource_limit_exceeded"


class UnauthorizedError(RepoMindError):
    """Raised when authentication credentials are missing, expired, or invalid."""

    status_code = 401
    error_code = "unauthorized"


class ForbiddenError(RepoMindError):
    """Raised when an authenticated user lacks permission for a resource or action."""

    status_code = 403
    error_code = "forbidden"
