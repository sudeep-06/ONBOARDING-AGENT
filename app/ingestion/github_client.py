"""Async GitHub REST API client for public repository metadata."""

from __future__ import annotations

import httpx

from app.config import Settings
from app.core.exceptions import ExternalServiceError, NotFoundError, RateLimitError
from app.core.logging import get_logger
from app.core.security import ParsedGitHubRepo
from app.schemas.models import RepoMetadata, RepoStatus

logger = get_logger(__name__)


class GitHubClient:
    """Fetches public repository metadata from the GitHub REST API."""

    def __init__(self, settings: Settings) -> None:
        self.base_url = settings.github_api_base_url.rstrip("/")
        self.timeout = min(settings.repomind_request_timeout_seconds, 30)
        self._token = settings.github_token.get_secret_value() if settings.github_token else None

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "RepoMind/0.1.0",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    async def fetch_metadata(
        self,
        parsed: ParsedGitHubRepo,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> RepoMetadata:
        """Retrieve repository metadata for a validated public GitHub repo."""
        url = f"{self.base_url}/repos/{parsed.owner}/{parsed.repo}"
        try:
            async with httpx.AsyncClient(timeout=self.timeout, transport=transport) as client:
                response = await client.get(url, headers=self._headers())
        except httpx.TimeoutException as exc:
            raise ExternalServiceError("GitHub API request timed out.") from exc
        except httpx.RequestError as exc:
            raise ExternalServiceError("Unable to reach GitHub API.") from exc

        if response.status_code == 404:
            raise NotFoundError(
                f"Public repository {parsed.owner}/{parsed.repo} was not found."
            )
        if response.status_code in {403, 429}:
            raise RateLimitError(
                "GitHub API rate limit reached. Provide GITHUB_TOKEN or try again later."
            )
        if response.status_code >= 400:
            raise ExternalServiceError(
                f"GitHub API returned unexpected status {response.status_code}."
            )

        data = response.json()
        if data.get("private"):
            raise NotFoundError("Private repositories are not supported.")

        logger.info("Fetched metadata for %s/%s", parsed.owner, parsed.repo)
        return RepoMetadata(
            repo_id=parsed.repo_id,
            owner=parsed.owner,
            name=parsed.repo,
            canonical_url=parsed.canonical_url,
            description=data.get("description"),
            default_branch=data.get("default_branch"),
            stars=int(data.get("stargazers_count") or 0),
            forks=int(data.get("forks_count") or 0),
            primary_language=data.get("language"),
            size_kb=int(data.get("size") or 0),
            status=RepoStatus.PENDING,
        )
