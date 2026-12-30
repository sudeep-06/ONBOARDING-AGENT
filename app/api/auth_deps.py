"""FastAPI authentication, RBAC, and tenant-isolation dependencies."""

from __future__ import annotations

from fastapi import Depends, Request

from app.api.dependencies import ServiceContainer
from app.core.auth import decode_access_token, hash_api_key
from app.core.exceptions import ForbiddenError, NotFoundError, UnauthorizedError
from app.schemas.auth import UserProfile, UserRole
from app.schemas.models import RepoMetadata

_DEV_USER = UserProfile(
    user_id="local-dev",
    email="local@repomind.dev",
    role=UserRole.ADMIN,
    is_active=True,
)


def get_current_user(request: Request) -> UserProfile:
    """Resolve authenticated user from Bearer JWT or X-API-Key header."""
    services: ServiceContainer = request.app.state.services
    cfg = services.settings

    auth_header = request.headers.get("authorization", "")
    api_key = request.headers.get("x-api-key", "")

    if api_key:
        user = services.store.get_user_by_api_key_hash(hash_api_key(api_key.strip()))
        if user is None:
            raise UnauthorizedError("Invalid or revoked API key.")
        return user

    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        payload = decode_access_token(token, cfg.jwt_secret_key.get_secret_value())
        user = services.store.get_user_by_id(str(payload["sub"]))
        if user is None or not user.is_active:
            raise UnauthorizedError("User account not found or inactive.")
        return user

    if not cfg.auth_required:
        return _DEV_USER

    raise UnauthorizedError("Authentication required. Provide Bearer token or X-API-Key.")


def require_write_role(user: UserProfile = Depends(get_current_user)) -> UserProfile:  # noqa: B008
    """Allow `member` and `admin` roles to mutate repositories or trigger ingestion."""
    if user.role not in {UserRole.ADMIN, UserRole.MEMBER}:
        raise ForbiddenError("Insufficient permissions: member or admin role required.")
    return user


def ensure_repo_access(
    services: ServiceContainer,
    repo_id: str,
    user: UserProfile,
) -> RepoMetadata:
    """Verify repository exists and belongs to the user (unless admin or unowned legacy repo)."""
    repo = services.store.get_repository(repo_id)
    if repo is None:
        raise NotFoundError(f"Repository '{repo_id}' was not found.")
    if user.role == UserRole.ADMIN:
        return repo
    if repo.owner_id is not None and repo.owner_id != user.user_id:
        raise ForbiddenError("Access denied: you do not own this repository.")
    return repo
