"""Authentication, user profile, and API key management routes."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Request

from app.api.auth_deps import get_current_user
from app.api.dependencies import ServiceContainer
from app.core.auth import (
    create_access_token,
    generate_api_key,
    hash_password,
    verify_password,
)
from app.core.exceptions import NotFoundError, UnauthorizedError, ValidationError
from app.schemas.auth import (
    ApiKeyCreatedResponse,
    ApiKeyCreateRequest,
    ApiKeyInfo,
    LoginRequest,
    RegisterRequest,
    TokenResponse,
    UserProfile,
)

router = APIRouter(prefix="/auth", tags=["authentication"])


@router.post("/register", response_model=TokenResponse, status_code=201)
async def register(payload: RegisterRequest, request: Request) -> TokenResponse:
    services: ServiceContainer = request.app.state.services
    email = payload.email.strip().lower()
    if "@" not in email or "." not in email.split("@")[-1]:
        raise ValidationError("Please provide a valid email address.")
    if services.store.get_user_by_email(email) is not None:
        raise ValidationError("An account with this email already exists.")

    user = services.store.create_user(
        user_id=uuid.uuid4().hex[:16],
        email=email,
        password_hash=hash_password(payload.password),
        role=payload.role,
    )
    token = create_access_token(
        subject=user.user_id,
        role=user.role.value,
        secret=services.settings.jwt_secret_key.get_secret_value(),
        expires_minutes=services.settings.jwt_expire_minutes,
    )
    return TokenResponse(access_token=token, user=user)


@router.post("/login", response_model=TokenResponse)
async def login(payload: LoginRequest, request: Request) -> TokenResponse:
    services: ServiceContainer = request.app.state.services
    record = services.store.get_user_by_email(payload.email)
    if record is None:
        raise UnauthorizedError("Invalid email or password.")
    user, stored_hash = record
    if not user.is_active or not verify_password(payload.password, stored_hash):
        raise UnauthorizedError("Invalid email or password.")

    token = create_access_token(
        subject=user.user_id,
        role=user.role.value,
        secret=services.settings.jwt_secret_key.get_secret_value(),
        expires_minutes=services.settings.jwt_expire_minutes,
    )
    return TokenResponse(access_token=token, user=user)


@router.get("/me", response_model=UserProfile)
async def get_me(user: UserProfile = Depends(get_current_user)) -> UserProfile:  # noqa: B008
    return user


@router.post("/api-keys", response_model=ApiKeyCreatedResponse, status_code=201)
async def create_api_key(
    payload: ApiKeyCreateRequest,
    request: Request,
    user: UserProfile = Depends(get_current_user),  # noqa: B008
) -> ApiKeyCreatedResponse:
    services: ServiceContainer = request.app.state.services
    raw_key, prefix, digest = generate_api_key()
    info = services.store.create_api_key(
        key_id=uuid.uuid4().hex[:16],
        user_id=user.user_id,
        name=payload.name.strip(),
        key_prefix=prefix,
        key_hash=digest,
    )
    return ApiKeyCreatedResponse(**info.model_dump(), api_key=raw_key)


@router.get("/api-keys", response_model=list[ApiKeyInfo])
async def list_api_keys(
    request: Request,
    user: UserProfile = Depends(get_current_user),  # noqa: B008
) -> list[ApiKeyInfo]:
    services: ServiceContainer = request.app.state.services
    return services.store.list_api_keys(user.user_id)


@router.delete("/api-keys/{key_id}")
async def revoke_api_key(
    key_id: str,
    request: Request,
    user: UserProfile = Depends(get_current_user),  # noqa: B008
) -> dict[str, bool]:
    services: ServiceContainer = request.app.state.services
    if not services.store.revoke_api_key(key_id, user_id=user.user_id):
        raise NotFoundError("API key not found.")
    return {"revoked": True}
