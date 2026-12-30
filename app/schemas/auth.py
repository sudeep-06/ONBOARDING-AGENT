"""Pydantic v2 schemas for authentication, RBAC, and API keys."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class UserRole(StrEnum):
    """Role-based access control levels."""

    ADMIN = "admin"
    MEMBER = "member"
    VIEWER = "viewer"


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=8, max_length=128)
    role: UserRole = Field(default=UserRole.MEMBER)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)


class UserProfile(BaseModel):
    user_id: str
    email: str
    role: UserRole
    is_active: bool = True
    created_at: datetime | None = None


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"  # noqa: S105 - OAuth2 token scheme literal
    user: UserProfile


class ApiKeyCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)


class ApiKeyInfo(BaseModel):
    key_id: str
    name: str
    key_prefix: str
    created_at: datetime | None = None
    revoked: bool = False


class ApiKeyCreatedResponse(ApiKeyInfo):
    api_key: str
