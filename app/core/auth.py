"""Password hashing, HS256 JWT tokens, and API key utilities using Python stdlib."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any

from app.core.exceptions import UnauthorizedError

_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_API_KEY_PREFIX = "rm_"  # noqa: S105 - public prefix, not a secret


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


def hash_password(password: str) -> str:
    """Hash a plaintext password using scrypt with a random 16-byte salt."""
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
    )
    return f"scrypt${_b64url_encode(salt)}${_b64url_encode(digest)}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored scrypt hash in constant time."""
    parts = stored_hash.split("$")
    if len(parts) != 3 or parts[0] != "scrypt":
        return False
    try:
        salt = _b64url_decode(parts[1])
        expected = _b64url_decode(parts[2])
    except ValueError:
        return False
    candidate = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
    )
    return hmac.compare_digest(candidate, expected)


def create_access_token(
    *,
    subject: str,
    role: str,
    secret: str,
    expires_minutes: int = 60,
) -> str:
    """Create a signed HS256 JWT access token."""
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": subject,
        "role": role,
        "iat": now,
        "exp": now + expires_minutes * 60,
    }
    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    signature = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64url_encode(signature)}"


def decode_access_token(token: str, secret: str) -> dict[str, Any]:
    """Validate an HS256 JWT signature and expiration, returning its payload."""
    parts = token.split(".")
    if len(parts) != 3:
        raise UnauthorizedError("Malformed authentication token.")
    header_b64, payload_b64, sig_b64 = parts
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    try:
        actual_sig = _b64url_decode(sig_b64)
        payload_bytes = _b64url_decode(payload_b64)
        payload = json.loads(payload_bytes.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UnauthorizedError("Invalid authentication token.") from exc

    if not hmac.compare_digest(actual_sig, expected_sig):
        raise UnauthorizedError("Invalid authentication token signature.")
    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or exp < time.time():
        raise UnauthorizedError("Authentication token has expired.")
    if not isinstance(payload.get("sub"), str):
        raise UnauthorizedError("Authentication token missing subject.")
    return dict(payload)


def generate_api_key() -> tuple[str, str, str]:
    """Generate a new API key returning `(raw_key, key_prefix, sha256_hash)`."""
    raw = f"{_API_KEY_PREFIX}{secrets.token_urlsafe(32)}"
    prefix = raw[:11]
    digest = hash_api_key(raw)
    return raw, prefix, digest


def hash_api_key(raw_key: str) -> str:
    """Return the SHA-256 hex digest of an API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
