"""Security controls for URL validation, filesystem safety, secrets, and LLM inputs."""

from __future__ import annotations

import hashlib
import re
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from app.core.exceptions import RateLimitError, SecurityError, ValidationError

_GITHUB_OWNER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")
_GITHUB_REPO_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")

# Filenames and extensions always excluded from ingestion & indexing.
EXCLUDED_SECRET_FILENAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".env.local",
        ".env.development",
        ".env.production",
        ".env.staging",
        ".env.test",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "credentials.json",
        "service-account.json",
        ".npmrc",
        ".pypirc",
        ".netrc",
    }
)

EXCLUDED_SECRET_EXTENSIONS: frozenset[str] = frozenset(
    {".pem", ".key", ".p12", ".pfx", ".jks", ".keystore", ".kdbx", ".crt", ".der"}
)

# High-signal secret patterns for static scanning (values are never logged or returned raw).
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{36,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    (
        "generic_assignment",
        re.compile(
            r"(?i)\b(?:api_key|apikey|secret_key|access_token|auth_token|private_key)\s*"
            r"[:=]\s*['\"]([A-Za-z0-9_\-/.+=]{16,})['\"]"
        ),
    ),
)

# Prompt-injection markers neutralized when wrapping untrusted repository content.
_DELIMITER_RE = re.compile(r"</?\s*(?:repository_code|system|instructions|assistant)\s*>", re.I)


@dataclass(frozen=True)
class ParsedGitHubRepo:
    """Validated public GitHub repository identifier."""

    owner: str
    repo: str
    canonical_url: str
    repo_id: str


@dataclass(frozen=True)
class SecretFinding:
    """Redacted record of a potential credential found in source code."""

    file_path: str
    line_number: int
    rule_id: str
    severity: str
    redacted_preview: str


def validate_github_url(raw_url: str) -> ParsedGitHubRepo:
    """Validate and canonicalize a public GitHub HTTPS repository URL.

    Rejects non-HTTPS schemes, embedded credentials, query/fragment injection,
    extra path segments, and invalid owner/repository names.
    """
    if not raw_url or not isinstance(raw_url, str):
        raise ValidationError("Repository URL must be a non-empty string.")

    cleaned = raw_url.strip()
    if len(cleaned) > 300:
        raise ValidationError("Repository URL exceeds maximum allowed length.")

    parsed = urlparse(cleaned)
    if parsed.scheme.lower() != "https":
        raise ValidationError("Only HTTPS GitHub repository URLs are allowed.")
    if parsed.hostname is None or parsed.hostname.lower() != "github.com":
        raise ValidationError("Only public github.com repository URLs are supported.")
    if parsed.username or parsed.password:
        raise ValidationError("Repository URLs must not contain embedded credentials.")
    if parsed.port is not None:
        raise ValidationError("Custom ports are not allowed in repository URLs.")
    if parsed.query or parsed.fragment:
        raise ValidationError("Query strings and fragments are not allowed in repository URLs.")

    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) != 2:
        raise ValidationError("Repository URL must match https://github.com/<owner>/<repo>.")

    owner, repo = parts
    if repo.endswith(".git"):
        repo = repo[:-4]

    if not _GITHUB_OWNER_RE.match(owner):
        raise ValidationError("Invalid GitHub repository owner name.")
    if not _GITHUB_REPO_RE.match(repo) or repo in {".", ".."}:
        raise ValidationError("Invalid GitHub repository name.")

    canonical_url = f"https://github.com/{owner}/{repo}"
    repo_id = hashlib.sha256(f"{owner.lower()}/{repo.lower()}".encode()).hexdigest()[:16]
    return ParsedGitHubRepo(owner=owner, repo=repo, canonical_url=canonical_url, repo_id=repo_id)


def safe_resolve_within(root: Path, candidate: Path) -> Path:
    """Resolve `candidate` and ensure it resides strictly within `root`."""
    resolved_root = root.resolve()
    resolved_candidate = candidate.resolve()
    try:
        resolved_candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise SecurityError(f"Path escapes allowed root directory: {candidate.name}") from exc
    return resolved_candidate


def ensure_not_symlink(path: Path) -> None:
    """Reject symlinks to prevent escaping the cloned repository root."""
    if path.is_symlink():
        raise SecurityError(f"Symlinks are rejected for security reasons: {path.name}")


def is_sensitive_filename(path: Path) -> bool:
    """Return True if a file is a known secret, key, or environment file."""
    name_lower = path.name.lower()
    if name_lower in EXCLUDED_SECRET_FILENAMES:
        return True
    if name_lower.startswith(".env.") and name_lower != ".env.example":
        return True
    return path.suffix.lower() in EXCLUDED_SECRET_EXTENSIONS


def _mask_match(raw: str) -> str:
    if len(raw) <= 8:
        return "***"
    return f"{raw[:4]}...{raw[-4:]}"


def scan_text_for_secrets(file_path: str, content: str) -> list[SecretFinding]:
    """Scan text content for likely exposed credentials without returning raw secrets."""
    findings: list[SecretFinding] = []
    for line_no, line in enumerate(content.splitlines(), start=1):
        # Skip huge minified lines to keep scanning fast and predictable
        if len(line) > 2000:
            continue
        for rule_id, pattern in _SECRET_PATTERNS:
            match = pattern.search(line)
            if not match:
                continue
            token = match.group(1) if match.groups() else match.group(0)
            # Ignore obvious placeholder values in example configs
            lowered = token.lower()
            if any(
                placeholder in lowered
                for placeholder in ("example", "placeholder", "your_", "changeme", "xxxxxxx")
            ):
                continue
            severity = "high" if rule_id in {"private_key", "aws_access_key"} else "medium"
            findings.append(
                SecretFinding(
                    file_path=file_path,
                    line_number=line_no,
                    rule_id=rule_id,
                    severity=severity,
                    redacted_preview=_mask_match(token),
                )
            )
    return findings


def fence_untrusted_code(content: str, *, source_label: str) -> str:
    """Wrap untrusted repository text in explicit delimiters to resist prompt injection."""
    safe_label = _DELIMITER_RE.sub("", source_label).replace("\n", " ").strip()[:200]
    sanitized = _DELIMITER_RE.sub("[neutralized-tag]", content)
    return f'<repository_code source="{safe_label}">\n{sanitized}\n</repository_code>'


class SlidingWindowRateLimiter:
    """Lightweight thread-safe in-memory sliding-window rate limiter per client key."""

    def __init__(self, max_requests: int, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        """Record a request for `key` and raise RateLimitError if quota is exceeded."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits[key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                raise RateLimitError(
                    f"Rate limit exceeded ({self.max_requests} requests/{self.window_seconds}s)."
                )
            bucket.append(now)


class RedisSlidingWindowRateLimiter:
    """Multi-worker Redis sliding-window rate limiter with in-memory fallback."""

    def __init__(
        self,
        max_requests: int,
        *,
        window_seconds: int = 60,
        redis_url: str | None = None,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.redis_url = redis_url
        self._fallback = SlidingWindowRateLimiter(max_requests, window_seconds=window_seconds)
        self._redis: object | None = None
        if redis_url:
            try:
                from redis import Redis  # type: ignore[import-not-found]

                self._redis = Redis.from_url(redis_url, socket_timeout=1.0)
            except Exception:
                self._redis = None

    @property
    def backend_name(self) -> str:
        return "redis" if self._redis is not None else "in-memory"

    def check(self, key: str) -> None:
        if self._redis is None:
            self._fallback.check(key)
            return
        try:
            now = time.time()
            cutoff = now - self.window_seconds
            rkey = f"repomind:rl:{key}"
            pipe = self._redis.pipeline()  # type: ignore[attr-defined]
            pipe.zremrangebyscore(rkey, 0, cutoff)
            pipe.zadd(rkey, {f"{now:.6f}": now})
            pipe.zcard(rkey)
            pipe.expire(rkey, self.window_seconds + 5)
            results = pipe.execute()
            count = int(results[2])
            if count > self.max_requests:
                raise RateLimitError(
                    f"Rate limit exceeded ({self.max_requests} requests/{self.window_seconds}s)."
                )
        except RateLimitError:
            raise
        except Exception:
            self._fallback.check(key)
