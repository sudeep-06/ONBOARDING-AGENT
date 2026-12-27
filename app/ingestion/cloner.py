"""Safe shallow Git cloner with strict security flags, size checks, and cleanup."""

from __future__ import annotations

import os
import shutil
import subprocess  # nosec B404 - used safely with argument lists and shell=False
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from app.config import Settings
from app.core.exceptions import ExternalServiceError, ResourceLimitError, SecurityError
from app.core.logging import get_logger
from app.core.security import ParsedGitHubRepo, safe_resolve_within

if TYPE_CHECKING:
    from collections.abc import Iterator

logger = get_logger(__name__)


def directory_size_bytes(root: Path) -> int:
    """Calculate total size of regular files under `root` without following symlinks."""
    total = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        # Skip .git metadata overhead when measuring source size
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for name in filenames:
            candidate = Path(dirpath) / name
            if candidate.is_symlink():
                continue
            try:
                total += candidate.stat().st_size
            except OSError:
                continue
    return total


class SafeGitCloner:
    """Clones public GitHub repositories safely without executing hooks or repo code."""

    def __init__(self, settings: Settings) -> None:
        self.temp_dir = settings.repomind_temp_dir
        self.max_repo_size_bytes = settings.max_repo_size_bytes
        self.timeout_seconds = settings.repomind_clone_timeout_seconds
        self.cleanup_clones = settings.repomind_cleanup_clones

    def _resolve_git_binary(self) -> str:
        git_bin = shutil.which("git")
        if not git_bin:
            raise ExternalServiceError("Git CLI is not installed or not found on PATH.")
        return git_bin

    def clone(self, parsed: ParsedGitHubRepo, *, expected_size_kb: int = 0) -> Path:
        """Perform a shallow, hookless, symlink-disabled git clone."""
        if expected_size_kb > 0 and expected_size_kb * 1024 > self.max_repo_size_bytes * 2:
            raise ResourceLimitError(
                f"Repository exceeds configured limit ({self.max_repo_size_bytes // (1024 * 1024)}"
                " MB)."
            )

        self.temp_dir.mkdir(parents=True, exist_ok=True)
        target_dir = safe_resolve_within(self.temp_dir, self.temp_dir / parsed.repo_id)
        if target_dir.exists():
            self.cleanup(target_dir)

        git_bin = self._resolve_git_binary()
        env = os.environ.copy()
        env["GIT_TERMINAL_PROMPT"] = "0"
        env["GIT_LFS_SKIP_SMUDGE"] = "1"

        cmd = [
            git_bin,
            "clone",
            "--depth",
            "1",
            "--single-branch",
            "--no-recurse-submodules",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "core.symlinks=false",
            "-c",
            "protocol.file.allow=never",
            "--",
            f"{parsed.canonical_url}.git",
            str(target_dir),
        ]

        try:
            subprocess.run(  # noqa: S603  # nosec B603 - fixed git binary, shell=False, validated URL
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=True,
            )
        except subprocess.TimeoutExpired as exc:
            self.cleanup(target_dir)
            raise ExternalServiceError("Repository clone timed out.") from exc
        except subprocess.CalledProcessError as exc:
            self.cleanup(target_dir)
            stderr = (exc.stderr or "").strip().splitlines()
            reason = stderr[-1][:180] if stderr else "unknown git error"
            raise ExternalServiceError(f"Git clone failed: {reason}") from exc

        actual_size = directory_size_bytes(target_dir)
        if actual_size > self.max_repo_size_bytes:
            self.cleanup(target_dir)
            raise ResourceLimitError(
                "Cloned repository source exceeds maximum allowed size limit."
            )

        logger.info("Safely cloned %s/%s (%d bytes)", parsed.owner, parsed.repo, actual_size)
        return target_dir

    def cleanup(self, path: Path) -> None:
        """Delete a cloned repository directory strictly inside `temp_dir`."""
        try:
            resolved = safe_resolve_within(self.temp_dir, path)
        except SecurityError:
            logger.warning("Refused to clean path outside temp directory.")
            return
        if resolved.exists():
            shutil.rmtree(resolved, ignore_errors=True)

    @contextmanager
    def cloned_repo(
        self,
        parsed: ParsedGitHubRepo,
        *,
        expected_size_kb: int = 0,
    ) -> Iterator[Path]:
        """Context manager that guarantees temporary clone cleanup on exit."""
        repo_path = self.clone(parsed, expected_size_kb=expected_size_kb)
        try:
            yield repo_path
        finally:
            if self.cleanup_clones:
                self.cleanup(repo_path)
