"""Structured metrics (Prometheus text format), request IDs, and optional OTEL hook."""

from __future__ import annotations

import threading
import time
import uuid
from collections import defaultdict
from typing import Any


class MetricsRegistry:
    """Zero-dependency thread-safe Prometheus exposition registry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._http_requests: dict[tuple[str, str, int], int] = defaultdict(int)
        self._http_duration_sum: dict[tuple[str, str], float] = defaultdict(float)
        self._http_duration_count: dict[tuple[str, str], int] = defaultdict(int)
        self._start_time = time.time()

    def record_http(self, method: str, path: str, status_code: int, duration_s: float) -> None:
        with self._lock:
            self._http_requests[(method, path, status_code)] += 1
            self._http_duration_sum[(method, path)] += max(0.0, duration_s)
            self._http_duration_count[(method, path)] += 1

    def render_prometheus(self) -> str:
        """Render all collected metrics in Prometheus text exposition format 0.0.4."""
        lines = [
            "# HELP repomind_uptime_seconds Process uptime in seconds.",
            "# TYPE repomind_uptime_seconds gauge",
            f"repomind_uptime_seconds {time.time() - self._start_time:.3f}",
            "# HELP repomind_http_requests_total Total HTTP requests handled.",
            "# TYPE repomind_http_requests_total counter",
        ]
        with self._lock:
            for (method, path, code), count in sorted(self._http_requests.items()):
                lines.append(
                    f'repomind_http_requests_total{{method="{method}",'
                    f'path="{path}",status="{code}"}} {count}'
                )
            lines.append("# HELP repomind_http_request_duration_seconds HTTP request duration.")
            lines.append("# TYPE repomind_http_request_duration_seconds summary")
            for (method, path), total in sorted(self._http_duration_sum.items()):
                cnt = self._http_duration_count[(method, path)]
                lines.append(
                    f'repomind_http_request_duration_seconds_sum{{method="{method}",'
                    f'path="{path}"}} {total:.6f}'
                )
                lines.append(
                    f'repomind_http_request_duration_seconds_count{{method="{method}",'
                    f'path="{path}"}} {cnt}'
                )
        return "\n".join(lines) + "\n"


def new_request_id(incoming: str | None) -> str:
    """Reuse a safe incoming X-Request-ID or generate a new correlation UUID."""
    if incoming and 1 <= len(incoming) <= 64 and incoming.replace("-", "").isalnum():
        return incoming
    return uuid.uuid4().hex


def get_otel_tracer(service_name: str = "repomind") -> Any | None:
    """Return an OpenTelemetry tracer if `opentelemetry-api` is installed, else None."""
    try:
        from opentelemetry import trace

        return trace.get_tracer(service_name)
    except Exception:
        return None
