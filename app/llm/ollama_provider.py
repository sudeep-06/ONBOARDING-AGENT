"""Ollama local LLM provider (default zero-budget inference)."""

from __future__ import annotations

import httpx

from app.config import Settings
from app.core.exceptions import ExternalServiceError
from app.core.logging import get_logger

logger = get_logger(__name__)


class OllamaProvider:
    """Calls a locally running Ollama server via its REST API."""

    provider_name = "ollama"

    def __init__(self, settings: Settings) -> None:
        self.base_url = settings.ollama_base_url.rstrip("/")
        self.model_name = settings.ollama_model
        self.timeout = settings.llm_timeout_seconds

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> str:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model_name,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {"temperature": 0.1},
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout, transport=transport) as client:
                response = await client.post(url, json=payload)
        except httpx.TimeoutException as exc:
            raise ExternalServiceError("Ollama request timed out.") from exc
        except httpx.RequestError as exc:
            raise ExternalServiceError(
                "Could not connect to local Ollama server. Ensure `ollama serve` is running."
            ) from exc

        if response.status_code >= 400:
            raise ExternalServiceError(
                f"Ollama returned status {response.status_code}. "
                f"Verify model '{self.model_name}' is pulled."
            )

        data = response.json()
        message = data.get("message", {})
        content = message.get("content") if isinstance(message, dict) else None
        if not content or not isinstance(content, str):
            raise ExternalServiceError("Ollama returned an empty response.")
        logger.info("Generated response via Ollama (%s)", self.model_name)
        return content.strip()
