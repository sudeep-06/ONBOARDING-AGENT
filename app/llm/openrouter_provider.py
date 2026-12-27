"""Optional OpenRouter free-model LLM provider."""

from __future__ import annotations

import httpx

from app.config import Settings
from app.core.exceptions import ExternalServiceError, ValidationError
from app.core.logging import get_logger

logger = get_logger(__name__)


class OpenRouterProvider:
    """Calls OpenRouter's OpenAI-compatible chat completions API using free models."""

    provider_name = "openrouter"

    def __init__(self, settings: Settings) -> None:
        if settings.openrouter_api_key is None:
            raise ValidationError(
                "OPENROUTER_API_KEY is not configured. Use Ollama or set OPENROUTER_API_KEY."
            )
        self._api_key = settings.openrouter_api_key.get_secret_value()
        self.base_url = settings.openrouter_base_url.rstrip("/")
        self.model_name = settings.openrouter_model
        self.timeout = settings.llm_timeout_seconds

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "X-Title": "RepoMind",
        }
        payload = {
            "model": self.model_name,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout, transport=transport) as client:
                response = await client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise ExternalServiceError("OpenRouter request timed out.") from exc
        except httpx.RequestError as exc:
            raise ExternalServiceError("Could not reach OpenRouter API.") from exc

        if response.status_code >= 400:
            raise ExternalServiceError(
                f"OpenRouter returned status {response.status_code}."
            )

        data = response.json()
        choices = data.get("choices", [])
        if not choices:
            raise ExternalServiceError("OpenRouter returned no completion choices.")
        content = choices[0].get("message", {}).get("content")
        if not content or not isinstance(content, str):
            raise ExternalServiceError("OpenRouter returned an empty response.")
        logger.info("Generated response via OpenRouter (%s)", self.model_name)
        return content.strip()
