"""Provider-independent LLM interface and structured JSON validation helpers."""

from __future__ import annotations

import json
import re
from typing import Protocol, TypeVar

from pydantic import BaseModel
from pydantic import ValidationError as PydanticValidationError

from app.core.exceptions import LLMOutputError

T = TypeVar("T", bound=BaseModel)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*\}|\[.*\])\s*```", re.DOTALL)


class LLMProvider(Protocol):
    """Unified interface implemented by Ollama and OpenRouter providers."""

    provider_name: str
    model_name: str

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a text response from the LLM."""
        ...


def parse_structured_json(raw_text: str, schema: type[T]) -> T:
    """Extract and validate a JSON object from LLM output against a Pydantic schema."""
    candidate = raw_text.strip()
    match = _JSON_BLOCK_RE.search(candidate)
    if match:
        candidate = match.group(1).strip()
    else:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start : end + 1]

    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise LLMOutputError("LLM returned invalid JSON.") from exc

    try:
        return schema.model_validate(payload)
    except PydanticValidationError as exc:
        raise LLMOutputError("LLM JSON output did not match the expected schema.") from exc
