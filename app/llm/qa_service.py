"""RAG Q&A service with provider selection, citation extraction, and verification."""

from __future__ import annotations

import re
import time

from app.config import Settings
from app.core.exceptions import NotFoundError, ValidationError
from app.db.sqlite import SQLiteStore
from app.llm.base import LLMProvider
from app.llm.ollama_provider import OllamaProvider
from app.llm.openrouter_provider import OpenRouterProvider
from app.llm.prompts import SYSTEM_QA_PROMPT, build_qa_user_prompt
from app.rag.retriever import CodeRetriever
from app.schemas.models import AskResponse, Citation

# Matches citations such as `app/main.py:10-25` or `src/index.ts:12`
_CITATION_RE = re.compile(r"([A-Za-z0-9_./-]+\.[A-Za-z0-9]+):(\d+)(?:-(\d+))?")


def create_llm_provider(settings: Settings, override: str | None = None) -> LLMProvider:
    """Instantiate the configured LLM provider (Ollama default, OpenRouter optional)."""
    choice = (override or settings.llm_provider).lower()
    if choice == "ollama":
        return OllamaProvider(settings)
    if choice == "openrouter":
        return OpenRouterProvider(settings)
    raise ValidationError(f"Unsupported LLM provider: {choice}")


def extract_citations_from_text(text: str) -> list[Citation]:
    """Extract candidate `file_path:start[-end]` citations from an LLM answer."""
    seen: set[tuple[str, int, int]] = set()
    citations: list[Citation] = []
    for match in _CITATION_RE.finditer(text):
        path = match.group(1)
        start = int(match.group(2))
        end = int(match.group(3) or start)
        key = (path, start, end)
        if key in seen:
            continue
        seen.add(key)
        citations.append(Citation(file_path=path, start_line=start, end_line=end))
    return citations


class QAService:
    """Answers natural-language questions grounded in retrieved repository source chunks."""

    def __init__(
        self,
        settings: Settings,
        store: SQLiteStore,
        retriever: CodeRetriever,
    ) -> None:
        self.settings = settings
        self.store = store
        self.retriever = retriever

    async def ask(
        self,
        repo_id: str,
        question: str,
        *,
        top_k: int = 6,
        provider_override: str | None = None,
        provider_instance: LLMProvider | None = None,
    ) -> AskResponse:
        if self.store.get_repository(repo_id) is None:
            raise NotFoundError(f"Repository '{repo_id}' was not found.")

        start = time.perf_counter()
        chunks = self.retriever.search(repo_id, question, top_k=top_k)
        provider = provider_instance or create_llm_provider(self.settings, provider_override)
        user_prompt = build_qa_user_prompt(question, chunks)
        answer = await provider.generate(SYSTEM_QA_PROMPT, user_prompt)

        raw_citations = extract_citations_from_text(answer)
        if not raw_citations and chunks:
            raw_citations = [
                Citation(
                    file_path=c.file_path,
                    start_line=c.start_line,
                    end_line=c.end_line,
                )
                for c in chunks[:3]
            ]
        verified_citations = self.retriever.verify_citations(repo_id, raw_citations)
        latency_ms = int((time.perf_counter() - start) * 1000)

        self.store.append_qa_history(
            repo_id,
            question=question,
            answer=answer,
            provider=provider.provider_name,
            model=provider.model_name,
            citations=[c.model_dump() for c in verified_citations],
            latency_ms=latency_ms,
        )

        return AskResponse(
            repo_id=repo_id,
            question=question,
            answer=answer,
            provider=provider.provider_name,
            model=provider.model_name,
            citations=verified_citations,
            retrieved_chunks=chunks,
            latency_ms=latency_ms,
        )
