"""Deterministic offline LLM provider used for tests and local smoke runs."""

from typing import Any, Optional

from app.acwm.schemas import Answer

__all__ = ["MockProvider"]


class MockProvider:
    """Offline provider implementing ``app.generation.llm_interface.LLMProvider``."""

    name = "mock"

    def __init__(self, settings: Any = None) -> None:
        self.settings = settings

    def is_available(self) -> bool:
        """Mock provider is always available; it requires no network/credentials."""
        return True

    def generate(
        self,
        *,
        prompt: str,
        query: Optional[str] = None,
        context: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: float = 0.0,
    ) -> Answer:
        """Return a deterministic non-network ``Answer``."""
        query_text = query if query is not None else ""
        answer_text = "Mock LLM response."
        if query_text:
            answer_text = "Mock LLM response for query: {query}".format(query=query_text)
        elif prompt:
            answer_text = "Mock LLM response for prompt: {prompt}".format(prompt=prompt)

        return Answer(
            answer=answer_text,
            sources=[],
            is_mock=True,
            provider="mock",
            model="mock",
            prompt_tokens=0,
            completion_tokens=0,
        )
