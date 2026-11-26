"""
Token counting utilities for the ACWM project.

Provides two strategies:
  1. **tiktoken** – exact BPE token counts for OpenAI models.
  2. **word‑based fallback** – rough heuristic (1 token ≈ 0.75 words).

Usage::

    counter = get_token_counter("gpt-4o-mini")
    n = counter.count_tokens("Hello, world!")
    truncated = counter.truncate_to_tokens(long_text, 512)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger("acwm.token_counter")

# ---------------------------------------------------------------------------
# Metadata about which tokenizer is in use
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TokenizerInfo:
    """Records which tokenizer backend is active and for which model."""

    backend: str  # "tiktoken" | "word_estimate"
    model_name: Optional[str] = None
    encoding_name: Optional[str] = None
    tokens_per_word: float = 1.33  # only meaningful for the fallback


# ---------------------------------------------------------------------------
# Abstract‑ish base so both backends share the interface
# ---------------------------------------------------------------------------

class TokenCounter:
    """Count and truncate tokens for a specific model / tokenizer."""

    def __init__(self, info: TokenizerInfo) -> None:
        self._info = info

    @property
    def info(self) -> TokenizerInfo:
        return self._info

    # -- public API (overridden by subclass) --------------------------------

    def count_tokens(self, text: str) -> int:
        """Return the number of tokens in *text*."""
        raise NotImplementedError

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """Truncate *text* so it contains at most *max_tokens* tokens."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# tiktoken backend
# ---------------------------------------------------------------------------

class _TiktokenCounter(TokenCounter):
    """Token counter backed by OpenAI's *tiktoken* library."""

    def __init__(self, model_name: str) -> None:
        import tiktoken  # deferred so the fallback works without it

        try:
            self._encoding = tiktoken.encoding_for_model(model_name)
            enc_name = self._encoding.name
        except KeyError:
            # Model not recognised – fall back to cl100k_base (GPT‑4 family)
            logger.warning(
                "tiktoken has no encoding for model '%s'; "
                "falling back to cl100k_base.",
                model_name,
            )
            self._encoding = tiktoken.get_encoding("cl100k_base")
            enc_name = "cl100k_base"

        super().__init__(
            TokenizerInfo(
                backend="tiktoken",
                model_name=model_name,
                encoding_name=enc_name,
            )
        )

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self._encoding.encode(text))

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0:
            return ""
        tokens = self._encoding.encode(text)
        if len(tokens) <= max_tokens:
            return text
        return self._encoding.decode(tokens[:max_tokens])


# ---------------------------------------------------------------------------
# Word‑based fallback
# ---------------------------------------------------------------------------

# Rough conversion factor: 1 token ≈ 0.75 words  →  1 word ≈ 1.33 tokens
_DEFAULT_TOKENS_PER_WORD: float = 1.33


class _WordEstimateCounter(TokenCounter):
    """Heuristic counter that estimates tokens from whitespace‑split words."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        tokens_per_word: float = _DEFAULT_TOKENS_PER_WORD,
    ) -> None:
        self._tokens_per_word = tokens_per_word
        super().__init__(
            TokenizerInfo(
                backend="word_estimate",
                model_name=model_name,
                tokens_per_word=tokens_per_word,
            )
        )

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        word_count = len(text.split())
        return max(1, int(word_count * self._tokens_per_word + 0.5))

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0:
            return ""
        words = text.split()
        # number of words we can keep
        max_words = max(1, int(max_tokens / self._tokens_per_word))
        if len(words) <= max_words:
            return text
        return " ".join(words[:max_words])


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

# Models known to work with tiktoken
_TIKTOKEN_SUPPORTED_PREFIXES = (
    "gpt-4",
    "gpt-3.5",
    "text-davinci",
    "text-embedding",
    "code-davinci",
    "code-cushman",
)


def _is_tiktoken_model(model_name: str) -> bool:
    """Heuristic: return True if *model_name* looks like an OpenAI model."""
    lower = model_name.lower()
    return any(lower.startswith(prefix) for prefix in _TIKTOKEN_SUPPORTED_PREFIXES)


def get_token_counter(model_name: Optional[str] = None) -> TokenCounter:
    """Create the best available :class:`TokenCounter`.

    Parameters
    ----------
    model_name:
        An LLM / embedding model identifier.  If it looks like an OpenAI
        model **and** tiktoken is installed, the exact BPE tokenizer is used.
        Otherwise the word‑based heuristic is returned.

    Returns
    -------
    TokenCounter
        Ready‑to‑use counter instance.
    """
    if model_name and _is_tiktoken_model(model_name):
        try:
            return _TiktokenCounter(model_name)
        except ImportError:
            logger.info(
                "tiktoken not installed; using word‑estimate counter for '%s'.",
                model_name,
            )
            return _WordEstimateCounter(model_name=model_name)

    # For non‑OpenAI models, still try tiktoken with cl100k_base as a
    # reasonable default if the library happens to be available.
    if model_name:
        try:
            import tiktoken  # noqa: F401

            return _TiktokenCounter(model_name)
        except ImportError:
            pass

    return _WordEstimateCounter(model_name=model_name)
