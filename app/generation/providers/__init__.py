"""Pluggable LLM provider adapters (Phase 1: mock only)."""

from app.generation.providers.mock import MockProvider

__all__ = ["MockProvider"]
