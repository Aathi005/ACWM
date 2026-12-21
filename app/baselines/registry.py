"""
Registry of the five evaluation baselines (locked Phase-6 interface).

``DEFAULT_METHODS`` fixes the comparison order used by the harness, the backend
and the dashboards. ``get_baseline`` returns a fresh baseline instance bound to
a caller-owned, already-initialised pipeline; it never creates or initialises a
pipeline itself.

Python 3.9.6: ``Tuple``/``Optional``/``Any`` from ``typing``; no PEP 604
unions; no lowercase builtin generics.
"""

from typing import Any, Dict, Optional, Tuple

from app.baselines.acwm import ACWMBaseline
from app.baselines.base import BaseBaseline
from app.baselines.fixed_compression import FixedCompressionBaseline
from app.baselines.fixed_topk import FixedTopKBaseline
from app.baselines.full_context import FullContextBaseline
from app.baselines.reranked import RerankedBaseline

__all__ = [
    "DEFAULT_METHODS",
    "METHOD_CLASSES",
    "is_supported_method",
    "get_baseline",
]

#: Canonical method order: proposed method first, then the baselines.
DEFAULT_METHODS: Tuple[str, ...] = (
    "acwm",
    "fixed_topk",
    "full_context",
    "reranked",
    "fixed_compression",
)

#: Method name -> baseline class.
METHOD_CLASSES: Dict[str, Any] = {
    "acwm": ACWMBaseline,
    "fixed_topk": FixedTopKBaseline,
    "full_context": FullContextBaseline,
    "reranked": RerankedBaseline,
    "fixed_compression": FixedCompressionBaseline,
}


def normalize_method(method: Any) -> str:
    """Lower-case/strip ``method`` (``""`` for non-strings)."""
    if not isinstance(method, str):
        return ""
    return method.strip().lower()


def is_supported_method(method: Any) -> bool:
    """``True`` when ``method`` names one of the five implemented baselines."""
    return normalize_method(method) in METHOD_CLASSES


def get_baseline(
    method: str,
    settings: Any,
    pipeline: Any,
    provider: Optional[Any] = None,
) -> BaseBaseline:
    """Instantiate the baseline for ``method``.

    Raises ``ValueError`` for an unknown method (message starts with
    ``"Unknown method"``) so the backend can map it to a 4xx response.
    """
    key = normalize_method(method)
    baseline_class = METHOD_CLASSES.get(key)
    if baseline_class is None:
        raise ValueError(
            "Unknown method {0!r}. Supported methods: {1}".format(
                method, ", ".join(DEFAULT_METHODS)
            )
        )
    return baseline_class(settings=settings, pipeline=pipeline, provider=provider)
