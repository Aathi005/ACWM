"""
Deterministic evaluation metrics for the ACWM benchmark harness.

Scientific integrity
--------------------
Every function here is deterministic and offline. Nothing is estimated,
back-filled or hard-coded: a metric is either measured from real inputs or it
returns ``None`` and is reported in ``unavailable_metrics``.

Metric definitions
------------------
* ``token_reduction_pct(T_base, T_acwm) = (T_base - T_acwm) / T_base * 100``
  with ``T_base <= 0`` guarded to ``0.0``. The result is **not clamped** (a
  method that uses more tokens than the reference legitimately yields a
  negative percentage); only division by zero is guarded, as documented.
* ``recall_at_5`` = ``|top5(retrieved) ∩ relevant| / |relevant|``; ``None`` when
  no relevant chunk is known, so "not measurable" is never confused with 0.0.
* ``evidence_coverage`` = fraction of gold evidence spans whose unique content
  tokens are at least ``EVIDENCE_COVERAGE_THRESHOLD`` (0.6) present in the final
  context text; ``None`` when the sample has no gold evidence.
* Answer Relevance and Faithfulness come from an optional LLM judge. The judge
  is **never** called for the offline mock provider (``provider is None`` or
  ``provider.name == "mock"``); those two metrics are then ``None``.

Python 3.9.6: ``Optional``/``Any``/``Dict``/``List``/``Mapping``/``Sequence``
from ``typing``; no PEP 604 unions; no lowercase builtin generics.
"""

import re
from collections.abc import Mapping as _MappingABC
from typing import Any, Dict, List, Optional, Sequence, Set

from app.acwm.scoring import STOPWORDS

__all__ = [
    "EVIDENCE_COVERAGE_THRESHOLD",
    "CONTENT_TOKEN_RE",
    "token_reduction_pct",
    "recall_at_5",
    "evidence_coverage",
    "relevant_chunk_ids",
    "judge_answer_relevance",
    "judge_faithfulness",
    "build_method_metrics",
]

#: Minimum share of an evidence span's content tokens that must appear in the
#: context for that span to count as covered.
EVIDENCE_COVERAGE_THRESHOLD = 0.6

#: Content-token pattern used for all lexical metrics.
CONTENT_TOKEN_RE = re.compile(r"[a-z0-9]+")

#: Fallback overlap ratio accepted by ``relevant_chunk_ids`` when no chunk
#: contains the evidence span verbatim.
_EVIDENCE_MATCH_THRESHOLD = 0.6

_WHITESPACE_RE = re.compile(r"\s+")
_SCORE_RE = re.compile(r"SCORE\s*[:=]\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _content_tokens(text: str) -> List[str]:
    """Lowercase alphanumeric tokens minus the shared English stop-word list."""
    return [
        token
        for token in CONTENT_TOKEN_RE.findall(str(text or "").lower())
        if token not in STOPWORDS
    ]


def _normalise(text: str) -> str:
    """Case-folded, whitespace-collapsed text used for substring matching."""
    return _WHITESPACE_RE.sub(" ", str(text or "").lower()).strip()


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from an object attribute or a mapping."""
    value = getattr(obj, name, None)
    if value is not None:
        return value
    if isinstance(obj, _MappingABC):
        return obj.get(name, default)
    return default


def _mean(values: Sequence[float]) -> Optional[float]:
    """Arithmetic mean of a non-empty float list, else ``None``."""
    items = [float(v) for v in values]
    if not items:
        return None
    return float(sum(items) / float(len(items)))


def _to_float(value: Any) -> Optional[float]:
    """``float(value)`` unless it is ``None``/non-numeric/non-finite-ish."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _answer_text(answer: Any) -> str:
    """Plain answer text from an ``Answer``-like object, mapping or string."""
    if answer is None:
        return ""
    if isinstance(answer, str):
        return answer
    text = getattr(answer, "answer", None)
    if text is None and isinstance(answer, _MappingABC):
        text = answer.get("answer", "")
    return str(text or "")


# ---------------------------------------------------------------------------
# Token reduction
# ---------------------------------------------------------------------------


def token_reduction_pct(base_tokens: Any, acwm_tokens: Any) -> float:
    """``((base - acwm) / base) * 100``; ``base <= 0`` returns ``0.0``.

    Deliberately unclamped: negative values mean the method used *more* tokens
    than the reference and must stay visible. Only the division is guarded.
    """
    base = _to_float(base_tokens)
    other = _to_float(acwm_tokens)
    if base is None or other is None or base <= 0.0:
        return 0.0
    return float((base - other) / base * 100.0)


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------


def recall_at_5(
    retrieved_ids: Sequence[str], relevant_ids: Sequence[str]
) -> Optional[float]:
    """Fraction of relevant chunks present in the first five retrieved ids."""
    relevant: Set[str] = {str(item) for item in (relevant_ids or []) if str(item)}
    if not relevant:
        return None

    top: List[str] = []
    seen: Set[str] = set()
    for item in retrieved_ids or []:
        cid = str(item)
        if cid in seen:
            continue
        seen.add(cid)
        top.append(cid)
        if len(top) == 5:
            break

    hits = len(relevant.intersection(top))
    return float(hits) / float(len(relevant))


def evidence_coverage(
    context_text: str, evidence_texts: Sequence[str]
) -> Optional[float]:
    """Fraction of gold evidence spans covered by ``context_text`` (lexical)."""
    spans = [
        str(span).strip()
        for span in (evidence_texts or [])
        if span is not None and str(span).strip()
    ]
    if not spans:
        return None

    context_norm = _normalise(context_text)
    context_tokens: Set[str] = set(_content_tokens(context_text))
    covered = 0
    for span in spans:
        span_tokens: Set[str] = set(_content_tokens(span))
        if not span_tokens:
            if _normalise(span) and _normalise(span) in context_norm:
                covered += 1
            continue
        overlap = len(span_tokens.intersection(context_tokens)) / float(
            len(span_tokens)
        )
        if overlap >= EVIDENCE_COVERAGE_THRESHOLD:
            covered += 1
    return float(covered) / float(len(spans))


def relevant_chunk_ids(
    evidence_texts: Sequence[str], chunks: Sequence[Any]
) -> List[str]:
    """Map gold evidence spans onto chunk ids (substring first, overlap second).

    Deterministic: chunks are visited in the supplied order, exact normalised
    substrings win over token-overlap approximations, and ties keep the earliest
    chunk. Returns de-duplicated ids in first-match order.
    """
    chunk_list = list(chunks or [])
    if not chunk_list:
        return []

    prepared: List[Dict[str, Any]] = []
    for chunk in chunk_list:
        text = str(_field(chunk, "text", "") or "")
        prepared.append(
            {
                "chunk_id": str(_field(chunk, "chunk_id", "") or ""),
                "norm": _normalise(text),
                "tokens": set(_content_tokens(text)),
            }
        )

    matched: List[str] = []
    for raw_span in evidence_texts or []:
        span = str(raw_span or "").strip()
        if not span:
            continue
        span_norm = _normalise(span)
        span_tokens: Set[str] = set(_content_tokens(span))

        best_id: Optional[str] = None
        best_score = 0.0
        exact = False
        for entry in prepared:
            if span_norm and span_norm in entry["norm"]:
                best_id = entry["chunk_id"]
                exact = True
                break
            if not span_tokens:
                continue
            overlap = len(span_tokens.intersection(entry["tokens"])) / float(
                len(span_tokens)
            )
            if overlap > best_score:
                best_score = overlap
                best_id = entry["chunk_id"]

        if best_id is None:
            continue
        if not exact and best_score < _EVIDENCE_MATCH_THRESHOLD:
            continue
        if best_id not in matched:
            matched.append(best_id)

    return matched


# ---------------------------------------------------------------------------
# LLM-judge metrics (never used with the mock provider)
# ---------------------------------------------------------------------------

_RELEVANCE_PROMPT = (
    "You are a strict evaluation judge for a retrieval-augmented QA system. "
    "Rate how directly the ANSWER addresses the QUESTION using only the "
    "provided CONTEXT. Reply with exactly one line in the form "
    "'SCORE: <number between 0 and 1>'.\n\n"
    "QUESTION:\n{query}\n\nANSWER:\n{answer}\n\nCONTEXT:\n{context}\n"
)

_FAITHFULNESS_PROMPT = (
    "You are a strict evaluation judge for a retrieval-augmented QA system. "
    "Rate how fully the ANSWER is supported by the provided CONTEXT, penalising "
    "any claim that the context does not contain. Reply with exactly one line in "
    "the form 'SCORE: <number between 0 and 1>'.\n\n"
    "QUESTION:\n{query}\n\nANSWER:\n{answer}\n\nCONTEXT:\n{context}\n"
)


def _provider_is_mock(provider: Any) -> bool:
    if provider is None:
        return True
    name = getattr(provider, "name", None)
    if name is None:
        return False
    return str(name).strip().lower() == "mock"


def _judge(
    provider: Any, template: str, query: str, answer: Any, context: str
) -> Optional[float]:
    """One deterministic judge call; ``None`` on any failure or mock provider."""
    if _provider_is_mock(provider):
        return None
    if not callable(getattr(provider, "generate", None)):
        return None
    prompt = template.format(
        query=str(query or ""),
        answer=_answer_text(answer),
        context=str(context or ""),
    )
    try:
        response = provider.generate(
            prompt=prompt, query=str(query or ""), context=str(context or "")
        )
    except Exception:  # noqa: BLE001 - a judge failure is "unavailable", not 0.0
        return None
    match = _SCORE_RE.search(_answer_text(response))
    if not match:
        return None
    try:
        score = float(match.group(1))
    except (TypeError, ValueError):
        return None
    if score < 0.0:
        return 0.0
    if score > 1.0:
        return 1.0
    return score


def judge_answer_relevance(
    provider: Any, query: str, answer: Any, context: str
) -> Optional[float]:
    """LLM-judged answer relevance in ``[0, 1]``; ``None`` for mock/failures."""
    return _judge(provider, _RELEVANCE_PROMPT, query, answer, context)


def judge_faithfulness(
    provider: Any, query: str, answer: Any, context: str
) -> Optional[float]:
    """LLM-judged faithfulness in ``[0, 1]``; ``None`` for mock/failures."""
    return _judge(provider, _FAITHFULNESS_PROMPT, query, answer, context)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

#: Metrics that may legitimately be unavailable; order is the report order.
_METRIC_ORDER = (
    "answer_relevance",
    "faithfulness",
    "evidence_coverage",
    "recall_at_5",
    "token_reduction_pct",
)

#: Keys of the dict returned by :func:`build_method_metrics` (locked contract).
_METHOD_METRIC_KEYS = (
    "method_name",
    "answer_relevance",
    "faithfulness",
    "evidence_coverage",
    "recall_at_5",
    "context_tokens",
    "latency_ms",
    "token_reduction_pct",
    "unavailable_metrics",
)


def build_method_metrics(
    method_name: str, per_query_records: Sequence[Dict[str, Any]]
) -> Dict[str, Any]:
    """Aggregate per-query records into one method-metrics dict.

    Means are taken only over rows where the metric is present; a metric with no
    available value is reported as ``None`` and listed in
    ``unavailable_metrics``. ``context_tokens`` and ``latency_ms`` always exist
    (mean ``0.0`` when there are no records).
    """
    records = [record for record in (per_query_records or []) if record is not None]

    metrics: Dict[str, Any] = {"method_name": str(method_name)}
    unavailable: List[str] = []

    for key in ("answer_relevance", "faithfulness", "evidence_coverage", "recall_at_5"):
        values = [
            value
            for value in (_to_float(record.get(key)) for record in records)
            if value is not None
        ]
        mean = _mean(values)
        metrics[key] = mean
        if mean is None:
            unavailable.append(key)

    token_values = [
        value
        for value in (_to_float(record.get("context_tokens")) for record in records)
        if value is not None
    ]
    latency_values = [
        value
        for value in (_to_float(record.get("latency_ms")) for record in records)
        if value is not None
    ]
    metrics["context_tokens"] = float(_mean(token_values) or 0.0)
    metrics["latency_ms"] = float(_mean(latency_values) or 0.0)

    reduction_values = [
        value
        for value in (_to_float(record.get("token_reduction_pct")) for record in records)
        if value is not None
    ]
    reduction = _mean(reduction_values)
    metrics["token_reduction_pct"] = reduction
    if reduction is None:
        unavailable.append("token_reduction_pct")

    metrics["unavailable_metrics"] = [
        key for key in _METRIC_ORDER if key in unavailable
    ]

    # Fixed key order, exactly matching the backend MethodMetrics schema.
    return {key: metrics[key] for key in _METHOD_METRIC_KEYS}
