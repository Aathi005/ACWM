"""Query-trace helpers for the ACWM dashboard (pure, Streamlit-free).

The Ask page records every successful ``/query`` payload in a small,
session-scoped history; the Inspection page replays one of those recorded
traces.  Everything here is a plain function over mappings and session-state
dictionaries so it can be unit-tested without a Streamlit runtime.

Scientific-integrity rules encoded here:

* latency is only reported when the backend measured it (``metadata.latency_ms``
  or the per-stage ACWM ``timing`` map); a baseline's ``method_total_ms`` alone
  is never converted or guessed;
* a budget is only presented as active when the method actually uses the
  adaptive budget (``flags["uses_adaptive_budget"]``);
* compression is only claimed when the method uses compression and the backend
  reported ``was_compressed``.

Python 3.9.6: no PEP 604 unions, no lowercase builtin generics at runtime.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

from app.frontend.client import result_method
from app.frontend.components.charts import ACWM_STAGES, METHOD_LABELS, STAGE_LABELS

__all__ = [
    "LAST_QUERY_KEY",
    "TRACE_HISTORY_KEY",
    "MAX_TRACE_HISTORY",
    "query_latency_ms",
    "append_trace",
    "trace_entries",
    "trace_label",
    "trace_payload",
    "funnel_summary",
    "record_trace_in_session",
]

#: Session-state key holding the most recent ``/query`` payload.
LAST_QUERY_KEY = "acwm_last_query"

#: Session-state key holding the recorded trace history (newest first).
TRACE_HISTORY_KEY = "acwm_trace_history"

#: Upper bound on the recorded history length.
MAX_TRACE_HISTORY = 20


# ── Small defensive coercions ──────────────────────────────────────
def _finite(value: Any) -> Optional[float]:
    """Return *value* as a finite ``float``, or ``None`` (never raises)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _integer(value: Any) -> Optional[int]:
    """Return *value* as an ``int``, or ``None`` (never raises)."""
    number = _finite(value)
    if number is None:
        return None
    return int(round(number))


def _mapping(value: Any) -> Mapping[str, Any]:
    """Return *value* as a mapping, or an empty mapping."""
    return value if isinstance(value, Mapping) else {}


def _sequence(value: Any) -> List[Any]:
    """Return *value* as a list of raw items, or an empty list."""
    if isinstance(value, (list, tuple)):
        return list(value)
    return []


def _stage_label(key: str) -> str:
    """Return the human stage label without the leading ``N. `` numbering."""
    label = str(STAGE_LABELS.get(key, key))
    head, separator, tail = label.partition(". ")
    if separator and head.strip().isdigit():
        return tail
    return label


# ── Latency ────────────────────────────────────────────────────────
def query_latency_ms(payload: Mapping[str, Any]) -> Optional[float]:
    """Return the measured total latency in milliseconds, or ``None``.

    ``metadata.latency_ms`` wins because every method reports it in
    milliseconds.  Otherwise the ACWM per-stage ``timing`` entries (also
    milliseconds) are summed.  A baseline's ``timing.method_total_ms`` is
    recorded in **seconds**, so it is never summed or converted here: without
    ``metadata.latency_ms`` the value stays unknown rather than guessed.
    """
    if not isinstance(payload, Mapping):
        return None

    metadata = _mapping(payload.get("metadata"))
    measured = _finite(metadata.get("latency_ms"))
    if measured is not None:
        return measured

    timing = payload.get("timing")
    if not isinstance(timing, Mapping):
        return None

    total = 0.0
    seen = False
    for key, value in timing.items():
        if str(key) == "method_total_ms":
            # Seconds, not milliseconds: never mixed into a millisecond sum.
            continue
        number = _finite(value)
        if number is None:
            continue
        total += number
        seen = True
    return total if seen else None


# ── History ────────────────────────────────────────────────────────
def append_trace(
    history: Any,
    payload: Mapping[str, Any],
    recorded_at: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Return a new history list with *payload* prepended (newest first).

    Repeated identical queries are recorded again on purpose: the history is a
    log of what was asked, not a set of distinct questions.
    """
    entries = trace_entries(history)
    timestamp = _finite(recorded_at)
    if timestamp is None:
        timestamp = time.time()
    query_text = ""
    if isinstance(payload, Mapping):
        query_text = str(payload.get("query") or "")
    entry: Dict[str, Any] = {
        "recorded_at": float(timestamp),
        "query": query_text,
        "method": result_method(payload),
        "latency_ms": query_latency_ms(payload),
        "payload": payload if isinstance(payload, Mapping) else {},
    }
    return ([entry] + entries)[:MAX_TRACE_HISTORY]


def trace_entries(history: Any) -> List[Dict[str, Any]]:
    """Normalize an arbitrary session value into a trace-entry list.

    Malformed items are ignored instead of raising; valid entries are copied so
    callers can never mutate the stored session value by accident.
    """
    entries: List[Dict[str, Any]] = []
    for raw in _sequence(history):
        if not isinstance(raw, Mapping):
            continue
        payload = raw.get("payload")
        if not isinstance(payload, Mapping):
            continue
        entries.append(
            {
                "recorded_at": _finite(raw.get("recorded_at")),
                "query": str(raw.get("query") or ""),
                "method": str(raw.get("method") or ""),
                "latency_ms": _finite(raw.get("latency_ms")),
                "payload": payload,
            }
        )
        if len(entries) >= MAX_TRACE_HISTORY:
            break
    return entries


def trace_payload(entry: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the ``/query`` payload recorded in *entry*, or ``{}``."""
    if not isinstance(entry, Mapping):
        return {}
    payload = entry.get("payload")
    return payload if isinstance(payload, Mapping) else {}


def trace_label(entry: Mapping[str, Any]) -> str:
    """Return the compact selector label for one recorded trace."""
    data: Mapping[str, Any] = entry if isinstance(entry, Mapping) else {}

    recorded_at = _finite(data.get("recorded_at"))
    if recorded_at is None:
        clock = "--:--"
    else:
        try:
            clock = time.strftime("%H:%M", time.localtime(recorded_at))
        except (OSError, OverflowError, ValueError):  # pragma: no cover - exotic
            clock = "--:--"

    query_text = " ".join(str(data.get("query") or "").split())
    if len(query_text) > 48:
        snippet = query_text[:47].rstrip() + "…"
    else:
        snippet = query_text

    method_key = str(data.get("method") or "").strip().lower()
    method_text = METHOD_LABELS.get(method_key)
    if not method_text:
        method_text = str(data.get("method") or "").strip() or "not reported by the backend"

    latency = _finite(data.get("latency_ms"))
    latency_text = "— ms" if latency is None else "{0:.1f} ms".format(latency)

    return '[{clock}] "{snippet}" · {method} · {latency}'.format(
        clock=clock,
        snippet=snippet,
        method=method_text,
        latency=latency_text,
    )


def record_trace_in_session(session_state: Any, payload: Mapping[str, Any]) -> None:
    """Append *payload* to ``session_state[TRACE_HISTORY_KEY]`` defensively.

    Works with Streamlit's ``SessionStateProxy`` and with any plain dict-like
    double used in tests; a broken session object is ignored, never fatal.
    """
    if not isinstance(payload, Mapping):
        return
    try:
        history = session_state.get(TRACE_HISTORY_KEY)
    except Exception:  # noqa: BLE001 - exotic session doubles must not raise
        history = None
    updated = append_trace(history, payload)
    try:
        session_state[TRACE_HISTORY_KEY] = updated
    except Exception:  # noqa: BLE001 - a read-only session is still not fatal
        return


# ── Funnel / stage summary ─────────────────────────────────────────
def funnel_summary(
    payload: Mapping[str, Any],
    flags: Mapping[str, bool],
) -> Dict[str, Any]:
    """Summarize the retrieval funnel and stage timings of one trace.

    The summary is method-aware: budget values, compression and MMR are only
    reported as active when the executed method actually uses them.
    """
    data: Mapping[str, Any] = payload if isinstance(payload, Mapping) else {}
    flag_map: Mapping[str, Any] = flags if isinstance(flags, Mapping) else {}

    metadata = _mapping(data.get("metadata"))
    method = result_method(data).strip().lower()

    uses_adaptive_budget = bool(flag_map.get("uses_adaptive_budget"))
    uses_mmr = bool(flag_map.get("uses_mmr"))
    uses_compression = bool(flag_map.get("uses_compression"))
    if "uses_retrieval" in flag_map:
        uses_retrieval = bool(flag_map.get("uses_retrieval"))
    else:
        uses_retrieval = method != "full_context"

    candidates = _sequence(data.get("candidates"))
    selected_passages = _sequence(data.get("selected_passages"))
    assembled_passages = _sequence(data.get("assembled_passages"))

    corpus_chunks = _integer(metadata.get("corpus_chunks"))

    retrieved: Optional[int] = None
    if method == "full_context":
        retrieved = None
    elif candidates:
        retrieved = len(candidates)
    else:
        retrieved = _integer(metadata.get("candidate_count"))
        if retrieved is None:
            retrieved = _integer(metadata.get("dense_hits"))

    selected: int = 0
    if selected_passages:
        selected = len(selected_passages)
    else:
        fallback = _integer(metadata.get("selected_count"))
        if fallback is None:
            fallback = _integer(metadata.get("retained_passages"))
        if fallback is not None:
            selected = fallback
        else:
            selected = len(selected_passages)

    budget_tokens: Optional[int] = None
    if uses_adaptive_budget:
        budget_tokens = _integer(_mapping(data.get("budget_estimate")).get("budget_tokens"))

    context_tokens = _integer(data.get("context_tokens"))

    compression_triggered = False
    if uses_compression:
        compression_triggered = bool(
            _mapping(data.get("compression")).get("was_compressed")
        )

    stage_ms: List[Tuple[str, float]] = []
    timing = data.get("timing")
    if isinstance(timing, Mapping):
        for key in ACWM_STAGES:
            number = _finite(timing.get(key))
            if number is None:
                continue
            stage_ms.append((_stage_label(key), number))

    return {
        "retrieved": retrieved,
        "selected": selected,
        "assembled": len(assembled_passages) if assembled_passages else None,
        "budget_tokens": budget_tokens,
        "context_tokens": context_tokens,
        "compression_triggered": compression_triggered,
        "uses_mmr": uses_mmr,
        "uses_adaptive_budget": uses_adaptive_budget,
        "uses_compression": uses_compression,
        "uses_retrieval": uses_retrieval,
        "stage_ms": stage_ms,
        "total_ms": query_latency_ms(data),
        "corpus_chunks": corpus_chunks,
    }
