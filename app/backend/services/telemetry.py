"""Session-scoped backend telemetry for ``/health`` and ``/stats``.

Two independent sources are exposed through small, never-raising helpers:

* **Corpus / index telemetry** — derived from the live corpus chunks and the
  active vector store (dimension + precision label, token totals, approximate
  index footprint in MB).
* **Pipeline telemetry** — a cumulative, in-memory ``PipelineTelemetry``
  tracker for successful ``POST /query`` runs that used the full ACWM pipeline.
  Baselines are never tracked: they implement neither an adaptive budget nor
  conditional compression, so the metrics would be meaningless for them.

``PipelineTelemetry`` instances are meant to live in
``app.backend.main._state`` so clearing that dict restores the cold-start state
(``pipeline_runs == 0``, latency/compression/utilization ``None``).

Nothing here fabricates a measurement: when a value cannot be read, the helper
returns its documented neutral value (``0`` / ``0.0`` / ``None``).

Python 3.9.6 compatible: ``from __future__ import annotations`` plus
``typing.Any/Dict/Mapping/Optional/Tuple``; no PEP 604 unions and no lowercase
builtin generics at runtime.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Tuple

__all__ = [
    "PipelineTelemetry",
    "corpus_token_stats",
    "embedding_dimension_label",
    "index_footprint_mb",
    "index_vector_count",
]

#: Repository default embedding width (``all-MiniLM-L6-v2``).
_DEFAULT_DIMENSION = 384

#: FAISS ``IndexFlatIP`` stores one ``float32`` per component.
_BYTES_PER_COMPONENT = 4
_BYTES_PER_MB = float(1024 * 1024)

#: numpy dtype name -> display precision for the ``embedding_dim`` label.
_PRECISION_LABELS = {
    "float32": "FP32",
    "float64": "FP64",
    "float16": "FP16",
    "bfloat16": "BF16",
    "int8": "INT8",
    "uint8": "UINT8",
}
_DEFAULT_PRECISION = "FP32"


# ── Coercion helpers (never raise) ──────────────────────────────────
def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from an object attribute or a mapping."""
    if obj is None:
        return default
    try:
        value = getattr(obj, name, None)
    except Exception:  # noqa: BLE001 - exotic objects must not break telemetry
        value = None
    if value is not None:
        return value
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return default


def _as_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return number


# ── Corpus / index telemetry ────────────────────────────────────────
def corpus_token_stats(
    chunks: Any, chunk_count: Optional[int] = None
) -> Tuple[int, float]:
    """Return ``(total_indexed_tokens, avg_chunk_tokens)`` for *chunks*.

    ``chunk_count`` overrides the denominator (the API reports the corpus
    chunk count from the document store, so the average stays consistent with
    the published ``total_chunks``). Empty corpus -> ``(0, 0.0)``.
    """
    try:
        iterable = list(chunks or [])
    except TypeError:
        iterable = []

    total_tokens = 0
    for chunk in iterable:
        token_count = _as_int(_field(chunk, "token_count", 0), 0) or 0
        if token_count > 0:
            total_tokens += token_count

    count = _as_int(chunk_count, 0) or 0
    if count <= 0:
        count = len(iterable)
    if count <= 0:
        return total_tokens, 0.0
    return total_tokens, float(total_tokens) / float(count)


def index_footprint_mb(store: Any) -> float:
    """Approximate footprint of a flat index: ``ntotal * dim * 4 bytes`` in MB.

    Returns ``0.0`` when there is no store, no vectors, or an unreadable
    dimension — never an estimate for an index that does not exist.
    """
    if store is None:
        return 0.0

    ntotal = _as_int(_field(store, "index_size", None), None)
    if ntotal is None:
        ntotal = _as_int(getattr(getattr(store, "_index", None), "ntotal", None), None)
    dimension = _as_int(_field(store, "dimension", None), None)

    if ntotal is None or dimension is None or ntotal <= 0 or dimension <= 0:
        return 0.0
    return float(ntotal * dimension * _BYTES_PER_COMPONENT) / _BYTES_PER_MB


def index_vector_count(store: Any) -> int:
    """Number of vectors currently in *store* (``0`` when unreadable).

    Prefers the store's published ``index_size`` and falls back to the
    underlying FAISS index ``ntotal``. Never raises and never returns a
    negative number; an absent store reports ``0`` instead of fabricating a
    count.
    """
    if store is None:
        return 0

    try:
        ntotal = _as_int(_field(store, "index_size", None), None)
        if ntotal is None:
            ntotal = _as_int(
                getattr(getattr(store, "_index", None), "ntotal", None), None
            )
    except Exception:  # noqa: BLE001 - telemetry must never break a response
        return 0

    if ntotal is None or ntotal < 1:
        return 0
    return int(ntotal)


def embedding_dimension_label(
    store: Any = None, configured_dimension: Any = None
) -> str:
    """Return ``"<dim>-dim (<precision>)"``, e.g. ``"384-dim (FP32)"``.

    The live store's dimension/precision win; otherwise the configured
    ``embedding_dimension`` with ``FP32`` is reported (an empty corpus still
    reports the configured dimension).
    """
    dimension = _as_int(_field(store, "dimension", None), None) if store is not None else None
    if dimension is None or dimension <= 0:
        dimension = _as_int(configured_dimension, None)
    if dimension is None or dimension <= 0:
        dimension = _DEFAULT_DIMENSION

    precision = _DEFAULT_PRECISION
    if store is not None:
        dtype = getattr(getattr(store, "_vectors", None), "dtype", None)
        name = getattr(dtype, "name", None)
        if isinstance(name, str) and name in _PRECISION_LABELS:
            precision = _PRECISION_LABELS[name]

    return "{dim}-dim ({precision})".format(dim=dimension, precision=precision)


# ── Pipeline telemetry ──────────────────────────────────────────────
def _retrieval_latency_ms(result: Any) -> Optional[float]:
    """Stage-3 latency in ms (``PipelineTimer.as_dict`` values are ms)."""
    timing = _field(result, "timing", None)
    if not isinstance(timing, Mapping):
        return None
    latency = _as_float(timing.get("over_provisioned_retrieval"), None)
    if latency is None:
        return None
    return max(0.0, latency)


def _compression_triggered(result: Any) -> bool:
    """Whether Stage 7 ran because the selection exceeded ``B(q)``.

    ``metadata["over_budget"]`` is authoritative; ``compression_result
    .was_compressed`` is the fallback.
    """
    metadata = _field(result, "metadata", None)
    if isinstance(metadata, Mapping) and metadata.get("over_budget") is not None:
        return bool(metadata.get("over_budget"))
    compression = _field(result, "compression_result", None)
    return bool(_field(compression, "was_compressed", False))


def _budget_utilization_pct(result: Any) -> float:
    """Percentage of the allocated ``B(q)`` actually used (0.0 if no budget)."""
    assembled = _field(result, "assembled_context", None)
    budget_estimate = _field(result, "budget_estimate", None)
    metadata = _field(result, "metadata", None)

    context_tokens = _as_int(_field(assembled, "total_tokens", None), None)
    budget_tokens = _as_int(_field(budget_estimate, "budget_tokens", None), None)
    if isinstance(metadata, Mapping):
        if context_tokens is None:
            context_tokens = _as_int(metadata.get("context_tokens"), None)
        if budget_tokens is None:
            budget_tokens = _as_int(metadata.get("budget_tokens"), None)

    if context_tokens is None or context_tokens < 0:
        context_tokens = 0
    if budget_tokens is None or budget_tokens <= 0:
        return 0.0
    return max(0.0, float(context_tokens) / float(budget_tokens) * 100.0)


class PipelineTelemetry:
    """Cumulative, session-scoped telemetry for successful ACWM runs.

    Only ``POST /query`` runs whose effective method is ``"acwm"`` are
    recorded. Every ``record_result`` call is defensive: an unreadable
    attribute contributes its neutral value instead of raising.
    """

    def __init__(self) -> None:
        self.runs: int = 0
        self._latency_total_ms: float = 0.0
        self._latency_samples: int = 0
        self._compression_hits: int = 0
        self._utilization_total_pct: float = 0.0
        self._utilization_samples: int = 0

    def record_result(self, result: Any) -> None:
        """Record one successful ACWM pipeline result (never raises)."""
        try:
            latency = _retrieval_latency_ms(result)
            triggered = _compression_triggered(result)
            utilization = _budget_utilization_pct(result)
        except Exception:  # noqa: BLE001 - telemetry must never break a query
            return

        self.runs += 1
        if latency is not None:
            self._latency_total_ms += latency
            self._latency_samples += 1
        if triggered:
            self._compression_hits += 1
        self._utilization_total_pct += utilization
        self._utilization_samples += 1

    @property
    def avg_retrieval_latency_ms(self) -> Optional[float]:
        if self._latency_samples <= 0:
            return None
        return self._latency_total_ms / float(self._latency_samples)

    @property
    def compression_trigger_rate(self) -> Optional[float]:
        """Percentage (0–100) of tracked runs where Stage 7 triggered."""
        if self.runs <= 0:
            return None
        return float(self._compression_hits) / float(self.runs) * 100.0

    @property
    def mean_budget_utilization(self) -> Optional[float]:
        """Average percentage (0–100) of ``B(q)`` used across tracked runs."""
        if self._utilization_samples <= 0:
            return None
        return self._utilization_total_pct / float(self._utilization_samples)

    def snapshot(self) -> Dict[str, Any]:
        """Return the four pipeline-telemetry fields (never raises)."""
        return {
            "pipeline_runs": int(self.runs),
            "avg_retrieval_latency_ms": self.avg_retrieval_latency_ms,
            "compression_trigger_rate": self.compression_trigger_rate,
            "mean_budget_utilization": self.mean_budget_utilization,
        }
