"""
Reproducibility helpers: run ids, run metadata and artifact writing.

Every artifact produced by the harness carries the flags required for honest
reporting: ``is_mock`` (LLM is the offline mock) and ``embedding_fallback``
(embeddings are the deterministic hash fallback, i.e. **not** semantically
meaningful). Both are written into the JSON metadata *and* repeated as columns
in every CSV row, so a result can never be separated from its provenance.

Nothing is written unless the caller passes ``output_dir`` explicitly; there is
no default directory, no ``experiments/`` side effect and no network access.

Python 3.9.6: ``Optional``/``Any``/``Dict``/``List``/``Union`` from ``typing``;
no PEP 604 unions; no lowercase builtin generics.
"""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Sequence, Union

__all__ = [
    "new_run_id",
    "utc_timestamp",
    "build_run_metadata",
    "write_artifacts",
]

METRICS_CSV_COLUMNS: Sequence[str] = (
    "method_name",
    "answer_relevance",
    "faithfulness",
    "evidence_coverage",
    "recall_at_5",
    "context_tokens",
    "latency_ms",
    "token_reduction_pct",
    "unavailable_metrics",
    "embedding_fallback",
    "is_mock",
)

PER_QUERY_CSV_COLUMNS: Sequence[str] = (
    "query",
    "sample_id",
    "method",
    "context_tokens",
    "latency_ms",
    "recall_at_5",
    "evidence_coverage",
    "answer_relevance",
    "faithfulness",
    "retrieved_ids",
    "passage_ids",
    "answer",
    "unavailable_metrics",
    "embedding_fallback",
    "is_mock",
)


# ---------------------------------------------------------------------------
# Time / ids
# ---------------------------------------------------------------------------


def _utc_now() -> datetime:
    """Timezone-aware UTC clock (monkeypatchable in tests)."""
    return datetime.now(timezone.utc)


def utc_timestamp() -> str:
    """UTC ISO-8601 timestamp with a trailing ``Z`` (second resolution)."""
    return _utc_now().replace(microsecond=0).isoformat().replace("+00:00", "Z")


def new_run_id(prefix: str = "acwm") -> str:
    """Sortable run id: ``<prefix>_<UTC timestamp>_<short digest>``.

    The suffix is a deterministic ``sha256`` digest of the timestamp string, not
    ``uuid4`` randomness: two runs in the same second collide by design (they
    are then the same run window) while the timestamp keeps ids sortable.
    """
    import hashlib

    stamp = _utc_now().strftime("%Y%m%dT%H%M%SZ")
    digest = hashlib.sha256(stamp.encode("utf-8")).hexdigest()[:6]
    base = str(prefix or "acwm").strip() or "acwm"
    return "{0}_{1}_{2}".format(base, stamp, digest)


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


def _provider_name(provider: Any) -> str:
    if provider is None:
        return "none"
    name = getattr(provider, "name", None)
    if name:
        return str(name)
    return type(provider).__name__


def _provider_is_mock(provider: Any) -> bool:
    if provider is None:
        return True
    explicit = getattr(provider, "is_mock", None)
    if isinstance(explicit, bool) and explicit:
        return True
    return _provider_name(provider).strip().lower() == "mock"


def _embedding_model(embedding_service: Any, settings: Any) -> str:
    if embedding_service is not None:
        name = getattr(embedding_service, "model_name", None)
        if name:
            return str(name)
    return str(getattr(settings, "embedding_model", "") or "")


def _embedding_fallback(embedding_service: Any) -> bool:
    if embedding_service is None:
        return False
    flag = getattr(embedding_service, "is_fallback", None)
    if flag is None:
        flag = getattr(embedding_service, "is_mock", None)
    return bool(flag)


def build_run_metadata(
    settings: Any,
    provider: Any,
    embedding_service: Any,
    chunks: Sequence[Any],
    methods: Sequence[str],
    seed: int,
    num_queries: int,
) -> Dict[str, Any]:
    """Build the locked provenance dict for one benchmark run."""
    try:
        corpus_size = len(list(chunks or []))
    except TypeError:
        corpus_size = 0
    return {
        "run_id": new_run_id(),
        "timestamp": utc_timestamp(),
        "llm_provider": _provider_name(provider),
        "is_mock": bool(_provider_is_mock(provider)),
        "embedding_model": _embedding_model(embedding_service, settings),
        "embedding_fallback": bool(_embedding_fallback(embedding_service)),
        "chunk_size": int(getattr(settings, "chunk_size", 0) or 0),
        "chunk_overlap": int(getattr(settings, "chunk_overlap", 0) or 0),
        "seed": int(seed),
        "methods": [str(method) for method in (methods or [])],
        "corpus_chunk_count": corpus_size,
        "num_queries": int(num_queries),
    }


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------


def _json_default(value: Any) -> Any:
    """Fallback serialiser for pydantic models / numpy scalars / paths."""
    for attribute in ("model_dump", "dict"):
        method = getattr(value, attribute, None)
        if callable(method):
            try:
                return method()
            except Exception:  # noqa: BLE001 - try the next strategy
                pass
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except Exception:  # noqa: BLE001
            pass
    return str(value)


def _csv_value(value: Any) -> Any:
    """Flatten lists/dicts/Nones so ``csv.writer`` receives plain scalars."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False, default=_json_default)
    return value


def _run_id_of(run: Any) -> str:
    metadata = getattr(run, "metadata", None) or {}
    run_id = metadata.get("run_id") if isinstance(metadata, dict) else None
    return str(run_id) if run_id else new_run_id()


def write_artifacts(run: Any, output_dir: Union[str, Path]) -> Dict[str, str]:
    """Write JSON + metrics CSV + per-query CSV; return their paths.

    Only called when the caller supplied ``output_dir``. Parent directories are
    created as needed. Paths in the returned mapping are strings.
    """
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    metadata = getattr(run, "metadata", None) or {}
    run_id = _run_id_of(run)
    # Conservative provenance: when a flag is missing, assume the least
    # flattering state (placeholder embeddings / mock answers) rather than
    # silently promoting a result to "real".
    embedding_fallback = bool(metadata.get("embedding_fallback", True))
    is_mock = bool(metadata.get("is_mock", True))

    json_path = directory / "benchmark_{0}.json".format(run_id)
    metrics_path = directory / "metrics_{0}.csv".format(run_id)
    per_query_path = directory / "per_query_{0}.csv".format(run_id)

    payload = (
        run.model_dump()
        if callable(getattr(run, "model_dump", None))
        else dict(run)
    )
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=_json_default)
        handle.write("\n")

    with open(metrics_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(METRICS_CSV_COLUMNS)
        results = getattr(run, "results", None) or {}
        for method_name in list(results.keys()):
            row = results[method_name] or {}
            if not isinstance(row, dict):
                dumper = getattr(row, "model_dump", None)
                try:
                    row = dumper() if callable(dumper) else dict(row)
                except Exception:  # noqa: BLE001 - fall back to attribute access
                    row = {
                        column: getattr(row, column, None)
                        for column in METRICS_CSV_COLUMNS
                    }
            writer.writerow(
                [_csv_value(row.get(column)) for column in METRICS_CSV_COLUMNS[:-2]]
                + [_csv_value(embedding_fallback), _csv_value(is_mock)]
            )

    with open(per_query_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(PER_QUERY_CSV_COLUMNS)
        for record in getattr(run, "per_query", None) or []:
            writer.writerow(
                [_csv_value(record.get(column)) for column in PER_QUERY_CSV_COLUMNS[:-2]]
                + [_csv_value(embedding_fallback), _csv_value(is_mock)]
            )

    return {
        "json": str(json_path),
        "metrics_csv": str(metrics_path),
        "per_query_csv": str(per_query_path),
    }
