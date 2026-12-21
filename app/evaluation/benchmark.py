"""
Benchmark orchestration: run every baseline on the same corpus and aggregate.

Design
------
One :class:`~app.acwm.pipeline.ACWMPipeline` is constructed inside
:func:`run_benchmark`, ``initialize_retrieval`` is called **once** with the
corpus, and then every requested method answers every query through that same
pipeline. Corpus, embedding service, indexes and LLM provider are therefore
identical across methods — the only thing that differs is the method itself.

Per query, the harness records:

* ``context_tokens`` / ``latency_ms`` (measured, wall clock),
* ``recall_at_5`` against the gold evidence chunk ids,
  ``relevant_chunk_ids(sample.evidence_texts, chunks)``,
* ``evidence_coverage`` of the final context text against the gold evidence,
* ``answer_relevance`` / ``faithfulness`` **only** for non-mock providers
  (the judge is never invoked for the offline mock), otherwise ``None`` and
  listed in that row's ``unavailable_metrics``,
* ``retrieved_ids`` / ``passage_ids`` / ``answer`` for inspection.

Aggregation is done by :func:`app.evaluation.metrics.build_method_metrics`
(means over available values only). ``token_reduction_pct`` is the mean of the
**per-query** reductions against the reference method (``full_context`` when it
was run, else ``fixed_topk``, else unavailable) — see
``comparison["reference_method"]``. ``comparison`` also reports
``acwm_token_reduction_vs`` computed from the aggregate mean token counts, and
the explicit note ``"measured, not paper-reported"`` so no reader mistakes it
for a figure quoted from the paper.

Nothing here hard-codes a score, and no artifact is written unless
``output_dir`` is passed. ``seed`` is recorded in the run metadata for
provenance; every stage of the harness is deterministic, so it does not
currently change any measured value. Python 3.9.6 typing only.
"""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from pydantic import BaseModel, Field

from app.acwm.pipeline import ACWMPipeline
from app.baselines.registry import DEFAULT_METHODS, get_baseline, normalize_method
from app.embeddings.embedding_service import EmbeddingService
from app.evaluation.metrics import (
    build_method_metrics,
    evidence_coverage,
    judge_answer_relevance,
    judge_faithfulness,
    recall_at_5,
    relevant_chunk_ids,
    token_reduction_pct,
)
from app.evaluation.qasper import EvaluationSample
from app.evaluation.reproducibility import build_run_metadata, write_artifacts
from app.ingestion.chunker import Chunk
from app.utils.config import ACWMSettings, get_settings

__all__ = ["BenchmarkRun", "run_benchmark", "UNAVAILABLE_ORDER"]

#: Report order of metrics that may legitimately be unavailable.
UNAVAILABLE_ORDER: Tuple[str, ...] = (
    "answer_relevance",
    "faithfulness",
    "evidence_coverage",
    "recall_at_5",
    "token_reduction_pct",
)


class BenchmarkRun(BaseModel):
    """Result of one benchmark run (locked Phase-6 contract)."""

    results: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    num_queries: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)
    per_query: List[Dict[str, Any]] = Field(default_factory=list)
    comparison: Dict[str, Any] = Field(default_factory=dict)
    artifact_paths: Dict[str, str] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Internal helpers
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


def _chunk_id(chunk: Any) -> str:
    value = getattr(chunk, "chunk_id", None)
    if value is None and isinstance(chunk, dict):
        value = chunk.get("chunk_id")
    return str(value) if value is not None else ""


def _build_lookup(chunks: Sequence[Chunk]) -> Dict[str, Any]:
    lookup: Dict[str, Any] = {}
    for chunk in chunks:
        cid = _chunk_id(chunk)
        if cid and cid not in lookup:
            lookup[cid] = chunk
    return lookup


def _resolve_methods(methods: Optional[Sequence[str]]) -> List[str]:
    """Normalise, de-duplicate and validate the requested method names."""
    raw = list(DEFAULT_METHODS) if methods is None else list(methods)
    resolved: List[str] = []
    for method in raw:
        key = normalize_method(method)
        if not key:
            raise ValueError(
                "Unknown method {0!r}. Supported methods: {1}".format(
                    method, ", ".join(DEFAULT_METHODS)
                )
            )
        if key not in resolved:
            resolved.append(key)
    if not resolved:
        raise ValueError("At least one benchmark method is required.")
    return resolved


def _answer_text(answer: Any) -> Optional[str]:
    """Plain answer string (or ``None``) for the per-query artifact."""
    if answer is None:
        return None
    if isinstance(answer, str):
        return answer
    text = getattr(answer, "answer", None)
    if text is None and isinstance(answer, dict):
        text = answer.get("answer")
    return None if text is None else str(text)


def _check_no_nan(value: Any) -> Any:
    """Replace non-finite floats with ``None`` so JSON stays strict."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _unavailable_for(record: Dict[str, Any]) -> List[str]:
    """Ordered list of metric keys that are ``None`` in ``record``."""
    return [key for key in UNAVAILABLE_ORDER if record.get(key) is None]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_benchmark(
    queries: Sequence[EvaluationSample],
    chunks: Sequence[Chunk],
    methods: Optional[Sequence[str]] = None,
    settings: Optional[ACWMSettings] = None,
    output_dir: Optional[Union[str, Path]] = None,
    seed: int = 42,
    provider: Optional[Any] = None,
    embedding_service: Optional[Any] = None,
) -> BenchmarkRun:
    """Run every requested method on every query and aggregate the metrics.

    Raises ``ValueError`` when ``queries`` or ``chunks`` is empty, and when an
    unknown method name is requested (message starts with ``"Unknown method"``).
    Artifacts are only written when ``output_dir`` is provided.
    """
    sample_list = list(queries or [])
    chunk_list = list(chunks or [])
    if not sample_list:
        raise ValueError("run_benchmark requires at least one evaluation query.")
    if not chunk_list:
        raise ValueError("run_benchmark requires a non-empty chunk corpus.")

    resolved_settings = settings if settings is not None else get_settings()
    resolved_methods = _resolve_methods(methods)

    resolved_embedding_service = embedding_service
    if resolved_embedding_service is None:
        resolved_embedding_service = EmbeddingService(
            model_name=str(getattr(resolved_settings, "embedding_model", "") or "")
            or "all-MiniLM-L6-v2"
        )

    pipeline = ACWMPipeline(
        resolved_settings,
        embedding_service=resolved_embedding_service,
        provider=provider,
    )
    pipeline.initialize_retrieval(chunk_list)

    active_provider = getattr(pipeline, "provider", None)
    is_mock = _provider_is_mock(active_provider)
    lookup = _build_lookup(chunk_list)

    baselines: Dict[str, Any] = {}
    for method in resolved_methods:
        baselines[method] = get_baseline(
            method, resolved_settings, pipeline, provider=provider
        )

    reference = (
        "full_context"
        if "full_context" in resolved_methods
        else ("fixed_topk" if "fixed_topk" in resolved_methods else None)
    )

    per_query: List[Dict[str, Any]] = []
    records_by_method: Dict[str, List[Dict[str, Any]]] = {
        method: [] for method in resolved_methods
    }

    for sample in sample_list:
        relevant_ids = relevant_chunk_ids(sample.evidence_texts, chunk_list)
        sample_records: Dict[str, Dict[str, Any]] = {}

        for method in resolved_methods:
            result = baselines[method].run(
                query=sample.query,
                chunks_lookup=lookup,
                skip_generation=False,
            )

            metadata = dict(getattr(result, "metadata", None) or {})
            # Conservative default: a baseline that fails to declare its
            # embedding backend must never be reported as "real embeddings".
            metadata.setdefault("embedding_fallback", True)
            metadata.setdefault("is_mock", is_mock)
            metadata.setdefault("provider", _provider_name(active_provider))
            metadata.setdefault("latency_ms", float(getattr(result, "latency_ms", 0.0)))

            record: Dict[str, Any] = {
                "query": sample.query,
                "sample_id": sample.sample_id,
                "method": method,
                "context_tokens": float(getattr(result, "context_tokens", 0) or 0),
                "latency_ms": float(getattr(result, "latency_ms", 0.0) or 0.0),
                "recall_at_5": recall_at_5(
                    list(getattr(result, "retrieved_ids", []) or []), relevant_ids
                ),
                "evidence_coverage": evidence_coverage(
                    str(getattr(result, "context_text", "") or ""),
                    sample.evidence_texts,
                ),
                "answer_relevance": None,
                "faithfulness": None,
                "retrieved_ids": [
                    str(cid) for cid in (getattr(result, "retrieved_ids", []) or [])
                ],
                "passage_ids": [
                    str(cid) for cid in (getattr(result, "passage_ids", []) or [])
                ],
                "answer": _answer_text(getattr(result, "answer", None)),
                "unavailable_metrics": [],
            }

            if not is_mock:
                context_text = str(getattr(result, "context_text", "") or "")
                answer = getattr(result, "answer", None)
                record["answer_relevance"] = judge_answer_relevance(
                    active_provider, sample.query, answer, context_text
                )
                record["faithfulness"] = judge_faithfulness(
                    active_provider, sample.query, answer, context_text
                )

            sample_records[method] = record

        # Per-query token reduction against the reference method (guarded: the
        # ratio is only defined when the reference actually spent tokens).
        reference_tokens = (
            float(sample_records[reference]["context_tokens"])
            if reference is not None
            else 0.0
        )
        for method in resolved_methods:
            record = sample_records[method]
            if reference is None or reference_tokens <= 0.0:
                record["token_reduction_pct"] = None
            else:
                record["token_reduction_pct"] = token_reduction_pct(
                    reference_tokens, record["context_tokens"]
                )
            record["unavailable_metrics"] = _unavailable_for(record)

            # Sanitise floats so the artifacts round-trip as strict JSON.
            for key, value in list(record.items()):
                if key in (
                    "context_tokens",
                    "latency_ms",
                    "recall_at_5",
                    "evidence_coverage",
                    "answer_relevance",
                    "faithfulness",
                    "token_reduction_pct",
                ):
                    record[key] = _check_no_nan(value)
            per_query.append(record)
            records_by_method[method].append(record)

    results: Dict[str, Dict[str, Any]] = {}
    for method in resolved_methods:
        results[method] = build_method_metrics(method, records_by_method[method])

    # Token reduction is only defined relative to a reference method.
    for method in resolved_methods:
        row = results[method]
        if method == reference and row.get("context_tokens"):
            row["token_reduction_pct"] = 0.0
            row["unavailable_metrics"] = [
                key for key in row["unavailable_metrics"] if key != "token_reduction_pct"
            ]
        elif row.get("token_reduction_pct") is None and "token_reduction_pct" not in row[
            "unavailable_metrics"
        ]:
            row["unavailable_metrics"].append("token_reduction_pct")

    comparison: Dict[str, Any] = {
        "reference_method": reference,
        "note": "measured, not paper-reported",
        "methods": list(resolved_methods),
        "acwm_token_reduction_vs": {},
    }
    acwm_row = results.get("acwm")
    if acwm_row is not None:
        acwm_tokens = float(acwm_row.get("context_tokens") or 0.0)
        for method in resolved_methods:
            if method == "acwm":
                continue
            base_tokens = float(results[method].get("context_tokens") or 0.0)
            if acwm_tokens > 0.0 and base_tokens > 0.0:
                comparison["acwm_token_reduction_vs"][method] = token_reduction_pct(
                    base_tokens, acwm_tokens
                )
    comparison["acwm_context_tokens"] = (
        float(acwm_row.get("context_tokens") or 0.0) if acwm_row else None
    )

    metadata = build_run_metadata(
        resolved_settings,
        active_provider,
        resolved_embedding_service,
        chunk_list,
        resolved_methods,
        seed,
        len(sample_list),
    )

    run = BenchmarkRun(
        results=results,
        num_queries=len(sample_list),
        metadata=metadata,
        per_query=per_query,
        comparison=comparison,
        artifact_paths={},
    )

    if output_dir is not None:
        # ``write_artifacts`` returns the paths; the JSON artifact is written
        # before this assignment, so it records ``artifact_paths: {}``. The
        # returned ``BenchmarkRun.artifact_paths`` carries the real paths.
        run.artifact_paths = write_artifacts(run, output_dir)

    return run
