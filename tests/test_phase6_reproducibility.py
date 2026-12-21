"""Phase 6 — benchmark harness reproducibility and artifact writing.

The harness is driven on the deterministic builtin fixture inside ``tmp_path``.
It must never write anything unless ``output_dir`` is given, and when it is
given the three artifacts must carry the provenance columns/fields
(``embedding_fallback``, ``is_mock``) so a result can never be detached from its
caveats.

Strict Python 3.9.6: ``from __future__ import annotations``; no PEP 604 unions
and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from app.evaluation.benchmark import BenchmarkRun, run_benchmark
from app.evaluation.qasper import builtin_fixture
from app.evaluation.reproducibility import (
    METRICS_CSV_COLUMNS,
    PER_QUERY_CSV_COLUMNS,
    build_run_metadata,
    new_run_id,
    utc_timestamp,
    write_artifacts,
)
from tests.phase6_fixtures import make_settings, stub_embedding_service

pytestmark = pytest.mark.usefixtures("repo_data_guard")

#: Metadata keys the locked provenance contract requires.
METADATA_KEYS = (
    "run_id",
    "timestamp",
    "llm_provider",
    "is_mock",
    "embedding_model",
    "embedding_fallback",
    "chunk_size",
    "chunk_overlap",
    "seed",
    "methods",
    "corpus_chunk_count",
    "num_queries",
)

#: Fields that legitimately differ between two runs of the same work.
VOLATILE = ("run_id", "timestamp", "latency_ms")


def _run(
    tmp_path: Path,
    output_dir: Any = None,
    seed: int = 42,
    methods: Any = None,
    num_samples: int = 2,
) -> BenchmarkRun:
    samples, chunks = builtin_fixture()
    return run_benchmark(
        samples[:num_samples],
        chunks,
        methods=methods,
        settings=make_settings(tmp_path),
        output_dir=output_dir,
        seed=seed,
        embedding_service=stub_embedding_service(),
    )


def _without_latency(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {key: value for key, value in row.items() if key not in ("latency_ms",)}
        for row in rows
    ]


# ── No output_dir -> no artifacts ──────────────────────────────────
def test_run_without_output_dir_writes_nothing(tmp_path):
    output_root = tmp_path / "output"
    output_root.mkdir()

    run = _run(tmp_path, output_dir=None)

    assert isinstance(run, BenchmarkRun)
    assert run.artifact_paths == {}
    assert run.num_queries == 2
    assert set(run.results) == {
        "acwm",
        "fixed_topk",
        "full_context",
        "reranked",
        "fixed_compression",
    }
    # Nothing was created anywhere in the tmp tree (settings paths included).
    assert list(tmp_path.iterdir()) == [output_root]
    assert list(output_root.iterdir()) == []


def test_run_rejects_empty_inputs_and_unknown_methods(tmp_path):
    samples, chunks = builtin_fixture()
    settings = make_settings(tmp_path)
    service = stub_embedding_service()

    with pytest.raises(ValueError):
        run_benchmark([], chunks, settings=settings, embedding_service=service)
    with pytest.raises(ValueError):
        run_benchmark(samples[:1], [], settings=settings, embedding_service=service)
    with pytest.raises(ValueError) as excinfo:
        run_benchmark(
            samples[:1],
            chunks,
            methods=["nope"],
            settings=settings,
            embedding_service=service,
        )
    assert "Unknown method" in str(excinfo.value)
    with pytest.raises(ValueError):
        run_benchmark(
            samples[:1],
            chunks,
            methods=[],
            settings=settings,
            embedding_service=service,
        )


# ── output_dir -> exactly three artifacts with provenance ──────────
def test_write_artifacts_produces_three_parsable_files(tmp_path):
    output_dir = tmp_path / "run"
    settings = make_settings(tmp_path)

    run = _run(tmp_path, output_dir=output_dir)

    assert set(run.artifact_paths) == {"json", "metrics_csv", "per_query_csv"}
    written = sorted(path for path in output_dir.rglob("*") if path.is_file())
    assert len(written) == 3
    assert {str(path) for path in written} == set(run.artifact_paths.values())

    payload = json.loads(Path(run.artifact_paths["json"]).read_text(encoding="utf-8"))
    assert set(payload) == {
        "results",
        "num_queries",
        "metadata",
        "per_query",
        "comparison",
        "artifact_paths",
    }
    assert set(payload["results"]) == set(run.results)
    assert payload["num_queries"] == run.num_queries == 2

    metadata = payload["metadata"]
    for key in METADATA_KEYS:
        assert key in metadata, key
    assert metadata["run_id"] == run.metadata["run_id"] == payload["metadata"]["run_id"]
    assert metadata["llm_provider"] == "mock"
    assert metadata["is_mock"] is True
    assert metadata["embedding_model"] == settings.embedding_model
    assert metadata["embedding_fallback"] is False  # injected stub encoder
    assert metadata["chunk_size"] == 512
    assert metadata["chunk_overlap"] == 64
    assert metadata["seed"] == 42
    assert metadata["methods"] == list(run.metadata["methods"])
    assert metadata["corpus_chunk_count"] == run.metadata["corpus_chunk_count"]
    assert metadata["corpus_chunk_count"] > 0
    assert metadata["num_queries"] == 2
    assert payload["comparison"]["note"] == "measured, not paper-reported"

    with open(run.artifact_paths["metrics_csv"], "r", encoding="utf-8", newline="") as handle:
        metrics_rows = list(csv.reader(handle))
    with open(
        run.artifact_paths["per_query_csv"], "r", encoding="utf-8", newline=""
    ) as handle:
        per_query_rows = list(csv.reader(handle))

    assert tuple(metrics_rows[0]) == METRICS_CSV_COLUMNS
    assert tuple(per_query_rows[0]) == PER_QUERY_CSV_COLUMNS
    assert len(metrics_rows) == 1 + len(run.results)
    assert len(per_query_rows) == 1 + len(run.per_query)

    for header, rows in ((metrics_rows[0], metrics_rows[1:]), (per_query_rows[0], per_query_rows[1:])):
        fallback_index = header.index("embedding_fallback")
        mock_index = header.index("is_mock")
        for row in rows:
            assert row[fallback_index] in ("true", "false")
            assert row[mock_index] == "true"


def test_write_artifacts_records_the_fallback_flag_honestly(tmp_path):
    output_dir = tmp_path / "run"
    samples, chunks = builtin_fixture()

    # No injected encoder: the offline hash fallback is what actually runs here.
    run = run_benchmark(
        samples[:1],
        chunks,
        methods=["fixed_topk"],
        settings=make_settings(tmp_path),
        output_dir=output_dir,
    )

    flag = run.metadata["embedding_fallback"]
    assert isinstance(flag, bool)

    with open(run.artifact_paths["metrics_csv"], "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    header = rows[0]
    assert rows[1][header.index("embedding_fallback")] == ("true" if flag else "false")


# ── Determinism between two runs ───────────────────────────────────
def test_two_runs_are_identical_except_provenance_and_latency(tmp_path):
    first = _run(tmp_path, seed=7)
    second = _run(tmp_path, seed=99)

    assert first.metadata["seed"] == 7
    assert second.metadata["seed"] == 99

    trimmed_first = {
        key: value for key, value in first.metadata.items() if key not in VOLATILE
    }
    trimmed_second = {
        key: value for key, value in second.metadata.items() if key not in VOLATILE
    }
    # The seed is recorded provenance only: it does not change measured values.
    assert {k: v for k, v in trimmed_first.items() if k != "seed"} == {
        k: v for k, v in trimmed_second.items() if k != "seed"
    }

    assert _without_latency(first.per_query) == _without_latency(second.per_query)
    assert {
        method: _without_latency([row])[0] for method, row in first.results.items()
    } == {method: _without_latency([row])[0] for method, row in second.results.items()}
    assert first.comparison == second.comparison
    assert first.num_queries == second.num_queries


def test_metadata_ids_and_timestamps_are_sortable_strings(tmp_path):
    settings = make_settings(tmp_path)
    samples, chunks = builtin_fixture()

    metadata = build_run_metadata(
        settings, None, None, chunks, ["acwm"], 42, len(samples)
    )

    assert metadata["run_id"].startswith("acwm_")
    assert metadata["run_id"] == new_run_id()
    assert metadata["timestamp"] == utc_timestamp()
    assert metadata["timestamp"].endswith("Z")
    assert metadata["is_mock"] is True  # no provider -> mock
    assert metadata["embedding_fallback"] is False  # no service -> unproven flag
    assert metadata["corpus_chunk_count"] == len(chunks)
    assert metadata["num_queries"] == len(samples)
    assert metadata["methods"] == ["acwm"]
    assert metadata["chunk_size"] == 512
    assert metadata["chunk_overlap"] == 64


def test_write_artifacts_never_writes_outside_output_dir(tmp_path):
    output_dir = tmp_path / "nested" / "run"
    run = _run(tmp_path, output_dir=output_dir, num_samples=1)

    assert write_artifacts(run, output_dir) == run.artifact_paths
    assert all(
        Path(path).resolve().is_relative_to(tmp_path.resolve())
        for path in run.artifact_paths.values()
    )
