"""Phase 6 — ``POST /benchmark`` live API contract.

The endpoint must return genuinely measured metrics, always report
``paper_reported == {}`` and never write artifacts. All storage is redirected
into ``tmp_path`` by ``backend_env``; ``repo_data_guard`` plus an explicit
before/after snapshot of the repository ``experiments/`` tree prove that no
experiment artifact is created by the endpoint.

Strict Python 3.9.6: ``from __future__ import annotations``; no PEP 604 unions
and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Set, Tuple

import pytest

from app.baselines.registry import DEFAULT_METHODS
from app.evaluation.qasper import builtin_fixture

pytestmark = pytest.mark.usefixtures("repo_data_guard")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

DOC_ONE = (
    "The evaluation dataset used for this study was QASPER.\n"
    "Documents are chunked into five hundred twelve token windows.\n"
)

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
    "source",
)

UNAVAILABLE_METRICS = (
    "answer_relevance",
    "faithfulness",
    "evidence_coverage",
    "recall_at_5",
    "token_reduction_pct",
)


def _snapshot(root: Path) -> Set[Tuple[str, int]]:
    """``{(relative path, size)}`` for every file under *root*."""
    if not root.exists():
        return set()
    return {
        (str(path.relative_to(PROJECT_ROOT)), path.stat().st_size)
        for path in root.rglob("*")
        if path.is_file()
    }


def _benchmark(client, payload: Dict[str, Any]):
    return client.post("/benchmark", json=payload)


# ── Builtin fixture: measured results, honest flags ────────────────
def test_benchmark_builtin_fixture_returns_measured_results(api_client):
    samples, chunks = builtin_fixture()

    response = _benchmark(api_client, {"use_builtin_fixture": True})

    assert response.status_code == 200, response.text
    body = response.json()

    assert set(body) == {
        "results",
        "num_queries",
        "paper_reported",
        "comparison",
        "metadata",
        "embedding_fallback",
        "is_mock",
    }
    # No paper figure is ever echoed back as a result.
    assert body["paper_reported"] == {}
    assert set(body["results"]) == set(DEFAULT_METHODS)

    # Both caveats are reported honestly: the flag must match the embedding
    # service that actually runs in this environment, and the LLM is the mock.
    from app.embeddings.embedding_service import EmbeddingService

    assert body["is_mock"] is True
    assert isinstance(body["embedding_fallback"], bool)
    assert body["embedding_fallback"] is EmbeddingService().is_fallback

    metadata = body["metadata"]
    for key in METADATA_KEYS:
        assert key in metadata, key
    assert metadata["chunk_size"] == 512
    assert metadata["chunk_overlap"] == 64
    assert metadata["seed"] == 42
    assert metadata["source"] == "builtin_fixture"
    assert metadata["llm_provider"] == "mock"
    assert metadata["is_mock"] is True
    assert metadata["embedding_fallback"] is body["embedding_fallback"]
    assert metadata["corpus_chunk_count"] == len(chunks)
    assert metadata["methods"] == list(DEFAULT_METHODS)
    assert metadata["num_queries"] == body["num_queries"]

    # The builtin fixture has fewer samples than the default num_samples.
    assert body["num_queries"] == min(10, len(samples))

    assert body["comparison"]["note"] == "measured, not paper-reported"
    assert body["comparison"]["reference_method"] == "full_context"
    assert body["comparison"]["dataset_split"] == "dev"

    for method, row in body["results"].items():
        assert row["method_name"] == method
        assert row["answer_relevance"] is None
        assert row["faithfulness"] is None
        assert "answer_relevance" in row["unavailable_metrics"]
        assert "faithfulness" in row["unavailable_metrics"]
        assert isinstance(row["context_tokens"], (int, float))
        assert row["context_tokens"] >= 0
        assert isinstance(row["latency_ms"], (int, float))
        assert row["latency_ms"] >= 0
        for key in ("evidence_coverage", "recall_at_5", "token_reduction_pct"):
            value = row[key]
            if value is None:
                assert key in row["unavailable_metrics"], (method, key)
                continue
            assert isinstance(value, (int, float)), (method, key)
            if key in ("evidence_coverage", "recall_at_5"):
                assert 0.0 <= float(value) <= 1.0, (method, key, value)
            else:
                # Token reduction is unclamped: a method may also spend more.
                assert float(value) >= -1000.0, (method, key, value)


def test_benchmark_never_writes_repository_artifacts(api_client):
    before_experiments = _snapshot(EXPERIMENTS_DIR)
    before_results = _snapshot(EXPERIMENTS_DIR / "results")

    response = _benchmark(api_client, {"use_builtin_fixture": True, "num_samples": 2})
    assert response.status_code == 200

    assert _snapshot(EXPERIMENTS_DIR) == before_experiments
    assert _snapshot(EXPERIMENTS_DIR / "results") == before_results


# ── Validation ─────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"methods": ["nope"], "use_builtin_fixture": True}, id="unknown-method"),
        pytest.param({"seed": -1, "use_builtin_fixture": True}, id="negative-seed"),
        pytest.param({"num_samples": 0, "use_builtin_fixture": True}, id="zero-samples"),
        pytest.param({"num_samples": 1001, "use_builtin_fixture": True}, id="too-many-samples"),
    ],
)
def test_benchmark_rejects_invalid_requests(api_client, payload):
    response = _benchmark(api_client, payload)

    assert response.status_code == 422, response.text
    assert "detail" in response.json()


def test_benchmark_unknown_method_names_all_five(api_client):
    response = _benchmark(api_client, {"methods": ["nope"], "use_builtin_fixture": True})

    assert response.status_code == 422
    detail = str(response.json()["detail"])
    for method in DEFAULT_METHODS:
        assert method in detail


def test_benchmark_empty_method_list_uses_the_defaults(api_client):
    response = _benchmark(
        api_client, {"methods": [], "use_builtin_fixture": True, "num_samples": 1}
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body["results"]) == set(DEFAULT_METHODS)
    assert body["metadata"]["methods"] == list(DEFAULT_METHODS)


def test_benchmark_single_method_request(api_client):
    response = _benchmark(
        api_client,
        {"methods": [" acwm "], "use_builtin_fixture": True, "num_samples": 1},
    )

    assert response.status_code == 200
    body = response.json()
    assert set(body["results"]) == {"acwm"}
    assert body["metadata"]["methods"] == ["acwm"]
    # With only ACWM there is no reference method, so token reduction is absent.
    assert body["results"]["acwm"]["token_reduction_pct"] is None
    assert "token_reduction_pct" in body["results"]["acwm"]["unavailable_metrics"]
    assert body["comparison"]["reference_method"] is None


def test_benchmark_without_documents_or_fixture_returns_400(api_client):
    response = _benchmark(api_client, {"use_builtin_fixture": False})

    assert response.status_code == 400
    assert response.status_code not in (500, 501)
    detail = response.json()["detail"]
    assert "No documents indexed" in detail
    assert "fixture" in detail.lower()


def test_benchmark_with_documents_but_no_qasper_fixture_returns_400(api_client):
    upload = api_client.post(
        "/documents/upload",
        files=[("files", ("paper.txt", DOC_ONE.encode("utf-8"), "text/plain"))],
    )
    assert upload.status_code == 200

    response = _benchmark(api_client, {"use_builtin_fixture": False})

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "QASPER" in detail
    assert "fixture" in detail.lower()


# ── num_samples truncation ─────────────────────────────────────────
@pytest.mark.parametrize("num_samples", [1, 2])
def test_benchmark_num_samples_truncates_num_queries(api_client, num_samples):
    response = _benchmark(
        api_client,
        {"use_builtin_fixture": True, "num_samples": num_samples, "seed": 7},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["num_queries"] == num_samples
    assert body["metadata"]["num_queries"] == num_samples
    assert body["metadata"]["seed"] == 7
    assert set(body["results"]) == set(DEFAULT_METHODS)
    # Latency/context tokens remain numeric regardless of the sample count.
    for row in body["results"].values():
        assert isinstance(row["context_tokens"], (int, float))
        assert isinstance(row["latency_ms"], (int, float))
