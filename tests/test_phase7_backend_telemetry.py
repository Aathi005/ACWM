"""Phase 7 — backend telemetry exposed by ``/health`` and ``/stats``.

All tests are offline (``LLM_PROVIDER=mock``). The shared ``api_client``
fixture redirects every storage path into ``tmp_path`` and ``repo_data_guard``
fails any test that writes into the repository ``data/`` tree.

Covered contract:

* cold start — neutral pipeline telemetry, zero corpus telemetry, configured
  embedding dimension label;
* corpus/index telemetry after upload — token totals, average chunk size and
  the flat-index footprint match the live corpus and store;
* pipeline telemetry after ACWM queries — run count, retrieval latency,
  compression-trigger rate and budget utilization are the measured values;
* baseline exclusion — baselines never touch ACWM telemetry;
* ``/stats`` — same shared fields as ``/health``, plus the corpus counts.

Strict Python 3.9.6: ``from __future__ import annotations``; no PEP 604 unions
and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

import pytest

import app.backend.main as backend_main

pytestmark = pytest.mark.usefixtures("repo_data_guard")

QUERY = "What dataset was used for the evaluation?"

DOC_ONE = (
    "The ACWM framework reduces token usage by adapting the context budget to each query.\n"
    "The evaluation dataset used for this study was QASPER.\n"
    "Documents are chunked into five hundred twelve token windows with sixty four token overlap.\n"
    "Hybrid relevance ranking combines semantic similarity lexical overlap and informativeness.\n"
    "Diversity aware selection applies maximal marginal relevance with a lambda of zero point five.\n"
    "Conditional extractive compression runs only when the selected context exceeds the budget.\n"
    "The retained passages are reordered into document order before the answer is generated.\n"
    "Token reduction is reported relative to the fixed top k retrieval baseline.\n"
)

DOC_TWO = (
    "# Secondary notes\n\n"
    "The vector store defaults to FAISS with a persisted index directory.\n"
    "Embedding fallback vectors are deterministic hash embeddings and are not semantically meaningful.\n"
    "All automated tests run with the mock language model provider.\n"
)

#: The eight telemetry fields both endpoints must expose with equal values.
TELEMETRY_FIELDS = {
    "embedding_dim",
    "total_indexed_tokens",
    "avg_chunk_tokens",
    "index_size_mb",
    "pipeline_runs",
    "avg_retrieval_latency_ms",
    "compression_trigger_rate",
    "mean_budget_utilization",
}

#: ``/stats`` = corpus counts + the shared telemetry fields.
STATS_FIELDS = {"documents_indexed", "total_chunks"} | TELEMETRY_FIELDS


def _upload_text(client, name, text):
    content_type = "text/markdown" if name.lower().endswith(".md") else "text/plain"
    return client.post(
        "/documents/upload",
        files=[("files", (name, text.encode("utf-8"), content_type))],
    )


def _document_chunks(client, doc_id):
    response = client.get("/documents/{0}/chunks".format(doc_id))
    assert response.status_code == 200
    return response.json()["chunks"]


# ── 1. Cold start ───────────────────────────────────────────────────
def test_cold_start_health_and_stats_are_neutral(api_client):
    health = api_client.get("/health")
    stats = api_client.get("/stats")

    assert health.status_code == 200
    assert stats.status_code == 200
    health_body = health.json()
    stats_body = stats.json()

    assert TELEMETRY_FIELDS <= set(health_body)
    assert set(stats_body) == STATS_FIELDS

    for body in (health_body, stats_body):
        assert body["pipeline_runs"] == 0
        assert body["avg_retrieval_latency_ms"] is None
        assert body["compression_trigger_rate"] is None
        assert body["mean_budget_utilization"] is None
        assert body["total_indexed_tokens"] == 0
        assert body["avg_chunk_tokens"] == 0.0
        assert body["index_size_mb"] == 0.0
        # Empty corpus still reports the configured dimension.
        assert body["embedding_dim"] == "384-dim (FP32)"

    assert stats_body["documents_indexed"] == 0
    assert stats_body["total_chunks"] == 0
    # A read-only cold start never fabricates an index.
    assert "pipeline" not in backend_main._state


# ── 2. Corpus / index telemetry after upload ────────────────────────
def test_stats_reports_corpus_and_index_telemetry_after_upload(api_client):
    first = _upload_text(api_client, "paper.txt", DOC_ONE).json()[0]
    second = _upload_text(api_client, "notes.md", DOC_TWO).json()[0]
    assert first["num_chunks"] > 0
    assert second["num_chunks"] > 0

    health_body = api_client.get("/health").json()
    stats_body = api_client.get("/stats").json()

    # Every shared field agrees between the two endpoints.
    for field in TELEMETRY_FIELDS:
        assert stats_body[field] == health_body[field]
    assert stats_body["documents_indexed"] == health_body["documents_indexed"] == 2
    expected_chunks = first["num_chunks"] + second["num_chunks"]
    assert stats_body["total_chunks"] == health_body["total_chunks"] == expected_chunks

    # Token totals are the published chunk metadata, nothing else.
    expected_tokens = 0
    for doc_id in (first["doc_id"], second["doc_id"]):
        for chunk in _document_chunks(api_client, doc_id):
            assert chunk["token_count"] > 0
            expected_tokens += chunk["token_count"]
    assert stats_body["total_indexed_tokens"] == expected_tokens
    assert stats_body["avg_chunk_tokens"] == pytest.approx(
        float(expected_tokens) / float(expected_chunks)
    )

    # The footprint is the live flat index: ntotal * dim * 4 bytes.
    store = backend_main._state["pipeline"].vector_retriever.store
    assert store.index_size == expected_chunks
    expected_mb = store.index_size * store.dimension * 4 / (1024 * 1024)
    assert stats_body["index_size_mb"] == pytest.approx(expected_mb)
    assert stats_body["index_size_mb"] > 0
    assert stats_body["embedding_dim"] == "{0}-dim (FP32)".format(store.dimension)


# ── 3. Pipeline telemetry after ACWM queries ────────────────────────
def test_acwm_queries_update_pipeline_telemetry(api_client):
    _upload_text(api_client, "paper.txt", DOC_ONE)

    cold = api_client.get("/stats").json()
    assert cold["pipeline_runs"] == 0
    assert cold["avg_retrieval_latency_ms"] is None

    first = api_client.post("/query", json={"query": QUERY, "skip_generation": True})
    assert first.status_code == 200, first.text
    first_body = first.json()

    after_first = api_client.get("/stats").json()
    assert after_first["pipeline_runs"] == 1
    assert after_first["avg_retrieval_latency_ms"] is not None
    assert after_first["avg_retrieval_latency_ms"] >= 0.0
    assert after_first["avg_retrieval_latency_ms"] == pytest.approx(
        first_body["timing"]["over_provisioned_retrieval"]
    )

    expected_rate = 100.0 if first_body["metadata"]["over_budget"] else 0.0
    assert after_first["compression_trigger_rate"] == pytest.approx(expected_rate)
    assert 0.0 <= after_first["compression_trigger_rate"] <= 100.0

    expected_utilization = (
        float(first_body["context_tokens"])
        / float(first_body["budget_estimate"]["budget_tokens"])
        * 100.0
    )
    assert after_first["mean_budget_utilization"] == pytest.approx(expected_utilization)
    assert after_first["mean_budget_utilization"] >= 0.0

    second = api_client.post("/query", json={"query": QUERY})
    assert second.status_code == 200, second.text
    after_second = api_client.get("/health").json()
    assert after_second["pipeline_runs"] == 2
    # Averages stay honest numbers in their documented ranges.
    assert after_second["avg_retrieval_latency_ms"] >= 0.0
    assert 0.0 <= after_second["compression_trigger_rate"] <= 100.0
    assert after_second["mean_budget_utilization"] >= 0.0


def test_telemetry_restarts_cold_when_backend_state_is_cleared(api_client):
    _upload_text(api_client, "paper.txt", DOC_ONE)
    assert api_client.post(
        "/query", json={"query": QUERY, "skip_generation": True}
    ).status_code == 200
    assert api_client.get("/stats").json()["pipeline_runs"] == 1

    backend_main._state.clear()

    cold = api_client.get("/stats").json()
    assert cold["pipeline_runs"] == 0
    assert cold["avg_retrieval_latency_ms"] is None
    assert cold["compression_trigger_rate"] is None
    assert cold["mean_budget_utilization"] is None
    # The corpus is persisted, but no index exists until the next build.
    assert cold["documents_indexed"] == 1
    assert cold["total_indexed_tokens"] > 0
    assert cold["index_size_mb"] == 0.0


# ── 4. Baseline exclusion ───────────────────────────────────────────
def test_baseline_queries_do_not_increment_acwm_telemetry(api_client):
    _upload_text(api_client, "paper.txt", DOC_ONE)

    baseline = api_client.post(
        "/query", json={"query": QUERY, "method": "fixed_topk"}
    )
    assert baseline.status_code == 200, baseline.text
    assert baseline.json()["method"] == "fixed_topk"

    after_baseline = api_client.get("/stats").json()
    assert after_baseline["pipeline_runs"] == 0
    assert after_baseline["avg_retrieval_latency_ms"] is None
    assert after_baseline["compression_trigger_rate"] is None
    assert after_baseline["mean_budget_utilization"] is None

    acwm = api_client.post("/query", json={"query": QUERY, "skip_generation": True})
    assert acwm.status_code == 200, acwm.text

    after_acwm = api_client.get("/stats").json()
    assert after_acwm["pipeline_runs"] == 1
    assert after_acwm["avg_retrieval_latency_ms"] is not None


# ── 5. /stats consistency ───────────────────────────────────────────
def test_stats_matches_health_on_shared_fields(api_client):
    _upload_text(api_client, "paper.txt", DOC_ONE)
    _upload_text(api_client, "notes.md", DOC_TWO)
    api_client.post("/query", json={"query": QUERY, "skip_generation": True})

    health_body = api_client.get("/health").json()
    stats_body = api_client.get("/stats").json()

    assert set(stats_body) == STATS_FIELDS
    for field in TELEMETRY_FIELDS:
        assert stats_body[field] == health_body[field]
    assert stats_body["documents_indexed"] == health_body["documents_indexed"]
    assert stats_body["total_chunks"] == health_body["total_chunks"]
    assert stats_body["pipeline_runs"] == 1
    assert stats_body["total_indexed_tokens"] > 0
    assert stats_body["index_size_mb"] > 0
