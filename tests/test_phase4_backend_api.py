"""Phase 4 — ACWM FastAPI endpoint tests.

All tests are offline: ``LLM_PROVIDER=mock`` and the ``backend_env`` fixture
points ``DOCUMENTS_PATH`` / ``PROCESSED_PATH`` / ``VECTOR_STORE_PATH`` /
``EXPERIMENTS_PATH`` at ``tmp_path`` before the settings cache and
``app.backend.main._state`` are cleared. ``repo_data_guard`` fails any test
that writes into the repository ``data/`` tree.

Covered surface: ``/health``, ``/documents/upload`` (allowlist, size cap,
empty file, SHA-256 duplicates, filename sanitisation, generic errors),
``/documents`` listing, chunk inspection, deletion, index rebuilding,
``/query`` (empty corpus, both ``skip_generation`` modes, index caching),
``/settings`` (shape, validation, atomicity, doc-manager cache drop) and the
Phase-6 ``/benchmark`` endpoint (actionable 400 without a corpus, measured
results from the built-in fixture, ``paper_reported`` always empty).

Strict Python 3.9.6: ``from __future__ import annotations``; no PEP 604 unions
and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import app.backend.main as backend_main
from app.utils.config import get_settings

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


# ── Helpers ─────────────────────────────────────────────────────────
def _reload_backend_state() -> None:
    """Clear cached settings + backend state after an env change."""
    get_settings.cache_clear()
    backend_main._state.clear()


def _upload(client, name, payload, content_type="text/plain"):
    """POST one file to ``/documents/upload``."""
    if isinstance(payload, str):
        payload = payload.encode("utf-8")
    return client.post(
        "/documents/upload",
        files=[("files", (name, payload, content_type))],
    )


def _upload_text(client, name, text):
    content_type = "text/markdown" if name.lower().endswith(".md") else "text/plain"
    return _upload(client, name, text, content_type)


def _builds() -> int:
    return int(backend_main._state.get("index_builds", 0))


def _reuses() -> int:
    return int(backend_main._state.get("index_reuses", 0))


# ── 1. Health ───────────────────────────────────────────────────────
def test_health_reports_embedding_fallback_state(api_client):
    response = api_client.get("/health")
    assert response.status_code == 200
    body = response.json()

    expected_keys = {
        "status",
        "version",
        "llm_provider",
        "llm_model",
        "llm_available",
        "documents_indexed",
        "total_chunks",
        "embedding_model",
        "vector_store",
        "vector_store_index",
        "vector_store_metric",
        "embedding_fallback",
        # Phase 7 telemetry fields.
        "embedding_dim",
        "total_indexed_tokens",
        "avg_chunk_tokens",
        "index_size_mb",
        "pipeline_runs",
        "avg_retrieval_latency_ms",
        "compression_trigger_rate",
        "mean_budget_utilization",
    }
    assert set(body) == expected_keys
    assert body["status"] == "healthy"
    assert body["llm_provider"] == "mock"
    assert body["llm_model"] == "deterministic-mock"
    assert body["vector_store_index"] == "IndexFlatIP"
    assert body["vector_store_metric"] == "cosine"
    assert body["documents_indexed"] == 0
    assert body["total_chunks"] == 0
    assert isinstance(body["embedding_fallback"], bool)

    # The cached /health probe and the pipeline's live service agree.
    assert body["embedding_fallback"] is backend_main._state["embedding_fallback"]
    pipeline = backend_main._get_pipeline()
    assert body["embedding_fallback"] == pipeline.embedding_service.is_fallback


def test_health_and_settings_never_expose_provider_secret(api_client, monkeypatch):
    secret = "sk-test-supersecret"

    with monkeypatch.context() as scoped:
        scoped.setenv("OPENAI_API_KEY", secret)
        scoped.setenv("LLM_PROVIDER", "openai")
        _reload_backend_state()

        health = api_client.get("/health")
        settings = api_client.get("/settings")

        assert health.status_code == 200
        assert settings.status_code == 200
        # Prove the openai branch was actually exercised.
        assert health.json()["llm_provider"] == "openai"
        assert health.json()["llm_available"] is True
        assert settings.json()["llm_provider"] == "openai"
        assert settings.json()["llm_available"] is True

        for response in (health, settings):
            assert secret not in response.text
            assert "api_key" not in response.text.lower()

    # mock is restored for the remainder of the suite.
    _reload_backend_state()
    assert get_settings().llm_provider == "mock"


# ── 2. Uploads ──────────────────────────────────────────────────────
def test_upload_txt_and_md_are_indexed(api_client):
    txt = _upload_text(api_client, "paper.txt", DOC_ONE)
    md = _upload_text(api_client, "notes.md", DOC_TWO)

    assert txt.status_code == 200
    assert md.status_code == 200

    txt_entry = txt.json()[0]
    md_entry = md.json()[0]
    for entry in (txt_entry, md_entry):
        assert entry["doc_id"]
        assert entry["num_pages"] >= 1
        assert entry["num_chunks"] >= 1
        assert "Successfully indexed" in entry["message"]

    assert txt_entry["filename"] == "paper.txt"
    assert md_entry["filename"] == "notes.md"
    assert txt_entry["doc_id"] != md_entry["doc_id"]


def test_upload_duplicate_same_name_same_bytes(api_client):
    payload = b"duplicate payload alpha beta gamma delta"
    first = _upload(api_client, "dup.txt", payload)
    second = _upload(api_client, "dup.txt", payload)

    assert first.status_code == 200
    assert first.json()[0]["doc_id"]
    assert second.status_code == 200

    entry = second.json()[0]
    assert entry["doc_id"] == ""
    assert entry["num_chunks"] == 0
    assert "Duplicate" in entry["message"]

    listing = api_client.get("/documents").json()
    assert listing["total_documents"] == 1


def test_upload_duplicate_different_name_same_bytes_is_hash_based(api_client):
    payload = b"same bytes different filename"
    first = _upload(api_client, "original.txt", payload)
    second = _upload(api_client, "renamed-copy.txt", payload)

    assert first.status_code == 200
    assert first.json()[0]["doc_id"]
    assert second.status_code == 200

    entry = second.json()[0]
    assert entry["doc_id"] == ""
    assert "Duplicate" in entry["message"]
    assert entry["filename"] == "renamed-copy.txt"
    assert api_client.get("/documents").json()["total_documents"] == 1


def test_upload_unsupported_extension_rejected(api_client, tmp_path):
    response = _upload(api_client, "malware.exe", b"MZ binary", "application/octet-stream")

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "Unsupported file type" in detail
    assert ".exe" in detail
    # Generic text: no stack trace, no server paths.
    assert "Traceback" not in response.text
    assert str(tmp_path) not in detail
    assert api_client.get("/documents").json()["total_documents"] == 0


def test_upload_oversize_rejected(api_client, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "1")
    _reload_backend_state()

    oversize = b"a" * (1024 * 1024 + 16)
    response = _upload(api_client, "big.txt", oversize)

    assert response.status_code == 413
    detail = response.json()["detail"]
    assert "exceeds" in detail
    assert "1 MB" in detail
    assert api_client.get("/documents").json()["total_documents"] == 0


def test_upload_empty_file_rejected(api_client):
    response = _upload(api_client, "empty.txt", b"")

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()
    assert api_client.get("/documents").json()["total_documents"] == 0


def test_upload_traversal_filename_is_sanitised_and_confined(api_client, backend_env, tmp_path):
    response = _upload(api_client, "../../etc/passwd.txt", b"root:x:0:0:traversal\n")

    assert response.status_code == 200
    entry = response.json()[0]
    assert entry["filename"] == "passwd.txt"
    assert entry["doc_id"]

    docs_dir = backend_env["DOCUMENTS_PATH"]
    assert (docs_dir / "passwd.txt").is_file()
    assert not (tmp_path / "etc").exists()
    assert not (tmp_path.parent / "etc" / "passwd.txt").exists()
    # Everything written stays inside the pytest tmp tree.
    written = [p for p in docs_dir.iterdir() if p.is_file()]
    assert written
    assert all(tmp_path in p.parents for p in written)


def test_upload_unreadable_document_returns_generic_error(api_client, tmp_path):
    # A corrupt .docx passes extension validation but fails extraction.
    response = _upload(
        api_client,
        "broken.docx",
        b"this is not an office open xml package",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    assert response.status_code == 200
    entry = response.json()[0]
    assert entry["doc_id"] == ""
    assert entry["num_chunks"] == 0
    assert "could not be indexed" in entry["message"]
    # No stack trace, no absolute paths, no exception class names.
    assert "Traceback" not in response.text
    assert "PackageNotFoundError" not in response.text
    assert str(tmp_path) not in response.text


# ── 3. Documents ────────────────────────────────────────────────────
def test_documents_list_and_chunk_inspection(api_client):
    first = _upload_text(api_client, "paper.txt", DOC_ONE).json()[0]
    second = _upload_text(api_client, "notes.md", DOC_TWO).json()[0]

    listing = api_client.get("/documents")
    assert listing.status_code == 200
    body = listing.json()
    assert body["total_documents"] == 2
    assert body["total_chunks"] == first["num_chunks"] + second["num_chunks"]
    filenames = sorted(doc["filename"] for doc in body["documents"])
    assert filenames == ["notes.md", "paper.txt"]
    assert {doc["doc_id"] for doc in body["documents"]} == {
        first["doc_id"],
        second["doc_id"],
    }

    chunks = api_client.get("/documents/{doc_id}/chunks".format(doc_id=first["doc_id"]))
    assert chunks.status_code == 200
    payload = chunks.json()
    assert payload["doc_id"] == first["doc_id"]
    assert payload["filename"] == "paper.txt"
    assert payload["num_chunks"] == first["num_chunks"] == len(payload["chunks"])
    assert [chunk["position"] for chunk in payload["chunks"]] == list(
        range(len(payload["chunks"]))
    )
    combined = " ".join(chunk["text"] for chunk in payload["chunks"])
    assert "QASPER" in combined
    for chunk in payload["chunks"]:
        assert chunk["doc_id"] == first["doc_id"]
        assert chunk["doc_filename"] == "paper.txt"
        assert chunk["text"].strip()
        assert chunk["token_count"] > 0


def test_chunks_unknown_document_returns_404(api_client):
    response = api_client.get("/documents/does-not-exist/chunks")
    assert response.status_code == 404
    assert "Unknown document id" in response.json()["detail"]


def test_delete_document_removes_chunks_and_raw_file(api_client, backend_env):
    entry = _upload_text(api_client, "deletable.txt", DOC_ONE).json()[0]
    doc_id = entry["doc_id"]
    raw_path = Path(backend_env["DOCUMENTS_PATH"]) / entry["filename"]
    assert raw_path.is_file()

    response = api_client.delete("/documents/{doc_id}".format(doc_id=doc_id))
    assert response.status_code == 200
    assert response.json()["doc_id"] == doc_id
    assert doc_id in response.json()["message"]

    assert not raw_path.exists()
    assert api_client.get("/documents").json()["total_documents"] == 0
    assert (
        api_client.get("/documents/{doc_id}/chunks".format(doc_id=doc_id)).status_code
        == 404
    )
    assert api_client.delete("/documents/{doc_id}".format(doc_id=doc_id)).status_code == 404


def test_rebuild_index_response_shape(api_client):
    first = _upload_text(api_client, "paper.txt", DOC_ONE).json()[0]
    second = _upload_text(api_client, "notes.md", DOC_TWO).json()[0]

    response = api_client.post("/documents/rebuild-index")
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"message", "documents_indexed", "total_chunks"}
    assert body["message"]
    assert body["documents_indexed"] == 2
    assert body["total_chunks"] == first["num_chunks"] + second["num_chunks"]


# ── 4. Query + index caching ────────────────────────────────────────
def test_query_with_empty_corpus_returns_400(api_client):
    response = api_client.post("/query", json={"query": QUERY})
    assert response.status_code == 400
    assert "No documents indexed" in response.json()["detail"]


def test_query_both_skip_generation_modes(api_client):
    _upload_text(api_client, "paper.txt", DOC_ONE)

    without_answer = api_client.post(
        "/query", json={"query": QUERY, "skip_generation": True}
    )
    assert without_answer.status_code == 200
    body = without_answer.json()
    assert body["answer"] is None
    assert body["is_mock"] is False
    assert body["metadata"]["skip_generation"] is True
    assert body["metadata"]["generated"] is False
    assert body["context_tokens"] > 0
    assert body["context_text"].strip()
    assert body["candidates"]
    assert body["selected_passages"]
    assert body["query_analysis"]["query_type"]
    assert body["budget_estimate"]["budget_tokens"] >= 1

    with_answer = api_client.post("/query", json={"query": QUERY})
    assert with_answer.status_code == 200
    generated = with_answer.json()
    assert isinstance(generated["answer"], str)
    assert generated["answer"].strip()
    assert generated["is_mock"] is True
    assert generated["metadata"]["generated"] is True


def test_query_reuses_index_and_rebuilds_once_on_corpus_change(api_client, monkeypatch):
    pipeline = backend_main._get_pipeline()
    calls = {"count": 0}
    original_initialize = pipeline.initialize_retrieval

    def spy(chunks):
        calls["count"] += 1
        return original_initialize(chunks)

    monkeypatch.setattr(pipeline, "initialize_retrieval", spy, raising=True)

    first = _upload_text(api_client, "paper.txt", DOC_ONE)
    assert first.status_code == 200
    builds_after_upload = _builds()
    assert builds_after_upload == 1
    assert calls["count"] == 1

    reuses_before = _reuses()
    for _ in range(2):
        response = api_client.post(
            "/query", json={"query": QUERY, "skip_generation": True}
        )
        assert response.status_code == 200

    # Two consecutive queries on an unchanged corpus: zero extra builds.
    assert _builds() == builds_after_upload
    assert calls["count"] == 1
    assert _reuses() == reuses_before + 2
    assert backend_main._state["index_fingerprint"]

    # A second document changes the corpus fingerprint: exactly one rebuild
    # across the upload and the following query (the query itself re-uses it).
    second = _upload_text(api_client, "notes.md", DOC_TWO)
    assert second.status_code == 200
    assert _builds() == builds_after_upload + 1
    assert calls["count"] == 2

    response = api_client.post("/query", json={"query": QUERY, "skip_generation": True})
    assert response.status_code == 200
    assert _builds() == builds_after_upload + 1
    assert calls["count"] == 2


def test_rebuild_index_endpoint_forces_rebuild(api_client):
    _upload_text(api_client, "paper.txt", DOC_ONE)

    builds_before = _builds()
    fingerprint_before = backend_main._state["index_fingerprint"]
    assert builds_before == 1

    response = api_client.post("/documents/rebuild-index")
    assert response.status_code == 200

    # Forced rebuild even though the corpus did not change.
    assert _builds() == builds_before + 1
    assert backend_main._state["index_fingerprint"] == fingerprint_before


# ── 5. Settings ─────────────────────────────────────────────────────
_SETTINGS_FIELDS = {
    "embedding_model",
    "llm_provider",
    "candidate_pool_size",
    "chunk_size",
    "chunk_overlap",
    "budget_min",
    "budget_max",
    "alpha",
    "beta",
    "gamma",
    "mmr_lambda",
    "llm_available",
    "vector_store_type",
}


def test_settings_get_shape_matches_defaults(api_client):
    response = api_client.get("/settings")
    assert response.status_code == 200
    body = response.json()

    assert set(body) == _SETTINGS_FIELDS
    assert body["llm_provider"] == "mock"
    assert body["vector_store_type"] == "faiss"
    assert body["embedding_model"] == "all-MiniLM-L6-v2"
    assert body["chunk_size"] == 512
    assert body["chunk_overlap"] == 64
    assert body["budget_min"] == 256
    assert body["budget_max"] == 2048
    assert body["candidate_pool_size"] == 20
    assert body["alpha"] + body["beta"] + body["gamma"] == pytest.approx(1.0)
    assert isinstance(body["llm_available"], bool)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"alpha": 0.9}, id="weights-do-not-sum-to-one"),
        pytest.param({"alpha": 1.5, "beta": -0.5, "gamma": 0.0}, id="weight-out-of-range"),
        pytest.param({"mmr_lambda": 1.5}, id="mmr-lambda-out-of-range"),
        pytest.param({"budget_max_tokens": 100}, id="budget-max-below-min"),
        pytest.param({"chunk_size": 64, "chunk_overlap": 64}, id="overlap-equals-chunk-size"),
        pytest.param({"llm_provider": "not-a-provider"}, id="unknown-llm-provider"),
    ],
)
def test_settings_rejections_leave_settings_unchanged(api_client, payload):
    before = api_client.get("/settings").json()
    config_before = backend_main._get_config().model_dump()

    response = api_client.put("/settings", json=payload)
    assert response.status_code == 422
    assert "detail" in response.json()

    assert api_client.get("/settings").json() == before
    # The live config object must not have been partially mutated either.
    assert backend_main._get_config().model_dump() == config_before


def test_settings_valid_update_is_applied(api_client):
    before = api_client.get("/settings").json()

    payload = {"alpha": 0.4, "beta": 0.4, "gamma": 0.2, "mmr_lambda": 0.3}
    response = api_client.put("/settings", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["message"]
    assert body["updated"] == payload

    after = api_client.get("/settings").json()
    assert after["alpha"] == pytest.approx(0.4)
    assert after["beta"] == pytest.approx(0.4)
    assert after["gamma"] == pytest.approx(0.2)
    assert after["mmr_lambda"] == pytest.approx(0.3)
    # Untouched fields are preserved.
    assert after["chunk_size"] == before["chunk_size"]
    assert after["budget_min"] == before["budget_min"]
    assert after["llm_provider"] == before["llm_provider"]


def test_settings_chunking_change_drops_doc_manager_cache(api_client):
    api_client.get("/documents")
    assert "doc_manager" in backend_main._state

    response = api_client.put("/settings", json={"chunk_size": 300, "chunk_overlap": 30})
    assert response.status_code == 200
    assert "doc_manager" not in backend_main._state

    assert api_client.get("/settings").json()["chunk_size"] == 300
    manager = backend_main._get_doc_manager()
    assert manager._chunker.chunk_size == 300
    assert manager._chunker.chunk_overlap == 30


# ── 6. Benchmark placeholder ────────────────────────────────────────
def test_benchmark_measures_live_metrics_and_never_echoes_paper_values(api_client):
    """Phase 6 replaced the 501 placeholder with a real, measured benchmark."""
    # No indexed documents and no fixture request: an actionable 400, not a 501.
    refused = api_client.post(
        "/benchmark", json={"methods": ["acwm"], "num_samples": 3}
    )
    assert refused.status_code == 400
    refusal = refused.json()
    assert set(refusal) == {"detail"}
    assert "No documents indexed" in refusal["detail"]
    assert "fixture" in refusal["detail"].lower()

    # The built-in fixture needs no upload and returns genuinely measured rows.
    response = api_client.post(
        "/benchmark",
        json={
            "methods": ["acwm", "full_context"],
            "num_samples": 3,
            "use_builtin_fixture": True,
        },
    )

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
    assert body["paper_reported"] == {}
    assert set(body["results"]) == {"acwm", "full_context"}
    assert body["num_queries"] == 3
    assert body["is_mock"] is True
    assert isinstance(body["embedding_fallback"], bool)
    assert body["metadata"]["chunk_size"] == 512
    assert body["metadata"]["chunk_overlap"] == 64
    assert body["metadata"]["source"] == "builtin_fixture"

    for method, row in body["results"].items():
        assert row["method_name"] == method
        # The mock provider is installed, so no LLM-judged metric may be faked.
        assert row["answer_relevance"] is None
        assert row["faithfulness"] is None
        assert "answer_relevance" in row["unavailable_metrics"]
        assert isinstance(row["context_tokens"], (int, float))
        assert isinstance(row["latency_ms"], (int, float))


# ── Isolation ───────────────────────────────────────────────────────
def test_backend_flow_keeps_repository_data_dir_untouched(
    api_client, backend_env, tmp_path, repo_data_guard
):
    before = repo_data_guard()

    upload = _upload_text(api_client, "isolation.txt", DOC_ONE)
    assert upload.status_code == 200
    assert api_client.post("/query", json={"query": QUERY}).status_code == 200

    assert repo_data_guard() == before
    for path in backend_env.values():
        assert str(path).startswith(str(tmp_path))
