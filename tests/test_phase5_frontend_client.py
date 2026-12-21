"""Phase 5 — ``app.frontend.client`` tests against the real FastAPI app.

Every test is offline and deterministic: ``LLM_PROVIDER=mock``, storage is
redirected into ``tmp_path`` by the shared ``backend_env``/``api_client``
fixtures, and ``repo_data_guard`` fails any test that writes into the
repository ``data/`` tree.  The client is driven through an injected
``httpx`` client (FastAPI ``TestClient`` or ``httpx.MockTransport``), so
requests use relative paths and no port is ever bound.

Strict Python 3.9.6: ``from __future__ import annotations``; no PEP 604
unions and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

import httpx
import pytest

import app.backend.main as backend_main
from app.frontend.client import (
    DEFAULT_BACKEND_URL,
    SUPPORTED_UPLOAD_EXTENSIONS,
    ACWMClient,
    APIResult,
    BENCHMARK_FALLBACK_WARNING,
    BENCHMARK_MOCK_WARNING,
    benchmark_integrity_warnings,
    format_validation_detail,
    get_client,
    is_supported_upload,
    resolve_backend_url,
)
from app.utils.config import get_settings

pytestmark = pytest.mark.usefixtures("repo_data_guard")

QUERY = "What dataset was used for the evaluation?"

DOC_ONE = (
    "The evaluation dataset used for this study was QASPER.\n"
    "Documents are chunked into five hundred twelve token windows with sixty four token overlap.\n"
    "Hybrid relevance ranking combines semantic similarity lexical overlap and informativeness.\n"
    "Diversity aware selection applies maximal marginal relevance with a lambda of zero point five.\n"
    "Conditional extractive compression runs only when the selected context exceeds the budget.\n"
    "Token reduction is reported relative to the fixed top k retrieval baseline.\n"
)

DOC_TWO = (
    "# Secondary notes\n\n"
    "The vector store defaults to FAISS with a persisted index directory.\n"
    "Embedding fallback vectors are deterministic hash embeddings and are not semantically meaningful.\n"
)

EXPECTED_TIMING_KEYS = {
    "query_analysis",
    "adaptive_context_budget",
    "over_provisioned_retrieval",
    "hybrid_relevance_ranking",
    "mmr_diversity_selection",
    "budget_check",
    "conditional_extractive_compression",
    "context_assembly_generation",
}

EXPECTED_COMPRESSION_KEYS = {
    "was_compressed",
    "original_tokens",
    "compressed_tokens",
    "compression_ratio",
    "retained_sentences",
    "removed_count",
}

EXPECTED_CHUNK_KEYS = {
    "chunk_id",
    "doc_id",
    "doc_filename",
    "text",
    "page_num",
    "position",
    "token_count",
}


# ── Local fixtures / helpers ────────────────────────────────────────
@pytest.fixture()
def small_upload_limit(monkeypatch):
    """Shrink the backend upload cap to 1 MB for the duration of a test.

    Mirrors ``backend_env``: the environment is set *before* the cached
    settings object and ``app.backend.main._state`` are cleared, so the
    already-running ``TestClient`` picks up the new limit on the next request.
    """
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "1")
    get_settings.cache_clear()
    backend_main._state.clear()
    yield
    get_settings.cache_clear()
    backend_main._state.clear()


def _client(http_client):
    """Wrap an injected ``httpx``-compatible client in an ``ACWMClient``."""
    return ACWMClient(http_client=http_client)


def _upload(client, name, text):
    """Upload one text document through the frontend client."""
    return client.upload_document(name, text.encode("utf-8"))


# ── 1. URL resolution ───────────────────────────────────────────────
def test_resolve_backend_url_precedence_and_cleaning():
    assert DEFAULT_BACKEND_URL == "http://127.0.0.1:8000"

    # Explicit wins over both environment variables.
    assert (
        resolve_backend_url(
            explicit=" http://explicit:1234/ ",
            env={"BACKEND_URL": "http://backend:8001", "API_URL": "http://api:8002"},
        )
        == "http://explicit:1234"
    )
    # BACKEND_URL beats API_URL, whitespace stripped, trailing slash removed.
    assert (
        resolve_backend_url(
            env={"BACKEND_URL": "  http://backend:8001/// ", "API_URL": "http://api:8002"}
        )
        == "http://backend:8001"
    )
    # API_URL is the last resort.
    assert resolve_backend_url(env={"API_URL": "http://api:8002/"}) == "http://api:8002"


def test_resolve_backend_url_defaults_and_blank_values():
    assert resolve_backend_url(env={}) == DEFAULT_BACKEND_URL
    assert resolve_backend_url(explicit="", env={}) == DEFAULT_BACKEND_URL
    assert resolve_backend_url(explicit="   ", env={}) == DEFAULT_BACKEND_URL
    assert (
        resolve_backend_url(
            explicit="   ", env={"BACKEND_URL": "   ", "API_URL": "\t"}
        )
        == DEFAULT_BACKEND_URL
    )
    # A non-mapping / non-string value must not raise.
    assert resolve_backend_url(explicit=123, env={"BACKEND_URL": None}) == DEFAULT_BACKEND_URL


# ── 2. Upload allowlist ─────────────────────────────────────────────
def test_is_supported_upload_accepts_known_extensions():
    assert SUPPORTED_UPLOAD_EXTENSIONS == (".pdf", ".docx", ".txt", ".md")
    for name in (
        "paper.pdf",
        "paper.PDF",
        "report.docx",
        "report.DocX",
        "notes.txt",
        "notes.TXT",
        "readme.md",
        "readme.Md",
        "  spaced.txt  ",
    ):
        assert is_supported_upload(name) is True, name


def test_is_supported_upload_rejects_unknown_and_missing():
    for name in ("data.csv", "malware.exe", "archive.zip", "noextension", "", "   ", ".txtx"):
        assert is_supported_upload(name) is False, name
    # Non-string input must be rejected, never raise.
    assert is_supported_upload(None) is False  # type: ignore[arg-type]
    assert is_supported_upload(42) is False  # type: ignore[arg-type]


# ── 3. Health / settings ────────────────────────────────────────────
def test_health_returns_ok_with_expected_keys(api_client):
    result = _client(api_client).health()

    assert result.ok is True
    assert result.status_code == 200
    assert isinstance(result.data, dict)
    expected = {
        "status",
        "version",
        "llm_provider",
        "llm_available",
        "documents_indexed",
        "total_chunks",
        "embedding_model",
        "vector_store",
        "embedding_fallback",
    }
    assert expected <= set(result.data)
    assert result.data["status"] == "healthy"
    assert isinstance(result.data["embedding_fallback"], bool)


def test_settings_hides_secret_keys(api_client):
    result = _client(api_client).get_settings()

    assert result.ok is True
    assert result.status_code == 200
    body = result.data
    assert "budget_min" in body
    assert "budget_max" in body
    assert body["budget_min"] < body["budget_max"]

    lowered_keys = {str(key).lower() for key in body}
    for needle in ("api_key", "secret", "password", "token"):
        assert not any(needle in key for key in lowered_keys), (needle, lowered_keys)
    assert "api_key" not in str(body).lower()
    assert "secret" not in str(body).lower()


# ── 4. Uploads through the client ───────────────────────────────────
def test_upload_single_file_then_duplicate(api_client):
    client = _client(api_client)

    first = _upload(client, "paper.txt", DOC_ONE)
    assert first.ok is True
    assert first.status_code == 200
    assert isinstance(first.data, list)
    assert len(first.data) == 1
    assert first.data[0]["doc_id"]
    assert first.data[0]["filename"] == "paper.txt"

    second = _upload(client, "paper.txt", DOC_ONE)
    assert second.ok is True
    assert second.status_code == 200
    assert isinstance(second.data, list)
    assert len(second.data) == 1
    assert "Duplicate" in second.data[0]["message"]
    assert second.data[0]["doc_id"] == ""

    listing = client.list_documents()
    assert listing.ok is True
    assert listing.data["total_documents"] == 1


def test_unsupported_upload_never_touches_network():
    def handler(request):  # pragma: no cover - must never run
        raise AssertionError("network called")

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport, base_url="http://127.0.0.1:1") as http_client:
        result = _client(http_client).upload_document("bad.exe", b"MZ binary")

    assert result.ok is False
    assert result.status_code is None
    message = result.error_text()
    assert "Unsupported file type" in message
    assert ".exe" in message
    for extension in SUPPORTED_UPLOAD_EXTENSIONS:
        assert extension in message


def test_oversize_upload_reports_413(api_client, small_upload_limit):
    client = _client(api_client)

    oversize = b"a" * (1024 * 1024 + 100)
    result = client.upload_document("big.txt", oversize)

    assert result.ok is False
    assert result.status_code == 413
    message = result.error_text()
    assert "too large" in message.lower()
    assert "413" in message
    assert "1 MB" in message
    assert "Traceback" not in message
    # The backend detail keeps the configured limit; never a stack trace.
    assert "1 MB" in str(result.detail)
    assert "Traceback" not in str(result.detail)

    assert client.list_documents().data["total_documents"] == 0


# ── 5. Documents / chunks ───────────────────────────────────────────
def test_documents_and_chunks_endpoints(api_client):
    client = _client(api_client)

    first = _upload(client, "paper.txt", DOC_ONE)
    second = _upload(client, "notes.md", DOC_TWO)
    assert first.ok and second.ok
    doc_id = first.data[0]["doc_id"]

    listing = client.list_documents()
    assert listing.ok is True
    assert listing.data["total_documents"] == 2
    assert listing.data["total_chunks"] == (
        first.data[0]["num_chunks"] + second.data[0]["num_chunks"]
    )

    chunks = client.document_chunks(doc_id)
    assert chunks.ok is True
    payload = chunks.data
    assert payload["doc_id"] == doc_id
    assert payload["filename"] == "paper.txt"
    assert payload["num_chunks"] == len(payload["chunks"]) >= 1
    first_chunk = payload["chunks"][0]
    assert set(first_chunk) == EXPECTED_CHUNK_KEYS
    assert first_chunk["doc_id"] == doc_id
    assert first_chunk["doc_filename"] == "paper.txt"
    assert first_chunk["text"].strip()
    assert first_chunk["token_count"] > 0


def test_chunks_unknown_document_is_404(api_client):
    result = _client(api_client).document_chunks("does-not-exist")

    assert result.ok is False
    assert result.status_code == 404
    # The backend detail is preserved verbatim on the result and is also
    # surfaced in the user-facing 404 message (kept explicit about the code).
    assert "Unknown document id" in str(result.detail)
    assert "Unknown document id" in result.error_text()
    assert "404" in result.error_text()
    assert "Traceback" not in result.error_text()
    assert "Traceback" not in str(result.detail)


# ── 6. Query ────────────────────────────────────────────────────────
def test_query_empty_corpus_returns_400(api_client):
    result = _client(api_client).query(QUERY)

    assert result.ok is False
    assert result.status_code == 400
    message = result.error_text()
    assert "upload documents" in message.lower()
    assert "Traceback" not in message


def test_query_after_upload_exposes_pipeline_fields(api_client):
    client = _client(api_client)
    assert _upload(client, "paper.txt", DOC_ONE).ok is True

    result = client.query(QUERY)
    assert result.ok is True
    assert result.status_code == 200
    body = result.data

    assert body["is_mock"] is True
    assert isinstance(body["answer"], str) and body["answer"].strip()
    assert set(body["timing"]) == EXPECTED_TIMING_KEYS
    assert body["query_analysis"]["query_type"]
    assert body["budget_estimate"]["budget_tokens"] >= 1

    assert body["candidates"]
    assert body["candidates"][0]["semantic_score"] is not None
    assert body["selected_passages"]
    assert body["selected_passages"][0]["mmr_score"] is not None

    assert set(body["compression"]) == EXPECTED_COMPRESSION_KEYS
    assert body["compression"]["was_compressed"] is False
    assert body["compression"]["original_tokens"] > 0

    # skip_generation returns the assembled context without an answer.
    context_only = client.query(QUERY, skip_generation=True)
    assert context_only.ok is True
    assert context_only.data["answer"] is None
    assert context_only.data["metadata"]["skip_generation"] is True
    assert context_only.data["context_text"].strip()

    # Baseline method names are accepted (the backend still runs ACWM).
    other_method = client.query(QUERY, method="fixed_topk")
    assert other_method.ok is True
    assert other_method.status_code == 200


# ── 7. Settings updates ─────────────────────────────────────────────
def test_settings_reject_weight_sum_and_budget_order(api_client):
    client = _client(api_client)

    bad_weights = client.update_settings({"alpha": 0.9, "beta": 0.3, "gamma": 0.2})
    assert bad_weights.ok is False
    assert bad_weights.status_code == 422
    assert "alpha + beta + gamma" in bad_weights.error_text()
    assert "Traceback" not in bad_weights.error_text()

    bad_budget = client.update_settings(
        {"budget_min_tokens": 4096, "budget_max_tokens": 256}
    )
    assert bad_budget.ok is False
    assert bad_budget.status_code == 422
    assert "budget_max_tokens" in bad_budget.error_text()

    # The rejected updates must not have been applied.
    unchanged = client.get_settings().data
    assert unchanged["alpha"] == pytest.approx(0.5)
    assert unchanged["budget_min"] == 256


def test_settings_valid_partial_update(api_client):
    client = _client(api_client)

    result = client.update_settings({"mmr_lambda": 0.3})
    assert result.ok is True
    assert result.status_code == 200
    assert result.data["updated"] == {"mmr_lambda": 0.3}
    assert client.get_settings().data["mmr_lambda"] == pytest.approx(0.3)


# ── 8. Benchmark (Phase 6: measured, never paper-reported) ──────────
def test_benchmark_returns_measured_results(api_client):
    client = _client(api_client)

    # No corpus + no fixture: the client surfaces the actionable 400.
    refused = client.benchmark(methods=["acwm"], num_samples=2)
    assert refused.ok is False
    assert refused.status_code == 400
    assert "No documents indexed" in refused.error_text()
    assert refused.data is None
    assert "Traceback" not in refused.error_text()

    result = client.benchmark(
        methods=["acwm", "fixed_topk"], num_samples=2, use_builtin_fixture=True
    )

    assert result.ok is True
    assert result.status_code == 200
    assert result.data["paper_reported"] == {}
    assert set(result.data["results"]) == {"acwm", "fixed_topk"}
    assert result.data["num_queries"] == 2
    assert result.data["is_mock"] is True
    assert isinstance(result.data["embedding_fallback"], bool)
    for row in result.data["results"].values():
        assert row["answer_relevance"] is None
        assert row["faithfulness"] is None
        assert isinstance(row["context_tokens"], (int, float))

    # The mock provider warning always applies; the fallback warning applies
    # exactly when the payload says hash embeddings were used.
    warnings = benchmark_integrity_warnings(result.data)
    assert BENCHMARK_MOCK_WARNING in warnings
    assert (BENCHMARK_FALLBACK_WARNING in warnings) is result.data["embedding_fallback"]


# ── 9. Connection failures ──────────────────────────────────────────
@pytest.mark.parametrize(
    "error_factory",
    [
        pytest.param(lambda: httpx.ConnectError("refused"), id="connect-error"),
        pytest.param(lambda: httpx.ConnectTimeout("timed out"), id="connect-timeout"),
    ],
)
def test_connection_errors_are_friendly(error_factory):
    def handler(request):
        raise error_factory()

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport, base_url="http://127.0.0.1:1") as http_client:
        client = _client(http_client)
        result = client.health()

    assert result.ok is False
    assert result.is_connection_error is True
    assert result.status_code is None
    message = result.error_text()
    assert "Cannot reach the ACWM backend" in message
    assert "run.py backend" in message
    assert "Traceback" not in message
    assert "Traceback" not in str(result.detail)


# ── 10. Validation detail formatting ────────────────────────────────
def test_format_validation_detail_variants():
    fastapi_style = [
        {
            "loc": ("body", "alpha"),
            "msg": "Input should be a valid number",
            "type": "float_parsing",
            "input": "x",
        },
        {"loc": ("body", "beta"), "msg": "Field required", "type": "missing"},
    ]
    formatted = format_validation_detail(fastapi_style)
    assert formatted == "alpha: Input should be a valid number; beta: Field required"

    assert format_validation_detail(None) == ""
    assert format_validation_detail("alpha + beta + gamma must equal 1.0") == (
        "alpha + beta + gamma must equal 1.0"
    )
    # A single mapping is flattened like a one-element list.
    assert format_validation_detail({"loc": ["body", "mmr_lambda"], "msg": "bad"}) == (
        "mmr_lambda: bad"
    )


# ── 11. Lifecycle ───────────────────────────────────────────────────
def test_lifecycle_does_not_close_injected_client(api_client):
    client = _client(api_client)
    assert client.health().ok is True

    client.close()

    # The injected client belongs to the caller: it must stay usable.
    assert api_client.get("/health").status_code == 200

    # The context-manager form works too and does not close the injection.
    with _client(api_client) as scoped:
        assert scoped.get_settings().ok is True
    assert api_client.get("/health").status_code == 200


def test_get_client_factory_returns_acwm_client(api_client):
    client = get_client(http_client=api_client)

    assert isinstance(client, ACWMClient)
    assert client.health().ok is True


# ── 12. APIResult contract used by the pages ────────────────────────
def test_api_result_error_text_fallback():
    empty = APIResult(ok=False)
    assert empty.error_text() == "The backend request did not complete. Please try again."
    assert APIResult(ok=False, error="  boom  ").error_text() == "boom"
