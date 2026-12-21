"""Phase 8 — additive backend contracts (offline, mock provider).

Covers only the *additive* Phase-8 backend fields and request options:

* ``POST /documents/upload`` measured ingestion / rebuild telemetry
  (``total_tokens``, ``avg_chunk_tokens``, ``size_bytes``, ``file_type``,
  ``index_rebuilt`` and the five ``stage_timings`` keys), including the
  duplicate-upload entry that keeps empty timings and ``index_rebuilt=False``;
* ``GET /documents`` corpus/index telemetry and per-document derived fields;
* ``POST /query`` passage metadata (``doc_id`` / ``position`` / ``token_count``)
  for ACWM and baselines;
* ACWM-only ``budget_override`` / ``candidate_pool_size`` request overrides and
  their 422 rejection for non-ACWM methods.

Everything is offline (``LLM_PROVIDER=mock``) and writes only into the
``api_client`` / ``backend_env`` ``tmp_path`` tree; ``repo_data_guard`` fails
the test if anything lands in the repository ``data/`` directory.

Strict Python 3.9.6: ``from __future__ import annotations``; no PEP 604 unions
and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List

import pytest

pytestmark = pytest.mark.usefixtures("repo_data_guard")

QUERY = "What dataset was used for the evaluation?"

SMALL_DOC = (
    "The evaluation dataset used for this study was QASPER.\n"
    "The ACWM framework adapts the context budget to each query.\n"
    "Hybrid ranking combines semantic similarity lexical overlap and informativeness.\n"
    "Diversity aware selection applies maximal marginal relevance.\n"
    "Conditional extractive compression runs only when the context exceeds the budget.\n"
)

STAGE_TIMING_KEYS = (
    "parse_ms",
    "chunk_ms",
    "embed_ms",
    "faiss_upsert_ms",
    "index_build_ms",
)

PASSAGE_METADATA_KEYS = ("doc_id", "position", "token_count")


def _upload(client: Any, name: str, payload: bytes, content_type: str = "text/plain"):
    """POST one file to ``/documents/upload``."""
    return client.post(
        "/documents/upload",
        files=[("files", (name, payload, content_type))],
    )


def _assert_measured_passage(passage: Dict[str, Any], doc_id: str) -> None:
    """Assert one passage carries doc/position/token metadata plus old fields."""
    assert passage["doc_id"] == doc_id
    assert isinstance(passage["doc_id"], str) and passage["doc_id"].strip()
    assert isinstance(passage["position"], int) and not isinstance(
        passage["position"], bool
    )
    assert passage["position"] >= 0
    assert isinstance(passage["token_count"], int) and not isinstance(
        passage["token_count"], bool
    )
    assert passage["token_count"] >= 0
    # Pre-existing fields stay present alongside the additive metadata.
    for key in (
        "chunk_id",
        "text",
        "doc_filename",
        "page_num",
        "selection_rank",
        "hybrid_score",
    ):
        assert key in passage, key
    assert passage["chunk_id"].strip()


# ── 1. Upload + documents telemetry ────────────────────────────────
def test_upload_and_documents_expose_additive_ingestion_and_index_telemetry(
    api_client, backend_env, tmp_path
):
    payload = SMALL_DOC.encode("utf-8")

    response = _upload(api_client, "phase8.txt", payload)
    assert response.status_code == 200, response.text
    entries = response.json()
    assert len(entries) == 1
    entry = entries[0]

    assert entry["doc_id"]
    assert entry["index_rebuilt"] is True
    assert entry["size_bytes"] == len(payload)
    assert entry["file_type"] == "TXT"
    assert isinstance(entry["total_tokens"], int) and not isinstance(
        entry["total_tokens"], bool
    )
    assert entry["total_tokens"] >= 0
    assert isinstance(entry["avg_chunk_tokens"], (int, float)) and not isinstance(
        entry["avg_chunk_tokens"], bool
    )
    assert entry["avg_chunk_tokens"] >= 0.0

    stage_timings = entry["stage_timings"]
    assert set(stage_timings) == set(STAGE_TIMING_KEYS)
    for key in STAGE_TIMING_KEYS:
        value = stage_timings[key]
        assert isinstance(value, (int, float)) and not isinstance(value, bool), key
        assert math.isfinite(float(value)), key
        assert float(value) >= 0.0, key

    # The raw upload really landed inside the redirected documents directory.
    raw_path = Path(backend_env["DOCUMENTS_PATH"]) / entry["filename"]
    assert raw_path.is_file()
    assert raw_path.stat().st_size == len(payload)
    assert tmp_path in raw_path.resolve().parents

    # Duplicate uploads keep empty timings and do not claim an index rebuild.
    duplicate = _upload(api_client, "phase8.txt", payload)
    assert duplicate.status_code == 200, duplicate.text
    duplicate_entry = duplicate.json()[0]
    assert duplicate_entry["doc_id"] == ""
    assert duplicate_entry["stage_timings"] == {}
    assert duplicate_entry["index_rebuilt"] is False

    listing = api_client.get("/documents")
    assert listing.status_code == 200, listing.text
    body = listing.json()

    assert body["total_indexed_tokens"] > 0
    assert isinstance(body["index_vectors"], int) and not isinstance(
        body["index_vectors"], bool
    )
    assert body["index_vectors"] >= 1
    assert isinstance(body["embedding_dim"], str) and body["embedding_dim"].strip()
    assert isinstance(body["index_size_mb"], (int, float)) and not isinstance(
        body["index_size_mb"], bool
    )
    assert body["index_size_mb"] >= 0.0

    assert body["total_documents"] == 1
    assert len(body["documents"]) == 1
    document = body["documents"][0]
    assert document["doc_id"] == entry["doc_id"]
    assert document["total_tokens"] > 0
    assert document["avg_chunk_tokens"] > 0
    assert document["file_type"] == "TXT"
    assert document["size_bytes"] == len(payload)


# ── 2. Passage retrieval metadata ──────────────────────────────────
def test_query_passages_expose_doc_position_and_token_metadata(api_client):
    upload = _upload(api_client, "phase8.txt", SMALL_DOC.encode("utf-8"))
    assert upload.status_code == 200, upload.text
    entry = upload.json()[0]
    doc_id = entry["doc_id"]

    response = api_client.post(
        "/query",
        json={"query": QUERY, "method": "acwm", "skip_generation": True},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["method"] == "acwm"

    for key in ("candidates", "selected_passages", "assembled_passages"):
        passages = body[key]
        assert isinstance(passages, list) and passages, key
        for passage in passages:
            _assert_measured_passage(passage, doc_id)

    # ``reranked`` exposes its own retrieval candidate ranking: every candidate
    # must carry the additive metadata too.
    reranked = api_client.post(
        "/query",
        json={"query": QUERY, "method": "reranked", "skip_generation": True},
    )
    assert reranked.status_code == 200, reranked.text
    reranked_body = reranked.json()
    assert reranked_body["method"] == "reranked"
    assert reranked_body["candidates"], "reranked must expose its candidates"
    for key in ("candidates", "selected_passages", "assembled_passages"):
        passages = reranked_body[key]
        assert isinstance(passages, list) and passages, key
        for passage in passages:
            _assert_measured_passage(passage, doc_id)

    # ``fixed_topk`` exposes no ``candidates`` list (only reranked and
    # fixed_compression populate it), but its selected and assembled passages
    # still carry the additive metadata.
    fixed = api_client.post(
        "/query",
        json={"query": QUERY, "method": "fixed_topk", "skip_generation": True},
    )
    assert fixed.status_code == 200, fixed.text
    fixed_body = fixed.json()
    assert fixed_body["method"] == "fixed_topk"
    for key in ("selected_passages", "assembled_passages"):
        passages = fixed_body[key]
        assert isinstance(passages, list) and passages, key
        for passage in passages:
            _assert_measured_passage(passage, doc_id)
    for passage in fixed_body["candidates"]:
        _assert_measured_passage(passage, doc_id)


# ── 3. ACWM overrides + validation ────────────────────────────────
def test_acwm_overrides_and_non_acwm_rejection(api_client):
    upload = _upload(api_client, "phase8.txt", SMALL_DOC.encode("utf-8"))
    assert upload.status_code == 200, upload.text

    default = api_client.post(
        "/query",
        json={"query": QUERY, "method": "acwm", "skip_generation": True},
    )
    assert default.status_code == 200, default.text
    default_metadata = default.json()["metadata"]
    assert default_metadata["budget_overridden"] is False

    override_budget = api_client.post(
        "/query",
        json={
            "query": QUERY,
            "method": "acwm",
            "skip_generation": True,
            "budget_override": 320,
        },
    )
    assert override_budget.status_code == 200, override_budget.text
    override_body = override_budget.json()
    assert override_body["budget_estimate"]["budget_tokens"] == 320
    override_metadata = override_body["metadata"]
    assert override_metadata["budget_overridden"] is True
    assert override_metadata["budget_override"] == 320
    estimate = override_metadata["budget_estimate_budget_tokens"]
    assert isinstance(estimate, int) and not isinstance(estimate, bool)
    assert estimate > 0

    override_pool = api_client.post(
        "/query",
        json={
            "query": QUERY,
            "method": "acwm",
            "skip_generation": True,
            "candidate_pool_size": 1,
        },
    )
    assert override_pool.status_code == 200, override_pool.text
    pool_body = override_pool.json()
    assert pool_body["metadata"]["candidate_pool_override"] == 1
    assert isinstance(pool_body["candidates"], list)
    assert len(pool_body["candidates"]) <= 1

    for method in ("fixed_topk", "full_context", "reranked", "fixed_compression"):
        for overrides in (
            {"budget_override": 320},
            {"candidate_pool_size": 1},
            {"budget_override": 320, "candidate_pool_size": 1},
        ):
            payload: Dict[str, Any] = {"query": QUERY, "method": method}
            payload.update(overrides)
            rejected = api_client.post("/query", json=payload)
            assert rejected.status_code == 422, (method, overrides, rejected.text)
            detail = str(rejected.json().get("detail", ""))
            assert "acwm" in detail.lower(), (method, overrides, detail)
