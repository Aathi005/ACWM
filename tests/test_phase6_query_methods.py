"""Phase 6 — ``POST /query`` method switching (ACWM + the four baselines).

Every request is served by the real FastAPI app through the shared
``api_client`` fixture: storage is redirected into ``tmp_path`` by
``backend_env`` and ``repo_data_guard`` fails the test if anything lands in the
repository ``data/`` tree. Only one small text file is uploaded per scenario.

The inspected contract is the response itself: the echoed ``method``, the
Stage-8 ``assembled_passage_ids`` / ``assembled_passages`` agreement, the
document-order invariant and the honest ``method_uses_*`` flags.

Strict Python 3.9.6: ``from __future__ import annotations``; no PEP 604 unions
and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import pytest

from app.baselines.registry import DEFAULT_METHODS

pytestmark = pytest.mark.usefixtures("repo_data_guard")

QUERY = "What dataset was used for the evaluation?"

DOC_ONE = (
    "The evaluation dataset used for this study was QASPER.\n"
    "Documents are chunked into five hundred twelve token windows with sixty four token overlap.\n"
    "Hybrid relevance ranking combines semantic similarity lexical overlap and informativeness.\n"
    "Diversity aware selection applies maximal marginal relevance with a lambda of zero point five.\n"
    "Conditional extractive compression runs only when the selected context exceeds the budget.\n"
    "The retained passages are reordered into document order before the answer is generated.\n"
)

DOC_TWO = (
    "# Secondary notes\n\n"
    "The vector store defaults to FAISS with a persisted index directory.\n"
    "Embedding fallback vectors are deterministic hash embeddings and are not semantically meaningful.\n"
    "All automated tests run with the mock language model provider.\n"
)

HYBRID_METHODS = ("reranked", "fixed_compression")


def _upload(client, name: str, text: str):
    content_type = "text/markdown" if name.lower().endswith(".md") else "text/plain"
    return client.post(
        "/documents/upload",
        files=[("files", (name, text.encode("utf-8"), content_type))],
    )


def _query(client, payload: Dict[str, object]):
    return client.post("/query", json=payload)


def _chunk_positions(client) -> Dict[str, Tuple[str, int]]:
    """``chunk_id -> (doc_id, position)`` for every indexed chunk."""
    mapping: Dict[str, Tuple[str, int]] = {}
    listing = client.get("/documents").json()
    for document in listing["documents"]:
        payload = client.get(
            "/documents/{0}/chunks".format(document["doc_id"])
        ).json()
        for chunk in payload["chunks"]:
            mapping[chunk["chunk_id"]] = (chunk["doc_id"], chunk["position"])
    return mapping


# ── Every method executes live ─────────────────────────────────────
@pytest.mark.parametrize("method", DEFAULT_METHODS)
def test_query_runs_the_requested_method(api_client, method):
    upload = _upload(api_client, "paper.txt", DOC_ONE)
    assert upload.status_code == 200

    response = _query(api_client, {"query": QUERY, "method": method})
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["method"] == method
    assert body["assembled_passage_ids"], method
    assert body["assembled_passage_ids"] == [
        passage["chunk_id"] for passage in body["assembled_passages"]
    ]
    assert body["context_tokens"] >= 0
    assert body["context_text"].strip()
    assert isinstance(body["is_mock"], bool)
    assert isinstance(body["answer"], str) and body["answer"].strip()

    metadata = body["metadata"]
    assert metadata["method"] == method

    if method == "acwm":
        # The full pipeline does not publish baseline-only stage flags.
        assert "method_uses_mmr" not in metadata
    else:
        assert isinstance(metadata["is_mock"], bool)
        assert metadata["method_uses_mmr"] is False
        assert metadata["method_uses_adaptive_budget"] is False
        assert metadata["method_uses_compression"] is (method == "fixed_compression")
        assert metadata["method_uses_hybrid_ranking"] is (method in HYBRID_METHODS)
        assert metadata["query_analysis_display_only"] is True


def test_query_normalises_method_names(api_client):
    assert _upload(api_client, "paper.txt", DOC_ONE).status_code == 200

    for raw, expected in (
        ("  FiXeD_ToPk  ", "fixed_topk"),
        ("FULL_CONTEXT", "full_context"),
        (" acwm ", "acwm"),
        ("fixed_compression", "fixed_compression"),
    ):
        response = _query(api_client, {"query": QUERY, "method": raw})
        assert response.status_code == 200, raw
        assert response.json()["method"] == expected


@pytest.mark.parametrize("method", ["", "   ", None])
def test_blank_or_missing_method_defaults_to_acwm(api_client, method):
    assert _upload(api_client, "paper.txt", DOC_ONE).status_code == 200

    response = _query(api_client, {"query": QUERY, "method": method})
    assert response.status_code == 200
    body = response.json()
    assert body["method"] == "acwm"
    assert body["metadata"]["method"] == "acwm"
    assert body["assembled_passage_ids"]


def test_query_without_a_method_field_defaults_to_acwm(api_client):
    assert _upload(api_client, "paper.txt", DOC_ONE).status_code == 200

    response = _query(api_client, {"query": QUERY})
    assert response.status_code == 200
    assert response.json()["method"] == "acwm"


# ── Document-order assembly ────────────────────────────────────────
@pytest.mark.parametrize("method", DEFAULT_METHODS)
def test_assembled_passages_are_sorted_into_document_order(api_client, method):
    assert _upload(api_client, "paper.txt", DOC_ONE).status_code == 200
    assert _upload(api_client, "notes.md", DOC_TWO).status_code == 200

    positions = _chunk_positions(api_client)
    assert len(positions) >= 2

    response = _query(api_client, {"query": QUERY, "method": method})
    assert response.status_code == 200
    body = response.json()

    keys: List[Tuple[str, int]] = []
    for chunk_id in body["assembled_passage_ids"]:
        assert chunk_id in positions, (method, chunk_id)
        keys.append(positions[chunk_id])

    assert keys == sorted(keys), (method, keys)
    # Distinct chunks are never repeated in the assembled context.
    assert len(set(body["assembled_passage_ids"])) == len(keys)


# ── Validation ─────────────────────────────────────────────────────
def test_unknown_query_method_returns_422_listing_the_five(api_client):
    response = _query(api_client, {"query": QUERY, "method": "nope"})

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "Unsupported method" in detail
    assert "nope" in detail
    for method in DEFAULT_METHODS:
        assert method in detail


def test_method_is_validated_before_the_corpus(api_client):
    # No documents uploaded: an unknown method is still a 422, not a 400.
    response = _query(api_client, {"query": QUERY, "method": "nope"})
    assert response.status_code == 422

    for method in DEFAULT_METHODS:
        assert _query(api_client, {"query": QUERY, "method": method}).status_code == 400


def test_unknown_method_error_is_generic(api_client, tmp_path):
    response = _query(api_client, {"query": QUERY, "method": "nope"})

    assert response.status_code == 422
    assert "Traceback" not in response.text
    assert str(tmp_path) not in response.text
