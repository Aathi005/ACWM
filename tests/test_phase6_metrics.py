"""Phase 6 — deterministic evaluation metrics (``app.evaluation.metrics``).

Every assertion here is either an exact formula check or a measured
relationship between the inputs and the output of the function under test. No
paper-reported number is asserted anywhere: the only literal percentages are
the arithmetic results of ``(base - acwm) / base * 100``.

Offline: the LLM judge is exercised with local stub providers only. The mock
provider must never be called at all (a spy that raises proves it).

Strict Python 3.9.6: ``from __future__ import annotations``; no PEP 604 unions
and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

from app.evaluation.metrics import (
    EVIDENCE_COVERAGE_THRESHOLD,
    build_method_metrics,
    evidence_coverage,
    judge_answer_relevance,
    judge_faithfulness,
    recall_at_5,
    token_reduction_pct,
)

METRIC_KEYS = (
    "method_name",
    "answer_relevance",
    "faithfulness",
    "evidence_coverage",
    "recall_at_5",
    "context_tokens",
    "latency_ms",
    "token_reduction_pct",
    "unavailable_metrics",
)

ALL_UNAVAILABLE = (
    "answer_relevance",
    "faithfulness",
    "evidence_coverage",
    "recall_at_5",
    "token_reduction_pct",
)


# ── Token reduction ────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("base", "acwm", "expected"),
    [
        pytest.param(100, 60, 40.0, id="40-percent-reduction"),
        pytest.param(0, 0, 0.0, id="zero-base-is-guarded"),
        pytest.param(0, 50, 0.0, id="zero-base-with-context"),
        pytest.param(-10, 5, 0.0, id="negative-base-is-guarded"),
        pytest.param(100, 130, -30.0, id="no-clamping-when-more-tokens"),
        pytest.param(200, 200, 0.0, id="identical-token-counts"),
        pytest.param("100", "60", 40.0, id="numeric-strings"),
        pytest.param(None, 10, 0.0, id="none-input"),
        pytest.param(True, 10, 0.0, id="bool-is-not-a-number"),
    ],
)
def test_token_reduction_pct_formula(base, acwm, expected):
    assert token_reduction_pct(base, acwm) == pytest.approx(expected)


def test_token_reduction_pct_is_negative_not_clamped_for_token_growth():
    value = token_reduction_pct(100, 130)
    assert value < 0.0
    assert value == pytest.approx(-30.0)


# ── Recall@5 ───────────────────────────────────────────────────────
def test_recall_at_5_uses_only_the_first_five_retrieved_ids():
    retrieved = ["a", "b", "c", "d", "e", "f", "g"]

    # "f"/"g" sit beyond the top five and must not count.
    assert recall_at_5(retrieved, ["a", "f"]) == pytest.approx(0.5)
    assert recall_at_5(retrieved, ["f", "g"]) == pytest.approx(0.0)
    assert recall_at_5(retrieved, ["a", "b", "c"]) == pytest.approx(1.0)
    # Shorter than five: the denominator is still the relevant set.
    assert recall_at_5(["a", "b"], ["a", "b", "z"]) == pytest.approx(2.0 / 3.0)


def test_recall_at_5_deduplicates_retrieved_ids_before_truncation():
    # Without de-duplication the first five entries would all be "a" and "z"
    # would fall outside the window; collapsing duplicates keeps it inside.
    assert recall_at_5(["a", "a", "a", "a", "a", "z"], ["z"]) == pytest.approx(1.0)
    assert recall_at_5(["a", "b", "c", "d", "e", "z"], ["z"]) == pytest.approx(0.0)


def test_recall_at_5_is_none_without_relevant_ids():
    assert recall_at_5(["a", "b"], []) is None
    assert recall_at_5(["a", "b"], None) is None  # type: ignore[arg-type]
    assert recall_at_5(["a", "b"], ["", ""]) is None
    assert recall_at_5([], ["a"]) == pytest.approx(0.0)


# ── Evidence coverage ──────────────────────────────────────────────
_EVIDENCE = (
    "The champion device reached 21.4 percent power conversion efficiency "
    "after 500 hours of operation."
)


def test_evidence_coverage_is_deterministic_and_thresholded():
    assert evidence_coverage(_EVIDENCE, [_EVIDENCE]) == pytest.approx(1.0)
    assert evidence_coverage(_EVIDENCE, [_EVIDENCE]) == evidence_coverage(
        _EVIDENCE, [_EVIDENCE]
    )

    unrelated = "Oyster reef breakwaters attenuated wave energy near the marsh edge."
    assert evidence_coverage(unrelated, [_EVIDENCE]) == pytest.approx(0.0)

    # Two spans, one covered -> exactly one half.
    assert evidence_coverage(_EVIDENCE, [_EVIDENCE, unrelated]) == pytest.approx(0.5)

    # A tiny fraction of the span's content tokens is below the threshold.
    partial = "champion device"
    assert evidence_coverage(partial, [_EVIDENCE]) == pytest.approx(0.0)
    assert 0.0 < EVIDENCE_COVERAGE_THRESHOLD <= 1.0


def test_evidence_coverage_is_none_without_gold_evidence():
    assert evidence_coverage(_EVIDENCE, []) is None
    assert evidence_coverage(_EVIDENCE, None) is None  # type: ignore[arg-type]
    assert evidence_coverage(_EVIDENCE, ["", "   "]) is None
    assert evidence_coverage("", [_EVIDENCE]) == pytest.approx(0.0)


# ── Judge metrics: the mock provider is never called ───────────────
class _SpyMockProvider:
    """Mock provider whose ``generate`` must never be reached."""

    name = "mock"

    def __init__(self) -> None:
        self.calls: List[str] = []

    def is_available(self) -> bool:
        return True

    def generate(self, **kwargs: Any) -> Any:  # pragma: no cover - must not run
        self.calls.append(str(kwargs.get("prompt", "")))
        raise AssertionError("the judge must never call the mock provider")


def test_mock_provider_short_circuits_both_judges():
    spy = _SpyMockProvider()

    assert judge_answer_relevance(spy, "q", "a", "context") is None
    assert judge_faithfulness(spy, "q", "a", "context") is None
    assert spy.calls == []


def test_missing_or_unusable_provider_yields_none():
    assert judge_answer_relevance(None, "q", "a", "context") is None
    assert judge_faithfulness(None, "q", "a", "context") is None

    class _NoGenerate:
        name = "local"

    assert judge_answer_relevance(_NoGenerate(), "q", "a", "context") is None
    assert judge_faithfulness(_NoGenerate(), "q", "a", "context") is None


class _ReplyProvider:
    """Offline stub judge returning a canned reply (no network, no model)."""

    name = "stub-judge"

    def __init__(self, reply: Any = "SCORE: 0.75") -> None:
        self.reply = reply
        self.prompts: List[str] = []

    def generate(self, **kwargs: Any) -> Any:
        self.prompts.append(str(kwargs.get("prompt", "")))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        pytest.param("SCORE: 0.75", 0.75, id="well-formed"),
        pytest.param("SCORE : 0.2", 0.2, id="space-before-colon"),
        pytest.param("SCORE=1", 1.0, id="equals-sign"),
        pytest.param("SCORE: 1.4", 1.0, id="clamped-above"),
        pytest.param("SCORE: -0.2", 0.0, id="clamped-below"),
        pytest.param("no score here", None, id="unparsable"),
        pytest.param("", None, id="empty-reply"),
        pytest.param(RuntimeError("judge crashed"), None, id="provider-error"),
    ],
)
def test_judge_parses_and_clamps_a_non_mock_reply(reply, expected):
    provider = _ReplyProvider(reply)

    relevance = judge_answer_relevance(provider, "q", "answer", "context")
    faithfulness = judge_faithfulness(provider, "q", "answer", "context")

    for value in (relevance, faithfulness):
        if expected is None:
            assert value is None
        else:
            assert value == pytest.approx(expected)
    assert len(provider.prompts) == 2


# ── Aggregation ────────────────────────────────────────────────────
def test_build_method_metrics_means_only_available_values():
    records: List[Dict[str, Any]] = [
        {
            "context_tokens": 100,
            "latency_ms": 10.0,
            "recall_at_5": 0.5,
            "evidence_coverage": 1.0,
            "answer_relevance": None,
            "faithfulness": None,
            "token_reduction_pct": 40.0,
        },
        {
            "context_tokens": 200,
            "latency_ms": 30.0,
            "recall_at_5": None,
            "evidence_coverage": None,
            "answer_relevance": None,
            "faithfulness": None,
            "token_reduction_pct": None,
        },
    ]

    metrics = build_method_metrics("acwm", records)

    assert tuple(metrics) == METRIC_KEYS
    assert metrics["method_name"] == "acwm"
    assert metrics["context_tokens"] == pytest.approx(150.0)
    assert metrics["latency_ms"] == pytest.approx(20.0)
    assert metrics["recall_at_5"] == pytest.approx(0.5)
    assert metrics["evidence_coverage"] == pytest.approx(1.0)
    assert metrics["token_reduction_pct"] == pytest.approx(40.0)

    # Unavailable metrics stay ``None`` and are reported, never filled with 0.0.
    assert metrics["answer_relevance"] is None
    assert metrics["faithfulness"] is None
    assert metrics["unavailable_metrics"] == ["answer_relevance", "faithfulness"]


def test_build_method_metrics_without_records_marks_everything_unavailable():
    metrics = build_method_metrics("fixed_topk", [])

    assert tuple(metrics) == METRIC_KEYS
    assert metrics["context_tokens"] == pytest.approx(0.0)
    assert metrics["latency_ms"] == pytest.approx(0.0)
    for key in ALL_UNAVAILABLE:
        assert metrics[key] is None, key
    assert metrics["unavailable_metrics"] == list(ALL_UNAVAILABLE)


def test_build_method_metrics_rejects_booleans_as_measurements():
    metrics = build_method_metrics(
        "reranked",
        [
            {
                "context_tokens": 10,
                "latency_ms": 1.0,
                "recall_at_5": True,
                "evidence_coverage": True,
                "token_reduction_pct": True,
                "answer_relevance": True,
                "faithfulness": True,
            }
        ],
    )

    for key in ALL_UNAVAILABLE:
        assert metrics[key] is None, key
    assert metrics["unavailable_metrics"] == list(ALL_UNAVAILABLE)
    assert metrics["context_tokens"] == pytest.approx(10.0)


def test_build_method_metrics_preserves_report_order_of_unavailable_metrics():
    metrics = build_method_metrics(
        "full_context",
        [
            {
                "context_tokens": 5,
                "latency_ms": 2.0,
                "evidence_coverage": 0.5,
                "recall_at_5": 0.0,
                "answer_relevance": None,
                "faithfulness": None,
                "token_reduction_pct": None,
            }
        ],
    )

    assert metrics["unavailable_metrics"] == [
        "answer_relevance",
        "faithfulness",
        "token_reduction_pct",
    ]
    assert metrics["evidence_coverage"] == pytest.approx(0.5)
    assert metrics["recall_at_5"] == pytest.approx(0.0)
