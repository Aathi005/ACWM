"""
ACWM evaluation harness (Phase 6).

* :mod:`app.evaluation.metrics` — deterministic metric functions and
  ``build_method_metrics`` aggregation.
* :mod:`app.evaluation.qasper` — offline QASPER fixture/directory loaders, the
  deterministic built-in two-paper fixture and ``build_fixture_chunks``.
* :mod:`app.evaluation.benchmark` — ``run_benchmark``: one shared pipeline, five
  baselines, per-query records and aggregated method metrics.
* :mod:`app.evaluation.reproducibility` — run ids, provenance metadata
  (``is_mock`` / ``embedding_fallback``) and artifact writing.

Import the submodules directly; this package re-exports nothing so import order
stays trivial and tests can patch individual modules.
"""
