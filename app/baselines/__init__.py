"""
ACWM evaluation baselines (Phase 6).

Five methods share one initialised ``ACWMPipeline`` so comparisons are fair:

* ``acwm``              — the full 8-stage ACWM pipeline (proposed method)
* ``fixed_topk``        — dense Retrieval top-5, no rerank/MMR/budget/compression
* ``full_context``      — the entire corpus in the prompt
* ``reranked``          — candidate pool + hybrid ranking, top-5
* ``fixed_compression`` — hybrid top-10 + extractive compression at a fixed 512-token budget

Public entry points live in :mod:`app.baselines.registry`
(``DEFAULT_METHODS``, ``is_supported_method``, ``get_baseline``) and the shared
result contract in :mod:`app.baselines.base` (``BaselineResult``,
``BaseBaseline``). Import submodules directly; this package deliberately
re-exports nothing to keep import order trivial.
"""
