"""
ACWM 8-stage pipeline (Phase 3).

Wires the paper's full adaptive context-window pipeline behind the contract
that ``app.backend.main`` already calls::

    ACWMPipeline(settings)
    pipeline.initialize_retrieval(chunks)          # -> None
    result = pipeline.run(query=..., chunks_lookup=..., skip_generation=...)

Stages (each recorded under its exact ``PIPELINE_STAGES`` key)
--------------------------------------------------------------
1. ``query_analysis``                   — ``QueryAnalyzer`` (5-way classifier)
2. ``adaptive_context_budget``          — ``BudgetEstimator``, ``B(q)=B_min+f(q)``
3. ``over_provisioned_retrieval``       — ``CandidateRetriever`` (k >> B(q))
4. ``hybrid_relevance_ranking``         — ``HybridScorer``,
   ``S = alpha*Sim_sem + beta*Lex + gamma*Info``
5. ``mmr_diversity_selection``          — ``MMRSelector``,
   ``M(p) = S(p,q) - lambda*max Sim(p,p')``
6. ``budget_check``                     — records ``over_budget`` (Stage 7 acts)
7. ``conditional_extractive_compression`` — ``ExtractiveCompressor``, runs only
   when the selection exceeds ``B(q)``
8. ``context_assembly_generation``      — ``ContextAssembler`` (document-order
   reorder) + pluggable LLM provider

Component wiring (all public attributes so tests can inject/override):
``settings``, ``embedding_service``, ``vector_retriever``, ``lexical_retriever``,
``candidate_retriever``, ``query_analyzer``, ``budget_estimator``, ``scorer``,
``selector``, ``compressor``, ``assembler``, ``provider``, ``is_initialized``.

Robustness contract
-------------------
``initialize_retrieval`` never raises (empty corpus, embedding failure or a
FAISS dimension mismatch degrade to the best available index). ``run`` always
returns a valid ``PipelineResult`` — even for an empty query, an empty corpus or
a failing provider — and always records all eight timings. The LLM is never
called with an empty context, and ``skip_generation=True`` never calls it at
all.

Strict Python 3.9.6: ``Optional``/``Any``/``Dict``/``List``/``Mapping`` from
``typing``; no PEP 604 unions; no lowercase builtin generics.
"""

import time
from typing import Any, Dict, List, Mapping, Optional

from app.acwm.assembly import ContextAssembler
from app.acwm.budget import BudgetEstimator
from app.acwm.compression import ExtractiveCompressor
from app.acwm.mmr import MMRSelector
from app.acwm.query_analysis import QueryAnalyzer
from app.acwm.schemas import (
    Answer,
    AssembledContext,
    BudgetEstimate,
    CompressionResult,
    PipelineResult,
    QueryAnalysis,
    QueryType,
    ScoredPassage,
    SelectionResult,
)
from app.acwm.scoring import HybridScorer
from app.embeddings.embedding_service import EmbeddingService
from app.ingestion.chunker import Chunk
from app.retrieval.candidate_retriever import CandidateRetriever
from app.retrieval.lexical_retriever import LexicalRetriever
from app.retrieval.vector_retriever import VectorRetriever
from app.utils.config import ACWMSettings
from app.utils.logging_utils import PipelineTimer, get_logger

logger = get_logger("pipeline")

__all__ = ["ACWMPipeline"]

_DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
_DEFAULT_CANDIDATE_POOL_SIZE = 20
_DEFAULT_BUDGET_MIN = 256
_DEFAULT_BUDGET_MAX = 2048


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from an object (attribute) or a mapping."""
    value = getattr(obj, name, None)
    if value is not None:
        return value
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _positive_int(value: Any) -> Optional[int]:
    """Return *value* when it is a positive integer, otherwise ``None``."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 1 else None


def _index_size(obj: Any) -> int:
    """Best-effort ``index_size`` of a retriever-like object."""
    try:
        return max(0, int(getattr(obj, "index_size", 0) or 0))
    except (TypeError, ValueError):
        return 0


def _fallback_analysis() -> QueryAnalysis:
    """Neutral Stage-1 result used if the classifier itself fails."""
    return QueryAnalysis(
        query_type=QueryType.FACTUAL,
        complexity_score=0.0,
        evidence_requirement="minimal",
        estimated_passages=1,
        confidence=0.3,
    )


def _fallback_budget(settings: Any) -> BudgetEstimate:
    """Minimum Stage-2 budget used if the estimator itself fails."""
    low = max(1, _safe_int(getattr(settings, "budget_min_tokens", _DEFAULT_BUDGET_MIN), _DEFAULT_BUDGET_MIN))
    high = max(low, _safe_int(getattr(settings, "budget_max_tokens", _DEFAULT_BUDGET_MAX), _DEFAULT_BUDGET_MAX))
    return BudgetEstimate(
        budget_tokens=low,
        budget_min=low,
        budget_max=high,
        adjustment=0.0,
        reason="fallback: budget estimator failed, using B_min",
    )


class ACWMPipeline:
    """The ACWM 8-stage retrieval + adaptive context-management pipeline."""

    def __init__(
        self,
        settings: ACWMSettings,
        embedding_service: Optional[EmbeddingService] = None,
        provider: Optional[Any] = None,
    ) -> None:
        self.settings = settings

        if embedding_service is not None:
            self.embedding_service = embedding_service
        else:
            self.embedding_service = EmbeddingService(
                model_name=str(
                    getattr(settings, "embedding_model", _DEFAULT_EMBEDDING_MODEL)
                    or _DEFAULT_EMBEDDING_MODEL
                )
            )

        self.vector_retriever = VectorRetriever(
            dimension=self._embedding_dimension(),
            store_path=getattr(settings, "resolved_vector_store_path", None),
        )
        self.lexical_retriever = LexicalRetriever()
        self.candidate_retriever = CandidateRetriever(
            self.embedding_service,
            self.vector_retriever,
            self.lexical_retriever,
            candidate_pool_size=max(
                1,
                _safe_int(
                    getattr(settings, "candidate_pool_size", _DEFAULT_CANDIDATE_POOL_SIZE),
                    _DEFAULT_CANDIDATE_POOL_SIZE,
                ),
            ),
        )
        self.query_analyzer = QueryAnalyzer(settings)
        self.budget_estimator = BudgetEstimator(settings)
        self.scorer = HybridScorer(settings=settings)
        self.selector = MMRSelector(settings=settings)
        self.compressor = ExtractiveCompressor()
        self.assembler = ContextAssembler()
        self.provider = provider if provider is not None else self._default_provider()

        self.is_initialized: bool = False
        self._chunks_lookup: Dict[str, Any] = {}
        self.index_timings: Dict[str, float] = {}

        logger.info(
            "ACWMPipeline ready (provider=%s, embedding_fallback=%s, pool=%d)",
            self._provider_name(),
            bool(getattr(self.embedding_service, "is_fallback", False)),
            self.candidate_retriever.candidate_pool_size,
        )

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    def _embedding_dimension(self) -> int:
        """Declared dimension of the active embedding service."""
        getter = getattr(self.embedding_service, "get_dimension", None)
        if callable(getter):
            try:
                dimension = int(getter())
                if dimension > 0:
                    return dimension
            except Exception:  # noqa: BLE001 - fall back to settings
                pass
        fallback = _safe_int(getattr(self.settings, "embedding_dimension", 0), 0)
        return fallback if fallback > 0 else 384

    def _provider_name(self) -> str:
        name = getattr(self.provider, "name", None)
        if name:
            return str(name)
        return type(self.provider).__name__

    def _default_provider(self) -> Any:
        """Build the configured provider.

        Imported lazily on purpose: ``app.generation.llm_interface`` imports
        ``app.acwm.schemas``, which triggers the ``app.acwm`` package
        ``__init__``. A module-level import here would therefore be circular
        whenever ``app.backend.main`` or ``app.generation`` is imported before
        ``app.acwm`` (e.g. the real ``python run.py backend`` entry point).
        """
        from app.generation.llm_interface import get_llm_provider

        return get_llm_provider(self.settings)

    # ------------------------------------------------------------------
    # Stage 3 index lifecycle
    # ------------------------------------------------------------------

    def initialize_retrieval(self, chunks: List[Chunk]) -> None:
        """Embed ``chunks`` and build the semantic + lexical indexes.

        Never raises: an empty corpus yields empty indexes and
        ``is_initialized=False``; embedding/FAISS failures degrade to a
        lexical-only (or empty) index so ``run`` stays usable.

        Measured stage durations (ms) are stored on ``self.index_timings``:
        ``embed_ms``, ``faiss_upsert_ms``, ``lexical_ms`` and the total
        ``index_build_ms``. The empty-corpus path records zeros.
        """
        index_started = time.perf_counter()
        self.index_timings = {
            "embed_ms": 0.0,
            "faiss_upsert_ms": 0.0,
            "lexical_ms": 0.0,
            "index_build_ms": 0.0,
        }

        try:
            chunk_list = [chunk for chunk in (chunks or [])]
        except TypeError:
            logger.warning("initialize_retrieval got a non-iterable corpus; ignoring.")
            chunk_list = []

        self._chunks_lookup = self._build_lookup(chunk_list)

        if not chunk_list:
            self._build_empty_indexes()
            self.is_initialized = False
            logger.info("ACWM retrieval initialized with an empty corpus (0 chunks).")
            return None

        texts = [str(_field(chunk, "text", "") or "") for chunk in chunk_list]

        embeddings = None
        embed_started = time.perf_counter()
        try:
            embeddings = self.embedding_service.embed_texts(texts)
        except Exception as exc:  # noqa: BLE001 - degrade to lexical-only
            logger.warning(
                "Embedding failed (%s); building a lexical-only index.", exc
            )
        embed_ms = (time.perf_counter() - embed_started) * 1000.0

        faiss_ms = 0.0
        if embeddings is not None:
            faiss_started = time.perf_counter()
            try:
                self.vector_retriever.build_from_chunks(chunk_list, embeddings)
            except Exception as exc:  # noqa: BLE001 - try a width-correct rebuild
                logger.warning(
                    "Vector index build failed (%s); retrying with the actual "
                    "embedding width.",
                    exc,
                )
                self._rebuild_vector_retriever(embeddings, chunk_list)
            faiss_ms = (time.perf_counter() - faiss_started) * 1000.0

        lexical_started = time.perf_counter()
        try:
            self.lexical_retriever.build_index(chunk_list)
        except Exception as exc:  # noqa: BLE001 - lexical retrieval is optional
            logger.warning("Lexical index build failed (%s).", exc)
        lexical_ms = (time.perf_counter() - lexical_started) * 1000.0

        self.index_timings = {
            "embed_ms": float(embed_ms),
            "faiss_upsert_ms": float(faiss_ms),
            "lexical_ms": float(lexical_ms),
            "index_build_ms": float((time.perf_counter() - index_started) * 1000.0),
        }

        self.is_initialized = True
        logger.info(
            "ACWM retrieval initialized: %d chunk(s), %d vector(s), %d lexical doc(s).",
            len(chunk_list),
            _index_size(self.vector_retriever),
            _index_size(self.lexical_retriever),
        )
        return None

    def _build_empty_indexes(self) -> None:
        """Build zero-length semantic + lexical indexes."""
        try:
            self.vector_retriever.build_from_chunks(
                [], self.embedding_service.embed_texts([])
            )
        except Exception as exc:  # noqa: BLE001 - an empty index is optional
            logger.debug("Empty vector index could not be built (%s).", exc)
        try:
            self.lexical_retriever.build_index([])
        except Exception as exc:  # noqa: BLE001
            logger.debug("Empty lexical index could not be built (%s).", exc)

    def _rebuild_vector_retriever(self, embeddings: Any, chunk_list: List[Any]) -> None:
        """Recreate the vector retriever at the encoder's actual width."""
        shape = getattr(embeddings, "shape", None)
        width: Optional[int] = None
        try:
            if shape is not None and len(shape) == 2:
                width = int(shape[1])
        except (TypeError, ValueError):
            width = None
        if width is None or width <= 0:
            logger.warning("Cannot rebuild vector index: unknown embedding width.")
            return
        try:
            retriever = VectorRetriever(
                dimension=width,
                store_path=getattr(self.settings, "resolved_vector_store_path", None),
            )
            retriever.build_from_chunks(chunk_list, embeddings)
        except Exception as exc:  # noqa: BLE001 - lexical-only is still usable
            logger.warning("Vector index rebuild failed (%s).", exc)
            return
        self.vector_retriever = retriever
        if hasattr(self.candidate_retriever, "vector_retriever"):
            self.candidate_retriever.vector_retriever = retriever
        logger.info("Vector index rebuilt at dimension %d.", width)

    @staticmethod
    def _build_lookup(chunks: List[Any]) -> Dict[str, Any]:
        """``chunk_id -> chunk`` map accepting ``Chunk`` objects and dicts."""
        lookup: Dict[str, Any] = {}
        for chunk in chunks or []:
            chunk_id = _field(chunk, "chunk_id", None)
            if chunk_id is None:
                continue
            lookup[str(chunk_id)] = chunk
        return lookup

    # ------------------------------------------------------------------
    # Stage 8 driver
    # ------------------------------------------------------------------

    def run(
        self,
        query: str,
        chunks_lookup: Mapping[str, Chunk],
        skip_generation: bool = False,
        budget_override: Optional[int] = None,
        candidate_pool_size: Optional[int] = None,
    ) -> PipelineResult:
        """Execute all eight ACWM stages and return a ``PipelineResult``.

        ``budget_override`` / ``candidate_pool_size`` are experimental per-call
        overrides (positive integers only). They never mutate the configured
        pipeline state and are recorded in ``metadata``; when omitted the run
        matches the default adaptive behaviour.
        """
        timer = PipelineTimer()
        query_text = self._coerce_query(query)
        lookup = self._merged_lookup(chunks_lookup)
        self._maybe_initialize(lookup)

        with timer.time("query_analysis"):
            analysis = self._analyze(query_text)

        with timer.time("adaptive_context_budget"):
            budget_estimate = self._estimate_budget(analysis, query_text)

        effective_budget_override = _positive_int(budget_override)
        budget_overridden = False
        original_budget_tokens: Optional[int] = None
        if effective_budget_override is not None:
            original_budget_tokens = max(1, _safe_int(budget_estimate.budget_tokens, 1))
            budget_estimate = BudgetEstimate(
                budget_tokens=effective_budget_override,
                budget_min=budget_estimate.budget_min,
                budget_max=budget_estimate.budget_max,
                adjustment=budget_estimate.adjustment,
                reason="experimental budget override: {override} (estimated {estimated})".format(
                    override=effective_budget_override,
                    estimated=original_budget_tokens,
                ),
            )
            budget_overridden = True
        budget_tokens = max(1, _safe_int(budget_estimate.budget_tokens, 1))

        effective_pool_override = _positive_int(candidate_pool_size)
        with timer.time("over_provisioned_retrieval"):
            candidates = self._retrieve_candidates(
                query_text, lookup, pool_size=effective_pool_override
            )

        with timer.time("hybrid_relevance_ranking"):
            scored_passages = self._score_candidates(candidates, query_text)

        with timer.time("mmr_diversity_selection"):
            selection_result = self._select(scored_passages, budget_tokens)

        with timer.time("budget_check"):
            over_budget = _safe_int(selection_result.total_tokens) > budget_tokens
            self._log_budget_check(selection_result, budget_tokens, over_budget)

        with timer.time("conditional_extractive_compression"):
            compression_result, compressed_passages = self._compress(
                selection_result.selected_passages, query_text, budget_tokens
            )

        with timer.time("context_assembly_generation"):
            assembled_context, answer = self._assemble_and_generate(
                compressed_passages,
                query_text,
                budget_tokens,
                bool(skip_generation),
            )

        metadata = self._build_metadata(
            analysis=analysis,
            budget_estimate=budget_estimate,
            candidates=candidates,
            selection=selection_result,
            compression=compression_result,
            assembled=assembled_context,
            over_budget=over_budget,
            skip_generation=bool(skip_generation),
            answer=answer,
            budget_overridden=budget_overridden,
            budget_override=effective_budget_override,
            budget_estimate_budget_tokens=original_budget_tokens,
            candidate_pool_override=effective_pool_override,
        )

        result = PipelineResult(
            query=query_text,
            query_analysis=analysis,
            budget_estimate=budget_estimate,
            scored_passages=scored_passages,
            selection_result=selection_result,
            compression_result=compression_result,
            assembled_context=assembled_context,
            answer=answer,
            timing=timer.as_dict(),
            metadata=metadata,
        )
        logger.info(
            "ACWM run complete: query_type=%s, candidates=%d, selected=%d, "
            "context_tokens=%d/%d, compressed=%s",
            metadata.get("query_type"),
            metadata.get("candidate_count", 0),
            metadata.get("selected_count", 0),
            assembled_context.total_tokens,
            budget_tokens,
            metadata.get("compressed"),
        )
        return result

    # ------------------------------------------------------------------
    # Stage implementations (all defensive: they never raise)
    # ------------------------------------------------------------------

    @staticmethod
    def _coerce_query(query: Any) -> str:
        if isinstance(query, str):
            return query
        if query is None:
            return ""
        try:
            return str(query)
        except Exception:  # noqa: BLE001 - never fail on a weird query object
            return ""

    def _merged_lookup(self, chunks_lookup: Optional[Mapping[str, Chunk]]) -> Dict[str, Any]:
        """Merge the caller's lookup over the corpus remembered at init time."""
        merged: Dict[str, Any] = {}
        for chunk_id, chunk in (self._chunks_lookup or {}).items():
            merged[str(chunk_id)] = chunk
        if chunks_lookup:
            try:
                items = list(chunks_lookup.items())
            except Exception:  # noqa: BLE001 - not a mapping after all
                logger.warning("chunks_lookup is not a mapping; ignoring it.")
                items = []
            for chunk_id, chunk in items:
                if chunk_id is None:
                    continue
                merged[str(chunk_id)] = chunk
        return merged

    def _maybe_initialize(self, lookup: Mapping[str, Any]) -> None:
        """Lazily build the indexes when a non-empty lookup arrives uninitialized."""
        if not lookup:
            return
        if not self.is_initialized or _index_size(self.lexical_retriever) == 0:
            logger.info(
                "Retrieval not initialized; lazily indexing %d chunk(s) from the "
                "provided lookup.",
                len(lookup),
            )
            self.initialize_retrieval(list(lookup.values()))

    def _analyze(self, query_text: str) -> QueryAnalysis:
        try:
            return self.query_analyzer.analyze(query_text)
        except Exception as exc:  # noqa: BLE001 - contract must hold
            logger.warning("Query analysis failed (%s); using factual fallback.", exc)
            return _fallback_analysis()

    def _estimate_budget(self, analysis: QueryAnalysis, query_text: str) -> BudgetEstimate:
        try:
            return self.budget_estimator.estimate(analysis, query=query_text)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Budget estimation failed (%s); using B_min.", exc)
            return _fallback_budget(self.settings)

    def _retrieve_candidates(
        self,
        query_text: str,
        lookup: Mapping[str, Any],
        pool_size: Optional[int] = None,
    ) -> List[Any]:
        if not lookup:
            return []
        try:
            # ``CandidateRetriever`` already caps ``k`` at the index size and
            # returns ``[]`` for empty indexes, so no local gate is applied here
            # (that keeps injected/overridden retrievers working in tests).
            if pool_size is None:
                # Keep the exact 2-argument call for existing callers/doubles.
                return list(self.candidate_retriever.retrieve_candidates(query_text, lookup))
            return list(
                self.candidate_retriever.retrieve_candidates(
                    query_text, lookup, pool_size=pool_size
                )
            )
        except Exception as exc:  # noqa: BLE001 - no candidates rather than a crash
            logger.warning("Candidate retrieval failed (%s); using no candidates.", exc)
            return []

    def _score_candidates(self, candidates: List[Any], query_text: str) -> List[ScoredPassage]:
        if not candidates:
            return []
        try:
            return list(self.scorer.score_candidates(candidates, query_text))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Hybrid scoring failed (%s); using no passages.", exc)
            return []

    def _similarity_source(self) -> Optional[Any]:
        """Object exposing ``pairwise_similarity`` for MMR (store preferred)."""
        store = getattr(self.vector_retriever, "store", None)
        if store is not None and callable(getattr(store, "pairwise_similarity", None)):
            return store
        if callable(getattr(self.vector_retriever, "pairwise_similarity", None)):
            return self.vector_retriever
        return None

    def _select(
        self, scored_passages: List[ScoredPassage], budget_tokens: int
    ) -> SelectionResult:
        if not scored_passages:
            return SelectionResult(
                selected_passages=[],
                mmr_scores={},
                redundancy_penalties={},
                total_tokens=0,
                budget_tokens=int(budget_tokens),
            )
        try:
            return self.selector.select(
                scored_passages,
                budget_tokens,
                vector_store=self._similarity_source(),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("MMR selection failed (%s); selecting nothing.", exc)
            return SelectionResult(
                selected_passages=[],
                mmr_scores={},
                redundancy_penalties={},
                total_tokens=0,
                budget_tokens=int(budget_tokens),
            )

    @staticmethod
    def _log_budget_check(
        selection: SelectionResult, budget_tokens: int, over_budget: bool
    ) -> None:
        """Stage-6 check: does the selection exceed ``B(q)`` (Stage 7's trigger)?"""
        total = _safe_int(selection.total_tokens)
        logger.info(
            "Budget check: selected tokens %d vs budget %d -> %s",
            total,
            budget_tokens,
            "OVER budget (compression will run)" if over_budget else "within budget",
        )

    def _compress(
        self, passages: List[ScoredPassage], query_text: str, budget_tokens: int
    ):
        if not passages:
            return (
                CompressionResult(
                    was_compressed=False,
                    original_tokens=0,
                    compressed_tokens=0,
                    compression_ratio=1.0,
                    retained_sentences=[],
                    removed_sentences=[],
                    removed_count=0,
                ),
                [],
            )
        try:
            return self.compressor.compress(passages, query_text, budget_tokens)
        except Exception as exc:  # noqa: BLE001 - fall back to the raw selection
            logger.warning(
                "Compression failed (%s); passing selected passages through.", exc
            )
            total = sum(max(0, _safe_int(getattr(p, "token_count", 0))) for p in passages)
            return (
                CompressionResult(
                    was_compressed=False,
                    original_tokens=int(total),
                    compressed_tokens=int(total),
                    compression_ratio=1.0,
                    retained_sentences=[],
                    removed_sentences=[],
                    removed_count=0,
                ),
                list(passages),
            )

    def _assemble_and_generate(
        self,
        passages: List[ScoredPassage],
        query_text: str,
        budget_tokens: int,
        skip_generation: bool,
    ):
        try:
            assembled = self.assembler.assemble(passages, query_text, budget_tokens)
        except Exception as exc:  # noqa: BLE001 - empty context instead of a crash
            logger.warning("Context assembly failed (%s); using empty context.", exc)
            assembled = AssembledContext(
                context_text="",
                total_tokens=0,
                passages=[],
                original_order=[],
                query=query_text,
                budget_tokens=int(budget_tokens),
            )

        answer: Optional[Answer] = None
        if skip_generation or not passages or not assembled.context_text.strip():
            if not skip_generation:
                logger.info(
                    "Generation skipped: no context available for the model."
                )
            return assembled, answer

        try:
            prompt = self.assembler.build_prompt(assembled.context_text, query_text)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Prompt assembly failed (%s); generation skipped.", exc)
            return assembled, None

        try:
            answer = self.provider.generate(
                prompt=prompt,
                query=query_text,
                context=assembled.context_text,
            )
        except Exception as exc:  # noqa: BLE001 - provider errors must not crash run
            logger.warning("LLM generation failed (%s); returning no answer.", exc)
            answer = None
        return assembled, answer

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def _build_metadata(
        self,
        analysis: QueryAnalysis,
        budget_estimate: BudgetEstimate,
        candidates: List[Any],
        selection: SelectionResult,
        compression: CompressionResult,
        assembled: AssembledContext,
        over_budget: bool,
        skip_generation: bool,
        answer: Optional[Answer],
        budget_overridden: bool = False,
        budget_override: Optional[int] = None,
        budget_estimate_budget_tokens: Optional[int] = None,
        candidate_pool_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        query_type = getattr(analysis, "query_type", QueryType.FACTUAL)
        query_type_value = getattr(query_type, "value", str(query_type))
        metadata: Dict[str, Any] = {
            "candidate_count": len(candidates),
            "selected_count": len(selection.selected_passages),
            "context_passage_count": len(assembled.passages),
            "budget_tokens": int(budget_estimate.budget_tokens),
            "budget_min": int(budget_estimate.budget_min),
            "budget_max": int(budget_estimate.budget_max),
            "selection_tokens": _safe_int(selection.total_tokens),
            "over_budget": bool(over_budget),
            "compressed": bool(compression.was_compressed),
            "compression_ratio": float(compression.compression_ratio),
            "context_tokens": _safe_int(assembled.total_tokens),
            "embedding_fallback": bool(getattr(self.embedding_service, "is_fallback", False)),
            "provider": self._provider_name(),
            "query_type": str(query_type_value),
            "complexity_score": float(getattr(analysis, "complexity_score", 0.0)),
            "confidence": float(getattr(analysis, "confidence", 0.0)),
            "mmr_lambda": float(getattr(self.selector, "lambda_param", 0.5)),
            "candidate_pool_size": int(
                getattr(self.candidate_retriever, "candidate_pool_size", 0) or 0
            ),
            "vector_index_size": _index_size(self.vector_retriever),
            "lexical_index_size": _index_size(self.lexical_retriever),
            "retrieval_initialized": bool(self.is_initialized),
            "skip_generation": bool(skip_generation),
            "generated": answer is not None,
            # Experimental per-query overrides are always reported honestly.
            "budget_overridden": bool(budget_overridden),
        }
        if budget_override is not None:
            metadata["budget_override"] = int(budget_override)
        if budget_estimate_budget_tokens is not None:
            metadata["budget_estimate_budget_tokens"] = int(budget_estimate_budget_tokens)
        if candidate_pool_override is not None:
            metadata["candidate_pool_override"] = int(candidate_pool_override)
        return metadata
