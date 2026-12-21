"""
Shared contract, result schema and helpers for the ACWM evaluation baselines.

Every baseline in ``app.baselines`` answers the same question against the same
already-initialised :class:`~app.acwm.pipeline.ACWMPipeline`:

    result = baseline.run(query, chunks_lookup, skip_generation=False)

and returns a :class:`BaselineResult`. The comparison is therefore *fair by
construction*: all methods share one corpus, one embedding service, one vector
index, one lexical index and one LLM provider. Baselines never call
``initialize_retrieval`` and never mutate pipeline/retriever/scorer state.

Field semantics
---------------
``passages`` / ``passage_ids`` / ``context_text`` / ``context_tokens`` describe
the **final** context that would be (or was) sent to the LLM, i.e. after
document-order assembly. ``retrieved_ids`` is the method's own retrieval
ranking **before** that document-order reorder (top first) and is the sequence
``Recall@5`` is computed from. ``retrieved_scores`` mirrors it as a mapping.

``metadata`` always contains ``embedding_fallback`` (bool), ``is_mock`` (bool),
``provider`` (str) and ``latency_ms`` (float). ``is_mock`` refers to the **LLM**
provider only; ``embedding_fallback`` refers to the embedding backend. Both flags
exist so no consumer can mistake placeholder numbers for scientific results.

Latency is wall-clock ``time.perf_counter()`` around the method's own work, in
milliseconds.

Python 3.9.6: ``Optional``/``Any``/``Dict``/``List``/``Mapping`` from
``typing``; no PEP 604 unions; no lowercase builtin generics.
"""

import time
from abc import ABC, abstractmethod
from collections.abc import Mapping as _MappingABC
from typing import Any, Dict, List, Mapping, Optional

from pydantic import BaseModel, Field

from app.acwm.assembly import ContextAssembler
from app.acwm.schemas import Answer, AssembledContext, ScoredPassage

__all__ = [
    "BaselineResult",
    "BaseBaseline",
    "document_order",
    "generate_answer",
    "passage_from_chunk",
    "provider_name",
    "provider_is_mock",
    "embedding_fallback_of",
    "count_text_tokens",
    "new_timer",
    "elapsed_ms",
]

#: Module-level assembler: stateless (token counter is a lazily shared
#: singleton), so one instance can safely be reused by every baseline.
_ASSEMBLER = ContextAssembler()


# ---------------------------------------------------------------------------
# Result contract
# ---------------------------------------------------------------------------


class BaselineResult(BaseModel):
    """One baseline's answer for one query (locked Phase-6 contract)."""

    method: str
    query: str
    passages: List[ScoredPassage] = Field(default_factory=list)
    passage_ids: List[str] = Field(default_factory=list)
    context_text: str = ""
    context_tokens: int = 0
    answer: Optional[Answer] = None
    retrieved_ids: List[str] = Field(default_factory=list)
    retrieved_scores: Dict[str, float] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0


# ---------------------------------------------------------------------------
# Small generic helpers
# ---------------------------------------------------------------------------


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from an object attribute or a mapping (no exceptions)."""
    try:
        value = getattr(obj, name, None)
    except Exception:  # noqa: BLE001 - exotic objects must not break evaluation
        value = None
    if value is not None:
        return value
    if isinstance(obj, _MappingABC):
        try:
            return obj.get(name, default)
        except Exception:  # noqa: BLE001
            return default
    return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def new_timer() -> float:
    """Start a wall-clock timer (``time.perf_counter`` seconds)."""
    return time.perf_counter()


def elapsed_ms(started: float) -> float:
    """Milliseconds elapsed since ``started`` (never negative)."""
    try:
        return max(0.0, (time.perf_counter() - float(started)) * 1000.0)
    except (TypeError, ValueError):
        return 0.0


def count_text_tokens(text: str) -> int:
    """Token count using the project's counter (with its word-estimate fallback)."""
    return int(_ASSEMBLER.count_tokens(str(text or "")))


# ---------------------------------------------------------------------------
# Provider / embedding introspection
# ---------------------------------------------------------------------------


def provider_name(provider: Any) -> str:
    """Stable display name of an LLM provider (``"none"`` when absent)."""
    if provider is None:
        return "none"
    name = getattr(provider, "name", None)
    if name:
        return str(name)
    return type(provider).__name__


def provider_is_mock(provider: Any) -> bool:
    """``True`` when the LLM provider is the deterministic offline mock."""
    if provider is None:
        return True
    explicit = getattr(provider, "is_mock", None)
    if isinstance(explicit, bool) and explicit:
        return True
    return provider_name(provider).strip().lower() == "mock"


def embedding_fallback_of(pipeline: Any) -> bool:
    """``True`` when the pipeline's embeddings are the hash fallback."""
    service = getattr(pipeline, "embedding_service", None)
    flag = getattr(service, "is_fallback", None)
    if flag is None:
        flag = getattr(service, "is_mock", None)
    return bool(flag)


# ---------------------------------------------------------------------------
# Passage / assembly helpers
# ---------------------------------------------------------------------------


def passage_from_chunk(
    chunk: Any,
    semantic_sim: float = 0.0,
    lexical_rel: float = 0.0,
    hybrid_score: Optional[float] = None,
) -> ScoredPassage:
    """Convert a ``Chunk``-like object (or dict) into a ``ScoredPassage``."""
    text = str(_field(chunk, "text", "") or "")
    tokens = _safe_int(_field(chunk, "token_count", 0))
    if tokens <= 0:
        tokens = count_text_tokens(text)
    page = _field(chunk, "page_num", None)
    if page is None:
        page = _field(chunk, "page", None)
    semantic = _safe_float(semantic_sim)
    lexical = _safe_float(lexical_rel)
    hybrid = semantic if hybrid_score is None else _safe_float(hybrid_score)
    return ScoredPassage(
        chunk_id=str(_field(chunk, "chunk_id", "") or ""),
        text=text,
        doc_id=str(_field(chunk, "doc_id", "") or ""),
        doc_filename=str(_field(chunk, "doc_filename", "") or ""),
        page_num=None if page is None else _safe_int(page),
        position=_safe_int(_field(chunk, "position", 0)),
        token_count=int(tokens),
        semantic_sim=semantic,
        lexical_rel=lexical,
        hybrid_score=hybrid,
    )


def _assemble(
    passages: List[ScoredPassage], query: str, budget_tokens: int = 0
) -> AssembledContext:
    """Document-order assembly via :class:`ContextAssembler` (never raises)."""
    try:
        return _ASSEMBLER.assemble(list(passages or []), str(query or ""), budget_tokens)
    except Exception:  # noqa: BLE001 - assembly is deterministic, but be safe
        return AssembledContext(
            context_text="",
            total_tokens=0,
            passages=[],
            original_order=[],
            query=str(query or ""),
            budget_tokens=_safe_int(budget_tokens),
        )


def document_order(passages: List[ScoredPassage]) -> List[ScoredPassage]:
    """Reorder ``passages`` into original document order (Stage-8 ordering)."""
    return list(_assemble(list(passages or []), "", 0).passages)


def generate_answer(
    pipeline: Any,
    assembled: AssembledContext,
    query: str,
    skip_generation: bool,
) -> Optional[Answer]:
    """Generate an answer for ``assembled`` via ``pipeline.provider``.

    Never raises: a missing provider, an empty context, a prompt-building
    failure or a provider exception all yield ``None``.
    """
    if skip_generation:
        return None
    if assembled is None:
        return None
    context_text = str(getattr(assembled, "context_text", "") or "")
    if not context_text.strip():
        return None

    provider = getattr(pipeline, "provider", None)
    if provider is None or not callable(getattr(provider, "generate", None)):
        return None

    assembler = getattr(pipeline, "assembler", None)
    builder = getattr(assembler, "build_prompt", None)
    if not callable(builder):
        return None
    try:
        prompt = builder(context_text, str(query or ""))
    except Exception:  # noqa: BLE001
        return None

    try:
        answer = provider.generate(
            prompt=prompt, query=str(query or ""), context=context_text
        )
    except Exception:  # noqa: BLE001 - provider errors must not break evaluation
        return None
    if isinstance(answer, Answer):
        return answer
    if isinstance(answer, _MappingABC):
        try:
            return Answer.model_validate(dict(answer))
        except Exception:  # noqa: BLE001 - non-conforming payload -> no answer
            return None
    return None


# ---------------------------------------------------------------------------
# Abstract baseline
# ---------------------------------------------------------------------------


class BaseBaseline(ABC):
    """Common behaviour for every evaluation baseline."""

    name: str = "base"

    def __init__(
        self,
        settings: Any,
        pipeline: Any,
        provider: Optional[Any] = None,
    ) -> None:
        self.settings = settings
        self.pipeline = pipeline
        self.provider = provider if provider is not None else getattr(pipeline, "provider", None)

    # -- contract -------------------------------------------------------
    @abstractmethod
    def run(
        self,
        query: str,
        chunks_lookup: Mapping[str, Any],
        skip_generation: bool = False,
    ) -> BaselineResult:
        """Execute the baseline and return its :class:`BaselineResult`."""
        raise NotImplementedError

    # -- shared helpers -------------------------------------------------
    def embedding_fallback(self) -> bool:
        """``True`` when the shared embeddings are the deterministic fallback."""
        return embedding_fallback_of(self.pipeline)

    def is_mock(self) -> bool:
        """``True`` when the LLM provider is the offline mock."""
        return provider_is_mock(self.provider)

    def base_metadata(self) -> Dict[str, Any]:
        """Mandatory provenance flags shared by every baseline."""
        return {
            "embedding_fallback": bool(self.embedding_fallback()),
            "is_mock": bool(self.is_mock()),
            "provider": provider_name(self.provider),
        }

    @staticmethod
    def assemble(
        passages: List[ScoredPassage], query: str, budget_tokens: int = 0
    ) -> AssembledContext:
        """Document-order assembly through the shared ``ContextAssembler``."""
        return _assemble(passages, query, budget_tokens)

    def make_result(
        self,
        method: str,
        query: str,
        assembled: AssembledContext,
        retrieved_ids: List[str],
        retrieved_scores: Optional[Dict[str, float]],
        answer: Optional[Answer],
        latency_ms: float,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> BaselineResult:
        """Build a :class:`BaselineResult` from an assembled context."""
        metadata = self.base_metadata()
        if extra_metadata:
            metadata.update(extra_metadata)
        metadata["latency_ms"] = float(latency_ms)

        passages = list(getattr(assembled, "passages", []) or [])
        passage_ids = [
            str(pid) for pid in (getattr(assembled, "original_order", None) or [])
        ]
        if len(passage_ids) != len(passages):
            passage_ids = [str(getattr(p, "chunk_id", "") or "") for p in passages]

        return BaselineResult(
            method=str(method),
            query=str(query or ""),
            passages=passages,
            passage_ids=passage_ids,
            context_text=str(getattr(assembled, "context_text", "") or ""),
            context_tokens=_safe_int(getattr(assembled, "total_tokens", 0)),
            answer=answer,
            retrieved_ids=[str(pid) for pid in (retrieved_ids or [])],
            retrieved_scores={
                str(key): float(value)
                for key, value in (retrieved_scores or {}).items()
            },
            metadata=metadata,
            latency_ms=float(latency_ms),
        )
