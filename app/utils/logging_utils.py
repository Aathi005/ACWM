"""
Logging utilities for the ACWM project.

Provides:
  - ``setup_logging()`` – configure the root *and* ``acwm`` loggers.
  - ``get_logger(name)`` – convenience wrapper for child loggers.
  - ``TimingContext`` – context manager that records elapsed wall‑clock time.
  - ``PipelineTimer`` – tracks per‑stage timings for the full ACWM pipeline.
"""

from __future__ import annotations

import logging
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Generator, List, Literal, Optional, Union

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_LOG_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(name)-28s | %(message)s"
)
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

PipelineStage = Literal[
    "query_analysis",
    "adaptive_context_budget",
    "over_provisioned_retrieval",
    "hybrid_relevance_ranking",
    "mmr_diversity_selection",
    "budget_check",
    "conditional_extractive_compression",
    "context_assembly_generation",
]

PIPELINE_STAGES: List[PipelineStage] = [
    "query_analysis",
    "adaptive_context_budget",
    "over_provisioned_retrieval",
    "hybrid_relevance_ranking",
    "mmr_diversity_selection",
    "budget_check",
    "conditional_extractive_compression",
    "context_assembly_generation",
]


# ---------------------------------------------------------------------------
# Logger setup
# ---------------------------------------------------------------------------

_LOGGING_CONFIGURED = False


def setup_logging(
    level: Union[int, str] = logging.INFO,
    log_file: Optional[str] = None,
) -> None:
    """Configure the root logger **and** the ``acwm`` logger.

    Parameters
    ----------
    level:
        Minimum severity (e.g. ``logging.DEBUG``).  Accepts int or the
        standard string names (``"DEBUG"``, ``"INFO"``, …).
    log_file:
        If given, a ``FileHandler`` is added that writes to this path.
    """
    global _LOGGING_CONFIGURED  # noqa: PLW0603

    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)

    # ---- root logger ----
    root = logging.getLogger()
    root.setLevel(level)

    # Avoid duplicate handlers on repeated calls
    if not _LOGGING_CONFIGURED:
        formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

        console = logging.StreamHandler(sys.stdout)
        console.setLevel(level)
        console.setFormatter(formatter)
        root.addHandler(console)

        if log_file:
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setLevel(level)
            fh.setFormatter(formatter)
            root.addHandler(fh)

        # ---- acwm logger (inherits root handlers) ----
        acwm_logger = logging.getLogger("acwm")
        acwm_logger.setLevel(level)

        _LOGGING_CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the ``acwm`` namespace.

    Example::

        logger = get_logger("retrieval.bm25")  # → "acwm.retrieval.bm25"
    """
    if not name.startswith("acwm"):
        name = f"acwm.{name}"
    return logging.getLogger(name)


# ---------------------------------------------------------------------------
# TimingContext
# ---------------------------------------------------------------------------

@dataclass
class TimingResult:
    """Immutable record of a single timed span."""

    label: str
    elapsed_seconds: float

    @property
    def elapsed_ms(self) -> float:
        """Elapsed time in milliseconds."""
        return self.elapsed_seconds * 1_000.0

    def __repr__(self) -> str:
        return f"TimingResult(label={self.label!r}, elapsed={self.elapsed_ms:.2f}ms)"


class TimingContext:
    """Context manager that records wall‑clock elapsed time.

    Usage::

        timer = TimingContext("over_provisioned_retrieval")
        with timer:
            do_retrieval()
        print(timer.result)  # TimingResult(label='over_provisioned_retrieval', elapsed=12.34ms)
    """

    def __init__(self, label: str = "unnamed") -> None:
        self.label = label
        self._start: float = 0.0
        self._end: float = 0.0
        self._result: Optional[TimingResult] = None

    def __enter__(self) -> "TimingContext":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self._end = time.perf_counter()
        self._result = TimingResult(
            label=self.label,
            elapsed_seconds=self._end - self._start,
        )
        logger = get_logger("timing")
        logger.debug(
            "⏱  %s completed in %.2f ms",
            self.label,
            self._result.elapsed_ms,
        )

    @property
    def result(self) -> Optional[TimingResult]:
        """Available after the context exits."""
        return self._result

    @property
    def elapsed_seconds(self) -> float:
        if self._result is None:
            return 0.0
        return self._result.elapsed_seconds


# ---------------------------------------------------------------------------
# PipelineTimer
# ---------------------------------------------------------------------------

class PipelineTimer:
    """Track per‑stage timings for the full ACWM pipeline.

    Stages (in order):
        query_analysis → adaptive_context_budget →
        over_provisioned_retrieval → hybrid_relevance_ranking →
        mmr_diversity_selection → budget_check →
        conditional_extractive_compression → context_assembly_generation

    Usage::

        pt = PipelineTimer()
        with pt.time("over_provisioned_retrieval"):
            passages = retrieve(query)
        with pt.time("hybrid_relevance_ranking"):
            ranked = rank(passages)
        pt.summary()
    """

    def __init__(self) -> None:
        self._timings: Dict[str, TimingResult] = {}
        self._order: List[str] = []
        self._logger = get_logger("pipeline_timer")

    # -- public API ---------------------------------------------------------

    @contextmanager
    def time(self, stage: PipelineStage) -> Generator[TimingContext, None, None]:
        """Context manager that records *stage* timing.

        Parameters
        ----------
        stage:
            One of the recognised :data:`PIPELINE_STAGES`.
        """
        ctx = TimingContext(label=stage)
        with ctx:
            yield ctx
        if ctx.result is not None:
            self._timings[stage] = ctx.result
            if stage not in self._order:
                self._order.append(stage)

    def record(self, stage: PipelineStage, elapsed_seconds: float) -> None:
        """Manually record a timing for *stage* (useful for async work)."""
        result = TimingResult(label=stage, elapsed_seconds=elapsed_seconds)
        self._timings[stage] = result
        if stage not in self._order:
            self._order.append(stage)

    def get(self, stage: PipelineStage) -> Optional[TimingResult]:
        """Return the :class:`TimingResult` for *stage*, or ``None``."""
        return self._timings.get(stage)

    @property
    def total_seconds(self) -> float:
        """Sum of all recorded stage durations."""
        return sum(r.elapsed_seconds for r in self._timings.values())

    @property
    def total_ms(self) -> float:
        return self.total_seconds * 1_000.0

    @property
    def stages_completed(self) -> List[str]:
        """Stage names in the order they were recorded."""
        return list(self._order)

    def as_dict(self) -> Dict[str, float]:
        """Return ``{stage: elapsed_ms}`` for every recorded stage."""
        return {
            stage: self._timings[stage].elapsed_ms
            for stage in self._order
            if stage in self._timings
        }

    def summary(self, log: bool = True) -> str:
        """Human‑readable summary table.

        Parameters
        ----------
        log:
            If *True* (default), also emit the summary via the logger.
        """
        lines: List[str] = ["", "┌─── ACWM Pipeline Timing Summary ────────────────────┐"]
        for stage in PIPELINE_STAGES:
            result = self._timings.get(stage)
            if result is not None:
                pct = (
                    (result.elapsed_seconds / self.total_seconds * 100)
                    if self.total_seconds > 0
                    else 0.0
                )
                lines.append(
                    f"│  {stage:<22s}  {result.elapsed_ms:>8.2f} ms  "
                    f"({pct:>5.1f}%)  │"
                )
            else:
                lines.append(f"│  {stage:<22s}  {'—':>8s}        {'':>7s}│")
        lines.append(f"├─────────────────────────────────────────────────────┤")
        lines.append(
            f"│  {'TOTAL':<22s}  {self.total_ms:>8.2f} ms  "
            f"({'100.0':>5s}%)  │"
        )
        lines.append("└─────────────────────────────────────────────────────┘")
        text = "\n".join(lines)
        if log:
            self._logger.info(text)
        return text

    def reset(self) -> None:
        """Clear all recorded timings."""
        self._timings.clear()
        self._order.clear()

    def __repr__(self) -> str:
        recorded = ", ".join(
            f"{s}={self._timings[s].elapsed_ms:.1f}ms" for s in self._order
        )
        return f"PipelineTimer({recorded})"
