"""Deterministic corpus fingerprinting for retrieval-index reuse.

The fingerprint captures the *content identity* of the corpus (document ids,
file hashes, chunk counts) plus the settings that affect chunking/embedding.
It deliberately ignores iteration order, timestamps and absolute paths so the
same corpus always produces the same digest.

Python 3.9.6 compatible.
"""

import hashlib
import json
from typing import Any, List, Tuple

__all__ = ["compute_corpus_fingerprint"]


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Read *name* from a mapping or object."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    getter = getattr(obj, "get", None)
    if callable(getter) and not hasattr(obj, name):
        try:
            return getter(name, default)
        except Exception:  # noqa: BLE001
            return default
    return getattr(obj, name, default)


def _doc_entries(doc_infos: Any) -> List[Tuple[str, str, int]]:
    entries: List[Tuple[str, str, int]] = []
    try:
        iterable = list(doc_infos or [])
    except TypeError:
        iterable = []
    for info in iterable:
        doc_id = str(_field(info, "doc_id", "") or "")
        file_hash = str(_field(info, "file_hash", "") or "")
        try:
            num_chunks = int(_field(info, "num_chunks", 0) or 0)
        except (TypeError, ValueError):
            num_chunks = 0
        entries.append((doc_id, file_hash, num_chunks))
    entries.sort()
    return entries


def _chunk_count(chunks: Any) -> int:
    try:
        return len(chunks or [])
    except TypeError:
        return 0


def compute_corpus_fingerprint(doc_infos: Any, chunks: Any, settings: Any) -> str:
    """Return a stable sha256 hex digest of the corpus + indexing settings.

    Parameters
    ----------
    doc_infos:
        Iterable of ``DocumentInfo`` objects or dict-like records.  Only
        ``doc_id``, ``file_hash`` and ``num_chunks`` are considered.
    chunks:
        The full chunk collection; only its length is part of the digest.
    settings:
        Object/mapping exposing ``embedding_model``, ``embedding_dimension``,
        ``chunk_size`` and ``chunk_overlap``.
    """
    payload = {
        "documents": _doc_entries(doc_infos),
        "num_chunks": _chunk_count(chunks),
        "settings": {
            "embedding_model": str(
                _field(settings, "embedding_model", "") or ""
            ),
            "embedding_dimension": _field(settings, "embedding_dimension", 0),
            "chunk_size": _field(settings, "chunk_size", 0),
            "chunk_overlap": _field(settings, "chunk_overlap", 0),
        },
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
