"""
Token-aware text chunking module.

Splits an ``ExtractedDocument`` into overlapping ``Chunk`` objects whose size
is measured in *tokens*.  When ``tiktoken`` is available the tokeniser from
the ``cl100k_base`` encoding is used; otherwise a simple word-based
approximation (1 token ≈ 0.75 words → 1 word ≈ 1.33 tokens) is applied.

Default parameters follow the ACWM paper spec:
  • chunk_size  = 512 tokens
  • chunk_overlap = 64 tokens
"""

from __future__ import annotations

import uuid
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from app.ingestion.text_extractor import ExtractedDocument, safe_filename


# ---------------------------------------------------------------------------
# Pydantic data model
# ---------------------------------------------------------------------------

class Chunk(BaseModel):
    """A single chunk of text derived from a document."""
    chunk_id: str
    doc_id: str
    doc_filename: str
    text: str
    page_num: Optional[int] = None
    position: int          # 0-based index among all chunks for this document
    token_count: int


# ---------------------------------------------------------------------------
# Lightweight tokeniser helpers
# ---------------------------------------------------------------------------

class _TokenHelper:
    """Thin wrapper around tiktoken (preferred) or a word-count heuristic."""

    def __init__(self) -> None:
        self._encoder: Optional[object] = None
        self._use_tiktoken: bool = False
        try:
            import tiktoken  # type: ignore[import-untyped]
            self._encoder = tiktoken.get_encoding("cl100k_base")
            self._use_tiktoken = True
        except (ImportError, Exception):
            self._encoder = None
            self._use_tiktoken = False

    # -- public API ---------------------------------------------------------

    def count_tokens(self, text: str) -> int:
        """Return the estimated number of tokens in *text*."""
        if self._use_tiktoken and self._encoder is not None:
            return len(self._encoder.encode(text))  # type: ignore[union-attr]
        # Fallback: 1 word ≈ 1.33 tokens (i.e. 0.75 words per token).
        return max(1, int(len(text.split()) * 1.33))

    def encode(self, text: str) -> List[str]:
        """Split *text* into token-aligned words / sub-words.

        When tiktoken is unavailable we simply return whitespace-split words.
        """
        if self._use_tiktoken and self._encoder is not None:
            token_ids = self._encoder.encode(text)  # type: ignore[union-attr]
            return [
                self._encoder.decode([tid])  # type: ignore[union-attr]
                for tid in token_ids
            ]
        return text.split()

    def decode(self, tokens: List[str]) -> str:
        """Join tokens back into a string."""
        return "".join(tokens) if self._use_tiktoken else " ".join(tokens)


# ---------------------------------------------------------------------------
# TextChunker
# ---------------------------------------------------------------------------

class TextChunker:
    """Chunk documents into token-limited, overlapping segments.

    Parameters
    ----------
    chunk_size : int
        Maximum number of tokens per chunk (default **512**).
    chunk_overlap : int
        Number of tokens to repeat from the end of the previous chunk at the
        start of the next chunk (default **64**).
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be less than "
                f"chunk_size ({chunk_size})"
            )
        self.chunk_size: int = chunk_size
        self.chunk_overlap: int = chunk_overlap
        self._tok: _TokenHelper = _TokenHelper()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk_document(self, extracted_doc: ExtractedDocument) -> List[Chunk]:
        """Split *extracted_doc* into a list of ``Chunk`` objects.

        Each chunk records the originating page number.  When a chunk spans a
        page boundary the page number of the page that contributed the
        *majority* of text is used; ties go to the earlier page.
        """
        # 1. Flatten pages into (token, page_num) pairs so we can track origin.
        token_page_pairs: List[Tuple[str, int]] = []
        for page in extracted_doc.pages:
            tokens = self._tok.encode(page.text)
            for tok in tokens:
                token_page_pairs.append((tok, page.page_num))

        if not token_page_pairs:
            return []

        chunks: List[Chunk] = []
        position: int = 0
        start: int = 0

        while start < len(token_page_pairs):
            end = min(start + self.chunk_size, len(token_page_pairs))
            window = token_page_pairs[start:end]

            # Reconstruct text from token strings.
            chunk_tokens = [t for t, _ in window]
            text = self._tok.decode(chunk_tokens).strip()

            if not text:
                start = end
                continue

            # Determine majority page number.
            page_counts: Dict[int, int] = {}
            for _, pn in window:
                page_counts[pn] = page_counts.get(pn, 0) + 1
            majority_page = min(
                page_counts, key=lambda p: (-page_counts[p], p)
            )

            token_count = self._tok.count_tokens(text)

            chunk_id = f"{extracted_doc.doc_id}_chunk_{position}"

            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=extracted_doc.doc_id,
                    doc_filename=safe_filename(extracted_doc.filename),
                    text=text,
                    page_num=majority_page,
                    position=position,
                    token_count=token_count,
                )
            )

            position += 1

            # Stop once this window reached the end of the token stream. Without
            # this, a document whose length is an exact multiple of
            # (chunk_size - overlap) -- e.g. 512 tokens -> start 0 then 448 --
            # emits a redundant trailing chunk made up of the final 64 tokens,
            # which are entirely contained in the previous chunk's overlap.
            if end >= len(token_page_pairs):
                break

            # Advance by (chunk_size - overlap), ensuring we move forward.
            step = max(1, self.chunk_size - self.chunk_overlap)
            start += step

        return chunks
