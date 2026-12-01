"""Phase-2: app.ingestion.chunker.TextChunker.

512-token chunks + 64-token overlap + preserved order, using a deterministic
whitespace tokenizer (no tiktoken dependency for assertions). Strict Python
3.9.6; small synthetic fixtures.
"""
from __future__ import annotations

from typing import List

import pytest

from app.ingestion.chunker import Chunk, TextChunker
from app.ingestion.text_extractor import ExtractedDocument, PageContent


class _DeterministicTokenizer:
    """Whitespace tokenizer: 1 token == 1 whitespace-split word."""

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def encode(self, text: str) -> List[str]:
        return text.split()

    def decode(self, tokens: List[str]) -> str:
        return " ".join(tokens)


def _chunker(chunk_size: int = 512, chunk_overlap: int = 64) -> TextChunker:
    c = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    c._tok = _DeterministicTokenizer()  # deterministic tokenizer for assertions
    return c


def _doc(tokens: List[str], doc_id: str = "doc123", filename: str = "sample.txt") -> ExtractedDocument:
    return ExtractedDocument(
        doc_id=doc_id,
        filename=filename,
        pages=[PageContent(page_num=1, text=" ".join(tokens))],
        total_pages=1,
    )


# ----------------------------------------------------------------------
# defaults + validation
# ----------------------------------------------------------------------

def test_defaults_chunk_size_512_overlap_64() -> None:
    c = TextChunker()
    assert c.chunk_size == 512
    assert c.chunk_overlap == 64


def test_chunk_overlap_must_be_less_than_chunk_size() -> None:
    with pytest.raises(ValueError):
        TextChunker(chunk_size=512, chunk_overlap=512)
    with pytest.raises(ValueError):
        TextChunker(chunk_size=512, chunk_overlap=513)
    with pytest.raises(ValueError):
        TextChunker(chunk_size=8, chunk_overlap=8)
    with pytest.raises(ValueError):
        TextChunker(chunk_size=8, chunk_overlap=9)
    # valid edge: overlap == size - 1
    TextChunker(chunk_size=8, chunk_overlap=7)


# ----------------------------------------------------------------------
# 512 / 64 invariants with deterministic tokenizer
# ----------------------------------------------------------------------

def test_512_token_chunks_64_token_overlap_order_preserved_nothing_dropped() -> None:
    n = 1600  # -> starts 0,448,896,1344 ; 4 chunks ; last len 256
    original = ["tok%d" % i for i in range(n)]
    doc = _doc(original, doc_id="doc123")

    chunks = _chunker().chunk_document(doc)
    assert len(chunks) == 4

    # all chunks are Chunk; doc fields preserved
    for ch in chunks:
        assert isinstance(ch, Chunk)
        assert ch.doc_id == "doc123"
        assert ch.doc_filename == "sample.txt"

    # non-final chunks have exactly 512 tokens (token_count == length)
    for ch in chunks[:-1]:
        assert len(ch.text.split()) == 512
        assert ch.token_count == 512
    # final chunk is the remainder, nothing dropped
    assert len(chunks[-1].text.split()) == n - 1344  # 256
    assert chunks[-1].token_count == n - 1344

    # position ordered 0..n-1 ; chunk_id == f"{doc_id}_chunk_{position}"
    assert [ch.position for ch in chunks] == list(range(len(chunks)))
    for ch in chunks:
        assert ch.chunk_id == "doc123_chunk_%d" % ch.position

    # consecutive overlap == 64 tokens : token-suffix == next-token-prefix
    for i in range(len(chunks) - 1):
        prev_tokens = chunks[i].text.split()
        next_tokens = chunks[i + 1].text.split()
        assert prev_tokens[-64:] == next_tokens[:64], "overlap mismatch at boundary %d" % i

    # order preserved + nothing dropped at boundary: reconstruct == original
    reconstructed = list(chunks[0].text.split())
    for ch in chunks[1:]:
        reconstructed.extend(ch.text.split()[64:])
    assert reconstructed == original
    assert reconstructed[0] == "tok0"
    assert reconstructed[-1] == "tok%d" % (n - 1)


def test_step_is_chunk_size_minus_overlap() -> None:
    # step = 448 ; starts advance by 448
    original = ["w%d" % i for i in range(1024)]
    chunks = _chunker().chunk_document(_doc(original))
    toks = [ch.text.split() for ch in chunks]
    # chunk0 [0:512], chunk1 [448:960]
    assert toks[0][0] == "w0"
    assert toks[1][0] == "w448"
    assert toks[0][-64:] == toks[1][:64]


def test_exact_multiple_boundary_nothing_dropped() -> None:
    # N == 512 exactly: exactly one chunk; no redundant trailing chunk made up
    # only of the 64-token overlap (Phase-2 bug #2 regression guard).
    original = ["x%d" % i for i in range(512)]
    chunks = _chunker().chunk_document(_doc(original))
    assert len(chunks) == 1
    assert chunks[0].position == 0
    assert all(ch.text.split() for ch in chunks)  # no empty chunks
    assert all(ch.token_count > 0 for ch in chunks)
    # every chunk non-final has 512
    for ch in chunks[:-1]:
        assert len(ch.text.split()) == 512
    # consecutive 64-token overlap holds
    for i in range(len(chunks) - 1):
        assert chunks[i].text.split()[-64:] == chunks[i + 1].text.split()[:64]
    # full reconstruction == original (nothing dropped at boundary)
    reconstructed = list(chunks[0].text.split())
    for ch in chunks[1:]:
        reconstructed.extend(ch.text.split()[64:])
    assert reconstructed == original
    assert reconstructed[-1] == "x511"


def test_no_redundant_trailing_overlap_chunk() -> None:
    """A trailing window lying entirely inside the previous overlap is dropped.

    512 tokens -> 1 chunk (not 2). 576 tokens -> 2 chunks (576-448 = 128 > 64).
    513 tokens -> 2 chunks (final window is 65 tokens, only 1 inside overlap).
    """
    assert len(_chunker().chunk_document(_doc(["t%d" % i for i in range(512)]))) == 1

    chunks_576 = _chunker().chunk_document(_doc(["t%d" % i for i in range(576)]))
    assert len(chunks_576) == 2
    assert len(chunks_576[-1].text.split()) == 128

    chunks_513 = _chunker().chunk_document(_doc(["t%d" % i for i in range(513)]))
    assert len(chunks_513) == 2
    assert len(chunks_513[-1].text.split()) == 65
    # nothing dropped
    rebuilt = list(chunks_513[0].text.split())
    rebuilt.extend(chunks_513[-1].text.split()[64:])
    assert rebuilt == ["t%d" % i for i in range(513)]


def test_small_doc_single_chunk() -> None:
    chunks = _chunker().chunk_document(_doc(["hello", "world", "foo"]))
    assert len(chunks) == 1
    assert chunks[0].position == 0
    assert chunks[0].chunk_id == "doc123_chunk_0"
    assert chunks[0].text.split() == ["hello", "world", "foo"]
    assert chunks[0].token_count == 3


def test_empty_doc_returns_no_chunks() -> None:
    chunks = _chunker().chunk_document(_doc([]))
    assert chunks == []
