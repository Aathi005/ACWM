"""Phase-1 ingestion schema contract tests.

`app.ingestion.schemas` is a thin re-export module. `Chunk` is
`app.ingestion.chunker.Chunk`. Strict Python 3.9.6; no network; no
python-docx/tiktoken requirement. No QASPER.
"""
from __future__ import annotations

from app.ingestion.schemas import (
    Chunk,
    DocumentInfo,
    DocumentStore,
    ExtractedDocument,
    PageContent,
)
import app.ingestion.chunker as chunker
import app.ingestion.document_loader as document_loader
import app.ingestion.text_extractor as text_extractor


def test_chunk_is_chunker_chunk_reexport():
    assert Chunk is chunker.Chunk


def test_document_info_is_document_loader_model():
    assert DocumentInfo is document_loader.DocumentInfo


def test_document_store_is_document_loader_model():
    assert DocumentStore is document_loader.DocumentStore


def test_page_content_and_extracted_document_are_text_extractor_models():
    assert PageContent is text_extractor.PageContent
    assert ExtractedDocument is text_extractor.ExtractedDocument


def test_chunk_constructable():
    c = Chunk(
        chunk_id="d1_chunk_0",
        doc_id="d1",
        doc_filename="doc.txt",
        text="hello world",
        page_num=1,
        position=0,
        token_count=2,
    )
    assert c.chunk_id == "d1_chunk_0"
    assert c.doc_id == "d1"
    assert c.doc_filename == "doc.txt"
    assert c.text == "hello world"
    assert c.page_num == 1
    assert c.position == 0
    assert c.token_count == 2
    # page_num optional
    c2 = Chunk(chunk_id="x", doc_id="d", doc_filename="f", text="t", position=0, token_count=1)
    assert c2.page_num is None


def test_document_info_constructable():
    di = DocumentInfo(
        doc_id="d1",
        filename="doc.txt",
        num_pages=1,
        num_chunks=1,
        upload_time="2026-01-01T00:00:00+00:00",
        file_hash="abc123",
    )
    assert di.doc_id == "d1"
    assert di.filename == "doc.txt"
    assert di.num_pages == 1
    assert di.num_chunks == 1
    assert di.upload_time == "2026-01-01T00:00:00+00:00"
    assert di.file_hash == "abc123"


def test_document_store_constructable():
    ds = DocumentStore(documents={}, total_chunks=0)
    assert ds.documents == {}
    assert ds.total_chunks == 0
    # defaults
    ds2 = DocumentStore()
    assert ds2.documents == {}
    assert ds2.total_chunks == 0


def test_page_content_constructable():
    pc = PageContent(page_num=1, text="page text")
    assert pc.page_num == 1
    assert pc.text == "page text"


def test_extracted_document_constructable():
    ed = ExtractedDocument(
        filename="doc.txt",
        pages=[PageContent(page_num=1, text="hello")],
        total_pages=1,
    )
    assert ed.filename == "doc.txt"
    assert ed.pages == [PageContent(page_num=1, text="hello")]
    assert ed.total_pages == 1
    assert ed.metadata == {}
    assert ed.doc_id  # default uuid hex
    # explicit doc_id
    ed2 = ExtractedDocument(
        doc_id="d1",
        filename="doc.txt",
        pages=[PageContent(page_num=1, text="hello")],
        total_pages=1,
        metadata={"source_format": "txt"},
    )
    assert ed2.doc_id == "d1"
    assert ed2.metadata == {"source_format": "txt"}
