"""Phase-2: app.ingestion.document_loader.DocumentManager.

Ingestion -> chunking -> JSON persistence (<data_dir>/processed/
document_store.json + chunks.json); SHA-256 duplicate rejection; chunk
persistence across restart; removal. All artifacts under pytest tmp_path;
never the repo data/ directory. Strict Python 3.9.6.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, List

import pytest

from app.ingestion.chunker import Chunk
from app.ingestion.document_loader import DocumentInfo, DocumentManager


def _txt(dir_path: Path, name: str, content: str) -> Path:
    p = dir_path / name
    p.write_text(content, encoding="utf-8")
    return p


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _docx(path: Path) -> Path:
    from docx import Document

    d = Document()
    d.add_paragraph("Alpha paragraph content.")
    d.add_paragraph("Beta paragraph content.")
    d.save(str(path))
    return path


# ----------------------------------------------------------------------
# ingestion + persistence
# ----------------------------------------------------------------------

def test_ingest_txt_returns_document_info_and_counts(tmp_path: Any) -> None:
    data_dir = tmp_path / "data"
    src = _txt(tmp_path, "hello.txt", "hello world this is a test document")
    mgr = DocumentManager(data_dir=data_dir)

    info = mgr.load_document(src)
    assert isinstance(info, DocumentInfo)
    assert info.filename == "hello.txt"
    assert info.doc_id
    assert info.num_pages == 1
    assert info.num_chunks == 1
    assert info.upload_time  # ISO-8601 string
    assert info.file_hash == _sha256(src) == DocumentManager._compute_file_hash(src)

    assert mgr.total_documents == 1
    assert mgr.total_chunks == 1

    chunks = mgr.get_chunks_for_document(info.doc_id)
    assert len(chunks) == 1
    ch = chunks[0]
    assert isinstance(ch, Chunk)
    assert ch.doc_id == info.doc_id
    assert ch.doc_filename == "hello.txt"
    assert ch.chunk_id == "%s_chunk_0" % info.doc_id
    assert ch.position == 0
    assert ch.token_count > 0
    assert "hello world" in ch.text


def test_chunks_json_and_document_store_written_under_processed(tmp_path: Any) -> None:
    data_dir = tmp_path / "data"
    src = _txt(tmp_path, "doc.txt", "some content for chunking into pieces")
    mgr = DocumentManager(data_dir=data_dir)
    info = mgr.load_document(src)

    processed = data_dir / "processed"
    store_json = processed / "document_store.json"
    chunks_json = processed / "chunks.json"
    assert store_json.is_file()
    assert chunks_json.is_file()

    store_payload = json.loads(store_json.read_text(encoding="utf-8"))
    assert info.doc_id in store_payload["documents"]
    assert store_payload["documents"][info.doc_id]["filename"] == "doc.txt"
    assert store_payload["total_chunks"] == 1

    chunks_payload = json.loads(chunks_json.read_text(encoding="utf-8"))
    assert info.doc_id in chunks_payload
    entries = chunks_payload[info.doc_id]
    assert len(entries) == 1
    c = entries[0]
    for field in ("chunk_id", "doc_id", "doc_filename", "text", "position", "token_count"):
        assert field in c
    assert "page_num" in c
    assert c["doc_id"] == info.doc_id


def test_ingest_docx_and_markdown(tmp_path: Any) -> None:
    data_dir = tmp_path / "data"
    mgr = DocumentManager(data_dir=data_dir)

    docx = _docx(tmp_path / "report.docx")
    info_docx = mgr.load_document(docx)
    assert info_docx.filename == "report.docx"
    assert info_docx.num_chunks >= 1
    texts = [c.text for c in mgr.get_chunks_for_document(info_docx.doc_id)]
    assert any("Alpha paragraph content." in t for t in texts)

    md = _txt(tmp_path, "notes.md", "# Heading\n\nbody text here\n")
    info_md = mgr.load_document(md)
    assert info_md.filename == "notes.md"
    assert info_md.num_chunks >= 1

    assert mgr.total_documents == 2
    assert mgr.total_chunks == info_docx.num_chunks + info_md.num_chunks


# ----------------------------------------------------------------------
# SHA-256 duplicate rejection
# ----------------------------------------------------------------------

def test_sha256_duplicate_rejection(tmp_path: Any) -> None:
    data_dir = tmp_path / "data"
    content = "identical bytes for duplicate detection testing"
    p1 = _txt(tmp_path, "a.txt", content)
    p2 = _txt(tmp_path, "b.txt", content)  # same bytes, different name
    p3 = _txt(tmp_path, "c.txt", content + " changed")  # different bytes

    mgr = DocumentManager(data_dir=data_dir)
    assert mgr.is_duplicate(p1) is False
    info = mgr.load_document(p1)
    assert info.file_hash == _sha256(p1)

    # identical bytes already indexed -> duplicate
    assert mgr.is_duplicate(p1) is True
    assert mgr.is_duplicate(p2) is True  # same hash under different name
    assert mgr.is_duplicate(p3) is False  # different content not dup

    # second load_document on identical bytes -> ValueError
    with pytest.raises(ValueError):
        mgr.load_document(p1)
    with pytest.raises(ValueError):
        mgr.load_document(p2)

    # still only one document
    assert mgr.total_documents == 1

    # different content is not a duplicate
    info3 = mgr.load_document(p3)
    assert info3.doc_id != info.doc_id
    assert mgr.total_documents == 2


def test_load_multiple_skips_duplicates(tmp_path: Any) -> None:
    data_dir = tmp_path / "data"
    content = "shared identical content across files"
    p1 = _txt(tmp_path, "one.txt", content)
    p1_copy = _txt(tmp_path, "one_copy.txt", content)  # identical bytes
    p2 = _txt(tmp_path, "two.txt", "totally different second document")

    mgr = DocumentManager(data_dir=data_dir)
    results = mgr.load_multiple([p1, p1_copy, p1, p2])
    # duplicates skipped; p1 once + p2
    assert len(results) == 2
    assert {r.filename for r in results} == {"one.txt", "two.txt"}
    assert mgr.total_documents == 2


# ----------------------------------------------------------------------
# chunk persistence across restart
# ----------------------------------------------------------------------

def test_chunk_persistence_across_restart(tmp_path: Any) -> None:
    data_dir = tmp_path / "data"
    src = _txt(tmp_path, "persist.txt", " ".join("word%d" % i for i in range(1200)))
    mgr = DocumentManager(data_dir=data_dir)
    info = mgr.load_document(src)

    before = mgr.get_chunks_for_document(info.doc_id)
    assert len(before) > 1  # multiple chunks
    positions = [c.position for c in before]
    assert positions == list(range(len(before)))  # order preserved
    all_before = mgr.get_all_chunks()
    total_before = mgr.total_chunks
    docs_before = mgr.total_documents

    # restart: new instance on same dir reloads document_store.json + chunks.json
    mgr2 = DocumentManager(data_dir=data_dir)
    assert mgr2.total_documents == docs_before
    assert mgr2.total_chunks == total_before

    after = mgr2.get_chunks_for_document(info.doc_id)
    assert [c.position for c in after] == positions
    assert [c.chunk_id for c in after] == [c.chunk_id for c in before]
    assert [c.text for c in after] == [c.text for c in before]
    assert [c.token_count for c in after] == [c.token_count for c in before]
    assert [c.doc_id for c in after] == [c.doc_id for c in before]
    assert [c.doc_filename for c in after] == [c.doc_filename for c in before]
    assert [c.page_num for c in after] == [c.page_num for c in before]

    all_after = mgr2.get_all_chunks()
    assert [c.chunk_id for c in all_after] == [c.chunk_id for c in all_before]

    # document_store.json reloaded
    infos = mgr2.get_document_info()
    assert len(infos) == 1 and infos[0].doc_id == info.doc_id
    assert infos[0].file_hash == info.file_hash
    # duplicate still detected after restart
    assert mgr2.is_duplicate(src) is True


# ----------------------------------------------------------------------
# removal
# ----------------------------------------------------------------------

def test_remove_document(tmp_path: Any) -> None:
    data_dir = tmp_path / "data"
    src = _txt(tmp_path, "removable.txt", "content that will be removed later")
    mgr = DocumentManager(data_dir=data_dir)
    info = mgr.load_document(src)
    doc_id = info.doc_id
    n_chunks = info.num_chunks
    assert mgr.total_documents == 1 and mgr.total_chunks == n_chunks

    mgr.remove_document(doc_id)
    assert mgr.total_documents == 0
    assert mgr.total_chunks == 0
    with pytest.raises(KeyError):
        mgr.get_chunks_for_document(doc_id)
    assert mgr.get_all_chunks() == []

    # hash index cleared -> is_duplicate false -> re-ingest works
    assert mgr.is_duplicate(src) is False
    info2 = mgr.load_document(src)
    assert mgr.total_documents == 1
    assert mgr.total_chunks == info2.num_chunks

    # chunks.json updated on disk
    chunks_payload = json.loads((data_dir / "processed" / "chunks.json").read_text(encoding="utf-8"))
    assert list(chunks_payload.keys()) == [info2.doc_id]

    # unknown doc_id -> KeyError
    with pytest.raises(KeyError):
        mgr.remove_document("does_not_exist")


def test_remove_document_persists_across_restart(tmp_path: Any) -> None:
    data_dir = tmp_path / "data"
    src = _txt(tmp_path, "x.txt", "to be removed then restarted")
    mgr = DocumentManager(data_dir=data_dir)
    info = mgr.load_document(src)
    mgr.remove_document(info.doc_id)

    # restart: no doc, empty chunks, no leftover
    mgr2 = DocumentManager(data_dir=data_dir)
    assert mgr2.total_documents == 0
    assert mgr2.total_chunks == 0
    assert mgr2.get_all_chunks() == []
    with pytest.raises(KeyError):
        mgr2.get_chunks_for_document(info.doc_id)
    assert mgr2.is_duplicate(src) is False

    chunks_payload = json.loads((data_dir / "processed" / "chunks.json").read_text(encoding="utf-8"))
    assert chunks_payload == {}
    store_payload = json.loads((data_dir / "processed" / "document_store.json").read_text(encoding="utf-8"))
    assert store_payload["documents"] == {}
    assert store_payload["total_chunks"] == 0


def test_remove_unknown_doc_id_raises_keyerror(tmp_path: Any) -> None:
    mgr = DocumentManager(data_dir=tmp_path / "data")
    with pytest.raises(KeyError):
        mgr.remove_document("nope")


# ----------------------------------------------------------------------
# chunk field fidelity
# ----------------------------------------------------------------------

def test_chunk_fields(tmp_path: Any) -> None:
    data_dir = tmp_path / "data"
    src = _txt(tmp_path, "fields.txt", "alpha beta gamma delta epsilon zeta")
    mgr = DocumentManager(data_dir=data_dir)
    info = mgr.load_document(src)
    ch: List[Chunk] = mgr.get_chunks_for_document(info.doc_id)
    assert len(ch) == 1
    c = ch[0]
    assert c.chunk_id == "%s_chunk_0" % info.doc_id
    assert c.doc_id == info.doc_id
    assert c.doc_filename == "fields.txt"
    assert c.position == 0
    assert c.token_count > 0
    assert c.page_num == 1
