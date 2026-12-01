"""Phase-2: app.ingestion.text_extractor.

PDF (PyMuPDF/fitz), DOCX (python-docx), TXT, Markdown; safe_filename;
FileNotFoundError; get_extractor ValueError. Local tmp fixtures only.
Strict Python 3.9.6.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.ingestion.text_extractor import (
    DOCXExtractor,
    ExtractedDocument,
    MarkdownExtractor,
    PageContent,
    PDFExtractor,
    TXTExtractor,
    get_extractor,
    safe_filename,
)


# ----------------------------------------------------------------------
# TXT
# ----------------------------------------------------------------------

def test_txt_extraction(tmp_path: Any) -> None:
    p = tmp_path / "note.txt"
    p.write_text("plain text body\nsecond line\n", encoding="utf-8")
    doc = TXTExtractor().extract(p)
    assert isinstance(doc, ExtractedDocument)
    assert doc.filename == "note.txt"
    assert doc.total_pages == 1
    assert len(doc.pages) == 1
    assert doc.pages[0].page_num == 1
    assert "plain text body" in doc.pages[0].text
    assert doc.metadata["source_format"] == "txt"


def test_txt_extractor_via_get_extractor(tmp_path: Any) -> None:
    p = tmp_path / "x.txt"
    p.write_text("hi", encoding="utf-8")
    assert isinstance(get_extractor(p), TXTExtractor)
    assert get_extractor(p).extract(p).pages[0].text == "hi"


# ----------------------------------------------------------------------
# Markdown
# ----------------------------------------------------------------------

def test_markdown_extraction_raw_kept(tmp_path: Any) -> None:
    raw = "# Title\n\nSome **bold** text.\n\n- item1\n- item2\n"
    p = tmp_path / "readme.md"
    p.write_text(raw, encoding="utf-8")
    doc = MarkdownExtractor().extract(p)
    assert doc.filename == "readme.md"
    assert doc.metadata["source_format"] == "markdown"
    assert doc.total_pages == 1
    assert doc.pages[0].page_num == 1
    assert doc.pages[0].text == raw  # raw markdown kept, no rendering


def test_markdown_extension_mapping(tmp_path: Any) -> None:
    p = tmp_path / "notes.markdown"
    p.write_text("# x", encoding="utf-8")
    assert isinstance(get_extractor(p), MarkdownExtractor)
    md = tmp_path / "notes.md"
    md.write_text("# x", encoding="utf-8")
    assert isinstance(get_extractor(md), MarkdownExtractor)


# ----------------------------------------------------------------------
# PDF (build with fitz / PyMuPDF in tmp_path)
# ----------------------------------------------------------------------

def _make_pdf(path: Path) -> Path:
    import fitz

    doc = fitz.open()
    try:
        page1 = doc.new_page()
        page1.insert_text((72, 72), "Hello PDF page one content")
        page2 = doc.new_page()
        page2.insert_text((72, 72), "Second page different content")
        doc.save(str(path))
    finally:
        doc.close()
    return path


def test_pdf_extraction(tmp_path: Any) -> None:
    p = _make_pdf(tmp_path / "sample.pdf")
    doc = PDFExtractor().extract(p)
    assert doc.filename == "sample.pdf"
    assert doc.metadata["source_format"] == "pdf"
    assert doc.total_pages == 2
    assert len(doc.pages) == 2
    # page_num starts at 1
    assert doc.pages[0].page_num == 1
    assert doc.pages[1].page_num == 2
    assert "Hello PDF page one" in doc.pages[0].text
    assert "Second page" in doc.pages[1].text
    # nothing empty overall
    assert any(page.text.strip() for page in doc.pages)


def test_pdf_extractor_via_get_extractor(tmp_path: Any) -> None:
    p = _make_pdf(tmp_path / "doc.pdf")
    assert isinstance(get_extractor(p), PDFExtractor)
    assert get_extractor(p).extract(p).total_pages == 2


# ----------------------------------------------------------------------
# DOCX (build with python-docx in tmp_path)
# ----------------------------------------------------------------------

def _make_docx(path: Path) -> Path:
    from docx import Document

    d = Document()
    d.add_paragraph("First paragraph of the docx.")
    d.add_paragraph("Second paragraph here.")
    d.add_paragraph("Third and final paragraph.")
    d.save(str(path))
    return path


def test_docx_extraction_paragraphs(tmp_path: Any) -> None:
    p = _make_docx(tmp_path / "sample.docx")
    doc = DOCXExtractor().extract(p)
    assert doc.filename == "sample.docx"
    assert doc.metadata["source_format"] == "docx"
    assert doc.total_pages == 1
    assert len(doc.pages) == 1
    assert doc.pages[0].page_num == 1
    text = doc.pages[0].text
    assert "First paragraph of the docx." in text
    assert "Second paragraph here." in text
    assert "Third and final paragraph." in text


def test_docx_extractor_via_get_extractor(tmp_path: Any) -> None:
    p = _make_docx(tmp_path / "x.docx")
    assert isinstance(get_extractor(p), DOCXExtractor)


# ----------------------------------------------------------------------
# filename basename safe
# ----------------------------------------------------------------------

def test_extracted_filename_is_basename(tmp_path: Any) -> None:
    p = tmp_path / "plain.txt"
    p.write_text("x", encoding="utf-8")
    assert TXTExtractor().extract(p).filename == "plain.txt"


# ----------------------------------------------------------------------
# safe_filename unit tests
# ----------------------------------------------------------------------

@pytest.mark.parametrize(
    "name,expected",
    [
        ("../evil.txt", "evil.txt"),
        ("../../etc/passwd", "passwd"),
        ("a/b/c", "c"),
        ("a/b/c.txt", "c.txt"),
        ("a\\b", "b"),
        ("a\\b\\c.txt", "c.txt"),
        ("C:\\fakepath\\file.md", "file.md"),
        ("..", "unnamed"),
        (".", "unnamed"),
        ("", "unnamed"),
        ("   ", "unnamed"),
        ("unnamed", "unnamed"),
        # null bytes stripped
        ("evil\0.txt", "evil.txt"),
        ("a\0b", "ab"),
        ("\0\0", "unnamed"),
        # .md kept
        (".md", ".md"),
        ("notes.md", "notes.md"),
        ("notes.markdown", "notes.markdown"),
    ],
)
def test_safe_filename(name: str, expected: str) -> None:
    assert safe_filename(name) == expected


def test_safe_filename_no_separators_remain() -> None:
    out = safe_filename("a/b\\c")
    assert "/" not in out and "\\" not in out
    assert "\x00" not in safe_filename("a\x00b")


# ----------------------------------------------------------------------
# FileNotFoundError + get_extractor ValueError
# ----------------------------------------------------------------------

def test_missing_file_raises_filenotfound(tmp_path: Any) -> None:
    missing = tmp_path / "nope.txt"
    with pytest.raises(FileNotFoundError):
        TXTExtractor().extract(missing)
    with pytest.raises(FileNotFoundError):
        PDFExtractor().extract(tmp_path / "nope.pdf")
    with pytest.raises(FileNotFoundError):
        DOCXExtractor().extract(tmp_path / "nope.docx")
    with pytest.raises(FileNotFoundError):
        MarkdownExtractor().extract(tmp_path / "nope.md")


def test_get_extractor_unsupported_raises_valueerror() -> None:
    with pytest.raises(ValueError):
        get_extractor("file.xyz")
    with pytest.raises(ValueError):
        get_extractor("file.csv")
    with pytest.raises(ValueError):
        get_extractor("file")  # no extension
    with pytest.raises(ValueError):
        get_extractor("file.doc")  # only .docx supported


def test_get_extractor_known_extensions(tmp_path: Any) -> None:
    assert isinstance(get_extractor("a.pdf"), PDFExtractor)
    assert isinstance(get_extractor("a.docx"), DOCXExtractor)
    assert isinstance(get_extractor("a.txt"), TXTExtractor)
    assert isinstance(get_extractor("a.md"), MarkdownExtractor)
    assert isinstance(get_extractor("a.markdown"), MarkdownExtractor)
    # case-insensitive extension
    assert isinstance(get_extractor("a.PDF"), PDFExtractor)
    assert isinstance(get_extractor("a.TXT"), TXTExtractor)


def test_page_content_and_extracted_document_models() -> None:
    pc = PageContent(page_num=3, text="hello")
    assert pc.page_num == 3 and pc.text == "hello"
    doc = ExtractedDocument(filename="f.txt", pages=[pc], total_pages=1)
    assert doc.filename == "f.txt" and doc.total_pages == 1
    assert doc.metadata == {} and doc.doc_id  # default id + empty metadata
