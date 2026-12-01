"""
Text extraction module supporting multiple document formats.

Provides extractors for PDF, DOCX, TXT, and Markdown files,
returning structured ExtractedDocument models.
"""

from __future__ import annotations

import hashlib
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, Union

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Safe filename helper
# ---------------------------------------------------------------------------

_SAFE_FILENAME_FALLBACK = "unnamed"


def safe_filename(name: str) -> str:
    """Return a safe, basename-only filename.

    - basename only (both ``/`` and ``\\`` separators stripped; leading dirs removed)
    - null bytes stripped
    - ``.`` / ``..`` blocked (never a path-traversal target)
    - trimmed (whitespace) ; non-empty fallback ``"unnamed"``
    """
    if name is None:
        return _SAFE_FILENAME_FALLBACK
    raw = str(name).replace("\x00", "")
    # Unify separators so Windows-style paths are handled on any platform.
    raw = raw.replace("\\", "/")
    parts = [p for p in raw.split("/") if p != ""]
    base = parts[-1] if parts else ""
    base = base.strip()
    if base in ("", ".", ".."):
        return _SAFE_FILENAME_FALLBACK
    # Defensive: no separators / nulls may remain.
    base = base.replace("/", "").replace("\\", "").replace("\x00", "").strip()
    if base in ("", ".", ".."):
        return _SAFE_FILENAME_FALLBACK
    return base


# ---------------------------------------------------------------------------
# Pydantic data models
# ---------------------------------------------------------------------------

class PageContent(BaseModel):
    """Content of a single logical page."""
    page_num: int
    text: str


class ExtractedDocument(BaseModel):
    """Structured output of a text extraction run."""
    doc_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    filename: str
    pages: List[PageContent]
    total_pages: int
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Abstract base extractor
# ---------------------------------------------------------------------------

class BaseExtractor(ABC):
    """Abstract base class for all document extractors."""

    @abstractmethod
    def extract(self, file_path: Union[str, Path]) -> ExtractedDocument:
        """Extract text from *file_path* and return an ``ExtractedDocument``."""
        ...

    # Shared helpers --------------------------------------------------------

    @staticmethod
    def _resolve_path(file_path: Union[str, Path]) -> Path:
        path = Path(file_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        return path

    @staticmethod
    def _file_hash(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 16), b""):
                h.update(block)
        return h.hexdigest()


# ---------------------------------------------------------------------------
# PDF extractor  (PyMuPDF / fitz)
# ---------------------------------------------------------------------------

class PDFExtractor(BaseExtractor):
    """Extract text from PDF files using PyMuPDF (fitz)."""

    def extract(self, file_path: Union[str, Path]) -> ExtractedDocument:
        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            raise ImportError(
                "PyMuPDF is required for PDF extraction. "
                "Install it with: pip install PyMuPDF"
            ) from exc

        path = self._resolve_path(file_path)
        pages: List[PageContent] = []

        doc = fitz.open(str(path))
        try:
            for page_idx in range(len(doc)):
                page = doc[page_idx]
                text = page.get_text("text")
                pages.append(PageContent(page_num=page_idx + 1, text=text))
        finally:
            doc.close()

        return ExtractedDocument(
            filename=safe_filename(path.name),
            pages=pages,
            total_pages=len(pages),
            metadata={
                "source_format": "pdf",
                "file_hash": self._file_hash(path),
                "file_size_bytes": path.stat().st_size,
            },
        )


# ---------------------------------------------------------------------------
# DOCX extractor  (python-docx)
# ---------------------------------------------------------------------------

class DOCXExtractor(BaseExtractor):
    """Extract text from DOCX files using python-docx."""

    def extract(self, file_path: Union[str, Path]) -> ExtractedDocument:
        try:
            from docx import Document as DocxDocument  # python-docx
        except ImportError as exc:
            raise ImportError(
                "python-docx is required for DOCX extraction. "
                "Install it with: pip install python-docx"
            ) from exc

        path = self._resolve_path(file_path)
        docx_doc = DocxDocument(str(path))

        # Treat the entire DOCX as a single logical page (DOCX has no
        # native page concept accessible without rendering).
        full_text = "\n".join(
            para.text for para in docx_doc.paragraphs if para.text.strip()
        )

        pages = [PageContent(page_num=1, text=full_text)]

        return ExtractedDocument(
            filename=safe_filename(path.name),
            pages=pages,
            total_pages=1,
            metadata={
                "source_format": "docx",
                "file_hash": self._file_hash(path),
                "file_size_bytes": path.stat().st_size,
                "num_paragraphs": len(docx_doc.paragraphs),
            },
        )


# ---------------------------------------------------------------------------
# Plain-text extractor
# ---------------------------------------------------------------------------

class TXTExtractor(BaseExtractor):
    """Extract text from plain-text (.txt) files."""

    def extract(self, file_path: Union[str, Path]) -> ExtractedDocument:
        path = self._resolve_path(file_path)
        text = path.read_text(encoding="utf-8", errors="replace")

        pages = [PageContent(page_num=1, text=text)]

        return ExtractedDocument(
            filename=safe_filename(path.name),
            pages=pages,
            total_pages=1,
            metadata={
                "source_format": "txt",
                "file_hash": self._file_hash(path),
                "file_size_bytes": path.stat().st_size,
            },
        )


# ---------------------------------------------------------------------------
# Markdown extractor
# ---------------------------------------------------------------------------

class MarkdownExtractor(BaseExtractor):
    """Extract text from Markdown (.md) files.

    Markdown is kept as-is (no HTML rendering) since downstream
    chunking and embedding work on raw text.
    """

    def extract(self, file_path: Union[str, Path]) -> ExtractedDocument:
        path = self._resolve_path(file_path)
        text = path.read_text(encoding="utf-8", errors="replace")

        pages = [PageContent(page_num=1, text=text)]

        return ExtractedDocument(
            filename=safe_filename(path.name),
            pages=pages,
            total_pages=1,
            metadata={
                "source_format": "markdown",
                "file_hash": self._file_hash(path),
                "file_size_bytes": path.stat().st_size,
            },
        )


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

_EXTENSION_MAP: Dict[str, Type[BaseExtractor]] = {
    ".pdf": PDFExtractor,
    ".docx": DOCXExtractor,
    ".txt": TXTExtractor,
    ".md": MarkdownExtractor,
    ".markdown": MarkdownExtractor,
}


def get_extractor(file_path: Union[str, Path]) -> BaseExtractor:
    """Return the appropriate extractor for *file_path* based on its extension.

    Raises ``ValueError`` when the extension is not supported.
    """
    ext = Path(file_path).suffix.lower()
    extractor_cls = _EXTENSION_MAP.get(ext)
    if extractor_cls is None:
        supported = ", ".join(sorted(_EXTENSION_MAP.keys()))
        raise ValueError(
            f"Unsupported file extension '{ext}'. Supported: {supported}"
        )
    return extractor_cls()
