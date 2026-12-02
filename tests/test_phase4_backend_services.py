"""Phase 4 — backend service units, app lifecycle and packaging guards.

Covers the pure backend services (corpus fingerprinting, upload filename
validation), the FastAPI lifecycle contract (lifespan instead of the deprecated
``on_event`` hook), the CORS defaults and the optional-ML packaging rules.

Strict Python 3.9.6: ``from __future__ import annotations``; no PEP 604 unions
and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app.backend.main as backend_main
from app.backend.services.corpus_index import compute_corpus_fingerprint
from app.backend.services.upload_validation import (
    ALLOWED_UPLOAD_EXTENSIONS,
    sanitize_filename,
    validate_upload_extension,
)

pytestmark = pytest.mark.usefixtures("repo_data_guard")

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ── Corpus fingerprint ──────────────────────────────────────────────
def _settings(**overrides):
    values = {
        "embedding_model": "all-MiniLM-L6-v2",
        "embedding_dimension": 384,
        "chunk_size": 512,
        "chunk_overlap": 64,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _doc(doc_id, file_hash, num_chunks):
    return {"doc_id": doc_id, "file_hash": file_hash, "num_chunks": num_chunks}


_DOCS = [_doc("doc-a", "hash-a", 3), _doc("doc-b", "hash-b", 2)]
_CHUNKS = [{"chunk_id": "c-{index}".format(index=i)} for i in range(5)]


def test_fingerprint_is_deterministic_and_order_independent():
    first = compute_corpus_fingerprint(_DOCS, _CHUNKS, _settings())
    second = compute_corpus_fingerprint(_DOCS, _CHUNKS, _settings())
    reversed_docs = compute_corpus_fingerprint(list(reversed(_DOCS)), _CHUNKS, _settings())

    assert first == second == reversed_docs
    assert isinstance(first, str)
    assert len(first) == 64
    assert re.fullmatch(r"[0-9a-f]{64}", first)
    # Valid hex digest.
    bytes.fromhex(first)


def test_fingerprint_ignores_timestamps_and_filenames():
    as_objects = [
        SimpleNamespace(
            doc_id="doc-a",
            file_hash="hash-a",
            num_chunks=3,
            filename="paper.txt",
            upload_time="2026-01-01T00:00:00+00:00",
        ),
        SimpleNamespace(
            doc_id="doc-b",
            file_hash="hash-b",
            num_chunks=2,
            filename="notes.md",
            upload_time="2026-02-02T00:00:00+00:00",
        ),
    ]
    assert compute_corpus_fingerprint(
        as_objects, _CHUNKS, _settings()
    ) == compute_corpus_fingerprint(_DOCS, _CHUNKS, _settings())


def test_fingerprint_is_sensitive_to_corpus_and_chunking_settings():
    base = compute_corpus_fingerprint(_DOCS, _CHUNKS, _settings())

    assert compute_corpus_fingerprint(
        [_doc("doc-a", "hash-CHANGED", 3), _DOCS[1]], _CHUNKS, _settings()
    ) != base
    assert compute_corpus_fingerprint(
        [_doc("doc-a", "hash-a", 4), _DOCS[1]], _CHUNKS, _settings()
    ) != base
    assert compute_corpus_fingerprint(_DOCS, _CHUNKS[:-1], _settings()) != base
    assert compute_corpus_fingerprint(_DOCS, _CHUNKS, _settings(chunk_size=256)) != base
    assert compute_corpus_fingerprint(_DOCS, _CHUNKS, _settings(chunk_overlap=32)) != base
    assert (
        compute_corpus_fingerprint(
            _DOCS, _CHUNKS, _settings(embedding_model="different-encoder")
        )
        != base
    )


def test_fingerprint_empty_corpus_is_deterministic():
    empty = compute_corpus_fingerprint([], [], _settings())
    assert empty == compute_corpus_fingerprint(None, None, _settings())
    assert len(empty) == 64


# ── Upload filename validation ──────────────────────────────────────
def test_sanitize_filename_strips_directories_and_normalises_extensions():
    assert sanitize_filename("../../etc/passwd.txt") == "passwd.txt"
    assert sanitize_filename("nested/dir/notes.md") == "notes.md"
    assert sanitize_filename("Research Paper.MD") == "Research Paper.md"
    assert sanitize_filename("data.TXT") == "data.txt"
    assert sanitize_filename("") == "document"
    assert sanitize_filename("..") == "document"
    assert sanitize_filename("...") == "document"
    assert sanitize_filename(".hidden") == "hidden"


def test_sanitize_filename_never_returns_a_path():
    for raw in (
        "../../etc/passwd.txt",
        "C:\\Windows\\System32\\evil.txt",
        "a/b/../../c.md",
        "%$#@!.txt",
        "",
    ):
        safe = sanitize_filename(raw)
        assert isinstance(safe, str)
        assert safe
        assert Path(safe).name == safe
        assert "/" not in safe
        assert "\\" not in safe
        assert ".." not in safe


def test_sanitize_filename_truncates_long_names():
    safe = sanitize_filename("a" * 400 + ".txt")
    assert len(safe) <= 200
    assert safe.endswith(".txt")


def test_validate_upload_extension_accepts_allowlist_only():
    assert set(ALLOWED_UPLOAD_EXTENSIONS) == {".pdf", ".docx", ".txt", ".md"}
    assert validate_upload_extension("a.TXT") == ".txt"
    assert validate_upload_extension("report.pdf") == ".pdf"
    assert validate_upload_extension("brief.DOCX") == ".docx"
    assert validate_upload_extension("notes.md") == ".md"

    for rejected in ("malware.exe", "script.py", "archive.zip", "noextension", "", " "):
        with pytest.raises(ValueError):
            validate_upload_extension(rejected)


# ── 9. Lifecycle, CORS and packaging ────────────────────────────────
def test_app_uses_lifespan_not_deprecated_on_event():
    assert backend_main.app.router.on_startup == []
    assert backend_main.app.router.on_shutdown == []

    source = inspect.getsource(backend_main)
    assert "@app.on_event" not in source
    assert "lifespan=lifespan" in source


def test_lifespan_creates_temp_data_directories(backend_env, tmp_path):
    for path in backend_env.values():
        assert not path.exists(), "fixture must not pre-create {path}".format(path=path)

    with TestClient(backend_main.app) as client:
        assert client.get("/health").status_code == 200

    for name, path in backend_env.items():
        assert path.is_dir(), "{name} was not created by the lifespan".format(name=name)
        assert path.is_relative_to(tmp_path)

    experiments = backend_env["EXPERIMENTS_PATH"]
    assert (experiments / "results").is_dir()
    assert (experiments / "logs").is_dir()


def test_cors_origins_never_allow_wildcard():
    origins = backend_main._cors_origins
    assert isinstance(origins, list)
    assert origins
    assert "*" not in origins


def test_requirements_keep_ml_extras_optional():
    lines = [
        line.strip()
        for line in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    ]

    assert "# Optional ML / Vector Extras" in lines

    for package in ("sentence-transformers", "torch", "transformers", "chromadb"):
        commented = [
            line
            for line in lines
            if line.startswith("# " + package + ">=")
        ]
        assert commented, "{package} must stay commented out".format(package=package)

        active = [
            line
            for line in lines
            if not line.startswith("#") and line.startswith(package)
        ]
        assert active == [], "{package} must not be an active requirement".format(
            package=package
        )
