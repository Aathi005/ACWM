"""Upload filename sanitisation and extension validation.

Python 3.9.6 compatible.
"""

import re
from pathlib import Path

__all__ = [
    "ALLOWED_UPLOAD_EXTENSIONS",
    "sanitize_filename",
    "validate_upload_extension",
]

ALLOWED_UPLOAD_EXTENSIONS = (".pdf", ".docx", ".txt", ".md")

_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._ -]")
_MAX_FILENAME_LENGTH = 200


def sanitize_filename(name: str) -> str:
    """Return a filesystem-safe version of *name*.

    Directory components are stripped, unsafe characters are replaced with
    ``_``, leading/trailing dots and spaces are removed and recognized
    extensions are lowercased.  Never returns an empty or ``.``/``..`` name.
    """
    base = Path(str(name or "")).name

    raw_suffix = Path(base).suffix
    recognized = bool(raw_suffix) and raw_suffix.lower() in ALLOWED_UPLOAD_EXTENSIONS
    stem = base[: -len(raw_suffix)] if recognized else base

    stem = _UNSAFE_CHARS.sub("_", stem).strip(" .")
    if not stem:
        stem = "document"

    if recognized:
        suffix = raw_suffix.lower()
        keep = max(1, _MAX_FILENAME_LENGTH - len(suffix))
        stem = stem[:keep].strip(" .") or "document"
        return stem + suffix

    return stem[:_MAX_FILENAME_LENGTH].strip(" .") or "document"


def validate_upload_extension(filename: str) -> str:
    """Return the lowercase extension of *filename* if it is allowed.

    Raises :class:`ValueError` for missing or unsupported extensions.
    """
    suffix = Path(str(filename or "")).suffix.lower()
    if not suffix or suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError(
            "Unsupported upload extension: {ext}".format(ext=suffix or "<none>")
        )
    return suffix
