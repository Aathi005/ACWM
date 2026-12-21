"""HTTP client for the ACWM frontend.

The Streamlit dashboard talks to the FastAPI backend exclusively over HTTP.
This module contains **no** Streamlit calls so it can be unit-tested and
re-used by page modules and scripts.

All public methods return :class:`APIResult` and never raise: network
failures, validation errors and unexpected backend responses are converted
into an honest, user-facing message while the raw payload is preserved in
:attr:`APIResult.detail`.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib.parse import quote

import httpx

from app.utils.logging_utils import get_logger

logger = get_logger("frontend.client")

#: Default backend location used by ``python run.py backend``.
DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"

#: Extensions the backend accepts for document upload.
SUPPORTED_UPLOAD_EXTENSIONS: Tuple[str, ...] = (".pdf", ".docx", ".txt", ".md")

#: Default request timeout in seconds.
DEFAULT_TIMEOUT = 60.0

_GENERIC_ERROR = "The backend request did not complete. Please try again."


# ── URL resolution ───────────────────────────────────────────────
def _clean_url(value: Any) -> str:
    """Return *value* as a trimmed URL without trailing slashes."""
    if not isinstance(value, str):
        return ""
    return value.strip().rstrip("/")


def resolve_backend_url(
    explicit: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> str:
    """Resolve the backend URL with ``explicit > BACKEND_URL > API_URL``.

    Blank or whitespace-only values are ignored.  This function never raises.
    """
    environ: Mapping[str, str]
    if env is not None:
        environ = env
    else:
        environ = os.environ

    candidates: List[Any] = [explicit]
    for name in ("BACKEND_URL", "API_URL"):
        try:
            candidates.append(environ.get(name))
        except Exception:  # noqa: BLE001 - exotic mapping must not raise
            candidates.append(None)

    for candidate in candidates:
        cleaned = _clean_url(candidate)
        if cleaned:
            return cleaned
    return DEFAULT_BACKEND_URL


def is_supported_upload(filename: str) -> bool:
    """Return ``True`` when *filename* has an extension the backend accepts."""
    if filename is None or not isinstance(filename, str):
        return False
    name = filename.strip()
    if not name:
        return False
    return name.lower().endswith(SUPPORTED_UPLOAD_EXTENSIONS)


# ── Result type ──────────────────────────────────────────────────
def format_validation_detail(detail: Any) -> str:
    """Flatten a FastAPI 422 detail payload into ``"field: message; ..."``.

    Accepts the standard ``[{"loc": [...], "msg": ..., "type": ...}]`` list,
    a single mapping, a plain string, or ``None``.  Never raises.
    """
    if detail is None:
        return ""
    if isinstance(detail, str):
        return detail.strip()
    if isinstance(detail, Mapping):
        return format_validation_detail([detail])
    if isinstance(detail, (list, tuple)):
        parts: List[str] = []
        for item in detail:
            if isinstance(item, Mapping):
                location = item.get("loc", item.get("field", item.get("path")))
                message = item.get("msg", item.get("message", ""))
                field = _format_location(location)
                text = str(message or "").strip()
                if field and text:
                    parts.append("{field}: {message}".format(field=field, message=text))
                elif text:
                    parts.append(text)
                elif field:
                    parts.append(field)
            elif item is not None:
                text = str(item).strip()
                if text:
                    parts.append(text)
        return "; ".join(parts)
    return str(detail)


def _format_location(location: Any) -> str:
    """Join a FastAPI ``loc`` tuple into a dotted field path."""
    if location is None:
        return ""
    if isinstance(location, (list, tuple)):
        tokens = [
            str(token)
            for token in location
            if str(token) not in ("body", "query", "path", "header", "cookie")
        ]
        return ".".join(tokens)
    return str(location)


@dataclass
class APIResult:
    """Outcome of a single backend call."""

    ok: bool
    status_code: Optional[int] = None
    data: Any = None
    error: Optional[str] = None
    detail: Any = None
    is_connection_error: bool = False
    elapsed_ms: Optional[float] = None

    def error_text(self) -> str:
        """Return the user-facing error message (never empty)."""
        if self.error and str(self.error).strip():
            return str(self.error).strip()
        return _GENERIC_ERROR


# ── Client ───────────────────────────────────────────────────────
class ACWMClient:
    """Thin, failure-tolerant HTTP client for the ACWM backend.

    Requests always use relative paths so an injected ``httpx`` client with a
    ``base_url`` (including FastAPI's ``TestClient``) works unchanged.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        http_client: Optional[httpx.Client] = None,
        timeout: Optional[float] = None,
    ) -> None:
        self.base_url = resolve_backend_url(base_url)
        self._closed = False
        self._owns_client = http_client is None
        if http_client is not None:
            self._http = http_client
        else:
            self._http = httpx.Client(
                base_url=self.base_url,
                timeout=timeout if timeout is not None else DEFAULT_TIMEOUT,
            )

    # -- lifecycle ---------------------------------------------------
    def close(self) -> None:
        """Close the internally created HTTP client (never an injected one)."""
        if self._owns_client and not self._closed:
            try:
                self._http.close()
            except Exception as exc:  # noqa: BLE001 - closing must not raise
                logger.warning("Failed to close the HTTP client: %s", type(exc).__name__)
        self._closed = True

    def __enter__(self) -> "ACWMClient":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, exc_tb: Any) -> bool:
        self.close()
        return False

    # -- endpoints ---------------------------------------------------
    def health(self) -> APIResult:
        """``GET /health``."""
        return self._request("GET", "/health")

    def stats(self) -> APIResult:
        """``GET /stats``.

        Same telemetry shape as ``/health``; provided for API completeness so
        callers can read the dedicated statistics endpoint without changing
        the existing ``/health`` contract.
        """
        return self._request("GET", "/stats")

    def get_settings(self) -> APIResult:
        """``GET /settings``."""
        return self._request("GET", "/settings")

    def list_documents(self) -> APIResult:
        """``GET /documents``."""
        return self._request("GET", "/documents")

    def document_chunks(self, doc_id: str) -> APIResult:
        """``GET /documents/{doc_id}/chunks``."""
        path = "/documents/{doc_id}/chunks".format(
            doc_id=quote(str(doc_id or ""), safe="")
        )
        return self._request("GET", path)

    def delete_document(self, doc_id: str) -> APIResult:
        """``DELETE /documents/{doc_id}``."""
        path = "/documents/{doc_id}".format(doc_id=quote(str(doc_id or ""), safe=""))
        return self._request("DELETE", path)

    def rebuild_index(self) -> APIResult:
        """``POST /documents/rebuild-index``."""
        return self._request("POST", "/documents/rebuild-index")

    def update_settings(self, payload: Mapping[str, Any]) -> APIResult:
        """``PUT /settings`` with a JSON body."""
        body = dict(payload) if isinstance(payload, Mapping) else {}
        return self._request("PUT", "/settings", json_body=body)

    def upload_document(
        self,
        filename: str,
        content: bytes,
        content_type: Optional[str] = None,
    ) -> APIResult:
        """``POST /documents/upload`` with a single file in the ``files`` field."""
        name = str(filename or "")
        if not is_supported_upload(name):
            extension = os.path.splitext(name.strip())[1].lower() if name.strip() else ""
            return APIResult(
                ok=False,
                error=(
                    "Unsupported file type '{ext}'. Allowed types: {allowed}.".format(
                        ext=extension or "<none>",
                        allowed=", ".join(SUPPORTED_UPLOAD_EXTENSIONS),
                    )
                ),
            )

        body = _coerce_bytes(content)
        files = {
            "files": (
                name,
                body,
                content_type or "application/octet-stream",
            )
        }
        return self._request("POST", "/documents/upload", files=files)

    def query(
        self,
        query: str,
        method: str = "acwm",
        skip_generation: bool = False,
        budget_override: Optional[int] = None,
        candidate_pool_size: Optional[int] = None,
    ) -> APIResult:
        """``POST /query`` with a JSON body.

        ``budget_override`` and ``candidate_pool_size`` are the experimental
        per-query ACWM overrides; they are only added to the body when the
        caller actually set them, so the payload is byte-identical to the
        Phase-5 contract whenever no override is requested.
        """
        body: Dict[str, Any] = {
            "query": str(query or ""),
            "method": str(method or "acwm"),
            "skip_generation": bool(skip_generation),
        }
        if budget_override is not None:
            coerced_budget = _coerce_int(budget_override)
            if coerced_budget is not None:
                body["budget_override"] = coerced_budget
        if candidate_pool_size is not None:
            coerced_pool = _coerce_int(candidate_pool_size)
            if coerced_pool is not None:
                body["candidate_pool_size"] = coerced_pool
        return self._request("POST", "/query", json_body=body)

    def benchmark(
        self,
        methods: Optional[List[str]] = None,
        num_samples: int = 10,
        dataset_split: str = "dev",
        use_builtin_fixture: bool = False,
        seed: Optional[int] = 42,
    ) -> APIResult:
        """``POST /benchmark``.

        ``methods`` is only sent when provided (the backend then uses its own
        default list).  ``use_builtin_fixture`` is always sent so the backend
        never has to guess which corpus to evaluate; ``seed`` is sent whenever
        it is not ``None`` so the recorded provenance matches the run.
        """
        body: Dict[str, Any] = {
            "num_samples": int(num_samples),
            "dataset_split": str(dataset_split or "dev"),
            "use_builtin_fixture": bool(use_builtin_fixture),
        }
        if methods is not None:
            body["methods"] = [str(method) for method in methods]
        if seed is not None:
            try:
                body["seed"] = int(seed)
            except (TypeError, ValueError):
                logger.warning("Ignoring a non-integer benchmark seed.")
        return self._request("POST", "/benchmark", json_body=body)

    # -- internals ---------------------------------------------------
    def _request(
        self,
        method: str,
        path: str,
        json_body: Optional[Any] = None,
        files: Optional[Any] = None,
    ) -> APIResult:
        kwargs: Dict[str, Any] = {}
        if json_body is not None:
            kwargs["json"] = json_body
        if files is not None:
            kwargs["files"] = files

        try:
            started = time.perf_counter()
            response = self._http.request(method, path, **kwargs)
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        except httpx.RequestError as exc:
            logger.warning(
                "Cannot reach the ACWM backend (%s %s): %s",
                method,
                path,
                type(exc).__name__,
            )
            return APIResult(
                ok=False,
                error=(
                    "Cannot reach the ACWM backend at {url}. "
                    "Start it with: python run.py backend".format(url=self.base_url)
                ),
                is_connection_error=True,
                detail=type(exc).__name__,
            )
        except Exception as exc:  # noqa: BLE001 - the UI must never crash
            logger.warning(
                "Unexpected frontend error on %s %s: %s",
                method,
                path,
                type(exc).__name__,
            )
            return APIResult(
                ok=False,
                error=_GENERIC_ERROR,
                detail=type(exc).__name__,
            )

        return self._interpret(response, elapsed_ms=elapsed_ms)

    def _interpret(
        self,
        response: httpx.Response,
        elapsed_ms: Optional[float] = None,
    ) -> APIResult:
        status = getattr(response, "status_code", None)
        payload: Any = None
        raw_text = ""
        try:
            raw_text = response.text or ""
        except Exception:  # noqa: BLE001 - body may be unreadable
            raw_text = ""
        try:
            if response.content:
                payload = response.json()
        except Exception:  # noqa: BLE001 - non-JSON bodies are kept as text
            payload = None

        if status is not None and 200 <= status < 300:
            logger.debug("Backend call succeeded with HTTP %s.", status)
            return APIResult(
                ok=True,
                status_code=status,
                data=payload,
                elapsed_ms=elapsed_ms,
            )

        detail = _extract_detail(payload, raw_text)
        logger.warning("Backend returned HTTP %s.", status)
        return APIResult(
            ok=False,
            status_code=status,
            error=self._error_message(status, detail),
            detail=detail,
            elapsed_ms=elapsed_ms,
        )

    def _error_message(self, status: Optional[int], detail: Any) -> str:
        detail_text = format_validation_detail(detail).strip()
        if status == 400:
            return detail_text or "The backend rejected the request (HTTP 400)."
        if status == 404:
            if detail_text:
                return "{detail} (HTTP 404)".format(detail=detail_text)
            return "The requested resource was not found (HTTP 404)."
        if status == 413:
            if detail_text:
                return (
                    "The upload is too large (HTTP 413): {detail} "
                    "Try a smaller file.".format(detail=detail_text)
                )
            return (
                "The upload is too large: the backend rejected the file (HTTP 413). "
                "Try a smaller file."
            )
        if status == 422:
            return detail_text or "The request failed validation (HTTP 422)."
        if status == 501:
            return "Not implemented yet: " + (
                detail_text or "this endpoint is not available in the current phase."
            )
        if status is None:
            return _GENERIC_ERROR
        return "Request failed (HTTP {code}).".format(code=status)


def _coerce_int(value: Any) -> Optional[int]:
    """Return *value* as an ``int``, or ``None`` when it is not numeric.

    Booleans are rejected on purpose: ``True`` is never a meaningful budget or
    candidate-pool size, so it must not silently become ``1``.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _coerce_bytes(content: Any) -> bytes:
    """Return *content* as ``bytes`` without ever raising."""
    if isinstance(content, (bytes, bytearray, memoryview)):
        return bytes(content)
    if content is None:
        return b""
    try:
        return str(content).encode("utf-8")
    except Exception:  # noqa: BLE001 - defensive only
        return b""


def _extract_detail(payload: Any, raw_text: str) -> Any:
    """Pull the FastAPI ``detail`` out of an error payload."""
    if isinstance(payload, Mapping):
        if "detail" in payload:
            return payload.get("detail")
        return dict(payload)
    if payload is not None:
        return payload
    text = (raw_text or "").strip()
    return text or None


def get_client(
    base_url: Optional[str] = None,
    http_client: Optional[httpx.Client] = None,
) -> ACWMClient:
    """Return a new :class:`ACWMClient` (plain factory, no caching)."""
    return ACWMClient(base_url=base_url, http_client=http_client)


# ── Response payload helpers (pure, streamlit-free) ───────────────
#: Shown when a benchmark run used deterministic fallback embeddings.
BENCHMARK_FALLBACK_WARNING = (
    "Fallback embeddings were used for this benchmark run. The semantic "
    "similarity, MMR redundancy and Recall@5 values are placeholder-quality and "
    "are NOT valid semantic benchmark results. Install the configured "
    "sentence-transformers model and re-run before citing any number."
)

#: Shown when a benchmark run used the deterministic mock LLM provider.
BENCHMARK_MOCK_WARNING = (
    "The deterministic mock LLM provider produced the answers for this benchmark "
    "run. The LLM-judged metrics (answer relevance and faithfulness) are "
    "unavailable here, so any answer text is a placeholder; treat the run as a "
    "pipeline plumbing check, not as a scientific result."
)


def _is_blank(value: Any) -> bool:
    """Return ``True`` for ``None`` or a whitespace-only string."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    return False


def result_method(payload: Any) -> str:
    """Return the method that produced a ``/query`` payload.

    Looks at the top-level ``method`` field first, then at ``metadata.method``.
    Returns ``""`` when the backend did not report one (never raises, so the UI
    can say the value is unavailable instead of guessing ``acwm``).
    """
    if not isinstance(payload, Mapping):
        return ""
    method = payload.get("method")
    if not _is_blank(method):
        return str(method).strip()
    metadata = payload.get("metadata")
    if isinstance(metadata, Mapping):
        inner = metadata.get("method")
        if not _is_blank(inner):
            return str(inner).strip()
    return ""


def benchmark_integrity_warnings(payload: Mapping[str, Any]) -> List[str]:
    """Return scientifically-honest warnings for a ``/benchmark`` payload.

    Both the top-level flags and the ``metadata`` flags are inspected, because
    the backend reports ``embedding_fallback`` / ``is_mock`` in both places.
    The function never raises: ``None``, strings and other non-mappings simply
    produce no warnings.
    """
    warnings: List[str] = []
    if not isinstance(payload, Mapping):
        return warnings
    metadata = payload.get("metadata")
    meta: Mapping[str, Any] = metadata if isinstance(metadata, Mapping) else {}

    def flagged(key: str) -> bool:
        try:
            if bool(payload.get(key)):
                return True
            return bool(meta.get(key))
        except Exception:  # noqa: BLE001 - exotic mappings must not raise
            return False

    if flagged("embedding_fallback"):
        warnings.append(BENCHMARK_FALLBACK_WARNING)
    if flagged("is_mock"):
        warnings.append(BENCHMARK_MOCK_WARNING)
    return warnings
