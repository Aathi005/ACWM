"""Google Gemini provider adapter (HTTP transport via ``httpx``).

The API key is sent only in the ``x-goog-api-key`` header – never in the URL,
logs or error text.

Client contract is the same as :mod:`app.generation.providers.openai`.
Python 3.9.6 compatible.
"""

from typing import Any, Optional

from app.acwm.schemas import Answer
from app.generation.providers.base import (
    ProviderConfigurationError,
    ProviderRequestError,
    close_client,
    int_or_none,
    make_client,
    response_excerpt,
    response_json,
    setting,
    status_code,
)

__all__ = ["GoogleProvider"]

_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_DEFAULT_MODEL = "gemini-1.5-flash"


class GoogleProvider:
    """Generate answers with the Gemini ``generateContent`` endpoint."""

    name = "google"

    def __init__(self, settings: Any = None, client: Any = None) -> None:
        self.settings = settings
        self._client = client

    # -- configuration -------------------------------------------------
    def _api_key(self) -> str:
        return str(setting(self.settings, "google_api_key", "") or "").strip()

    def _base_url(self) -> str:
        base = setting(self.settings, "google_base_url", _DEFAULT_BASE_URL)
        return str(base or _DEFAULT_BASE_URL).rstrip("/")

    def _model(self) -> str:
        model = setting(self.settings, "google_model", _DEFAULT_MODEL)
        return str(model or _DEFAULT_MODEL)

    def _timeout(self) -> float:
        try:
            value = float(setting(self.settings, "request_timeout_seconds", 30.0))
        except (TypeError, ValueError):
            return 30.0
        return value if value > 0 else 30.0

    def is_available(self) -> bool:
        """Pure credential check: never performs a network probe."""
        return bool(self._api_key())

    # -- generation ----------------------------------------------------
    def generate(
        self,
        *,
        prompt: str,
        query: Optional[str] = None,
        context: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: float = 0.0,
    ) -> Answer:
        if not self.is_available():
            raise ProviderConfigurationError(
                "Google provider requires GOOGLE_API_KEY (settings.google_api_key). "
                "Configure it or use LLM_PROVIDER=mock."
            )

        model = self._model()
        url = "{base}/models/{model}:generateContent".format(
            base=self._base_url(), model=model
        )
        headers = {
            "x-goog-api-key": self._api_key(),
            "Content-Type": "application/json",
        }
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens or 512,
            },
        }

        client, owned = self._client, False
        if client is None:
            client, owned = make_client(self.settings)
        try:
            try:
                response = client.post(
                    url,
                    json=body,
                    headers=headers,
                    timeout=self._timeout(),
                )
            except Exception as exc:  # noqa: BLE001 - transport failure
                raise ProviderRequestError(
                    "Google request failed ({kind}). Check connectivity and "
                    "configuration.".format(kind=type(exc).__name__)
                ) from exc

            code = status_code(response)
            if code < 200 or code >= 300:
                raise ProviderRequestError(
                    "Google request failed with status {code}: {excerpt}".format(
                        code=code,
                        excerpt=response_excerpt(
                            response, secrets=(self._api_key(),)
                        ) or "<empty>",
                    )
                )

            data = response_json(response, "Google", secrets=(self._api_key(),))
            answer_text = self._extract_text(data)
            if not answer_text or not answer_text.strip():
                raise ProviderRequestError(
                    "Google provider returned an empty answer."
                )

            usage = data.get("usageMetadata") if isinstance(data, dict) else None
            prompt_tokens = None
            completion_tokens = None
            if isinstance(usage, dict):
                prompt_tokens = int_or_none(usage.get("promptTokenCount"))
                completion_tokens = int_or_none(usage.get("candidatesTokenCount"))

            return Answer(
                answer=answer_text,
                sources=[],
                is_mock=False,
                provider=self.name,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
        finally:
            if owned:
                close_client(client)

    @staticmethod
    def _extract_text(data: Any) -> str:
        if not isinstance(data, dict):
            return ""
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            return ""
        first = candidates[0]
        if not isinstance(first, dict):
            return ""
        content = first.get("content")
        if not isinstance(content, dict):
            return ""
        parts = content.get("parts")
        if not isinstance(parts, list):
            return ""
        chunks = []
        for part in parts:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                chunks.append(part["text"])
        return "".join(chunks)
