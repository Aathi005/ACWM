"""OpenAI chat-completions provider adapter (HTTP transport via ``httpx``).

Client contract (for tests / dependency injection)::

    client.post(url, json=<dict>, headers=<dict>, timeout=<float>)

must return an object exposing ``status_code`` (int), ``text`` (str) and
``json()``; ``close()`` is called only when the adapter created the client.

No API key is ever written to logs or error messages.  Python 3.9.6
compatible.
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

__all__ = ["OpenAIProvider"]

_DEFAULT_BASE_URL = "https://api.openai.com/v1"
_DEFAULT_MODEL = "gpt-4o-mini"


class OpenAIProvider:
    """Generate answers with the OpenAI ``/chat/completions`` endpoint."""

    name = "openai"

    def __init__(self, settings: Any = None, client: Any = None) -> None:
        self.settings = settings
        self._client = client

    # -- configuration -------------------------------------------------
    def _api_key(self) -> str:
        return str(setting(self.settings, "openai_api_key", "") or "").strip()

    def _base_url(self) -> str:
        base = setting(self.settings, "openai_base_url", _DEFAULT_BASE_URL)
        return str(base or _DEFAULT_BASE_URL).rstrip("/")

    def _model(self) -> str:
        model = setting(self.settings, "openai_model", _DEFAULT_MODEL)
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
                "OpenAI provider requires OPENAI_API_KEY (settings.openai_api_key). "
                "Configure it or use LLM_PROVIDER=mock."
            )

        model = self._model()
        url = "{base}/chat/completions".format(base=self._base_url())
        headers = {
            "Authorization": "Bearer {key}".format(key=self._api_key()),
            "Content-Type": "application/json",
        }
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens or 512,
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
                    "OpenAI request failed ({kind}). Check connectivity and "
                    "configuration.".format(kind=type(exc).__name__)
                ) from exc

            code = status_code(response)
            if code < 200 or code >= 300:
                raise ProviderRequestError(
                    "OpenAI request failed with status {code}: {excerpt}".format(
                        code=code,
                        excerpt=response_excerpt(
                            response, secrets=(self._api_key(),)
                        ) or "<empty>",
                    )
                )

            data = response_json(response, "OpenAI", secrets=(self._api_key(),))
            answer_text = self._extract_text(data)
            if not answer_text or not answer_text.strip():
                raise ProviderRequestError(
                    "OpenAI provider returned an empty answer."
                )

            usage = data.get("usage") if isinstance(data, dict) else None
            prompt_tokens = None
            completion_tokens = None
            if isinstance(usage, dict):
                prompt_tokens = int_or_none(usage.get("prompt_tokens"))
                completion_tokens = int_or_none(usage.get("completion_tokens"))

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
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return ""
        first = choices[0]
        if not isinstance(first, dict):
            return ""
        message = first.get("message")
        if not isinstance(message, dict):
            return ""
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    parts.append(part["text"])
            return "".join(parts)
        return ""
