"""Local (Ollama-style) provider adapter with OpenAI-compatible fallback.

Posts to ``{local_llm_url}/api/generate`` and accepts either the native
Ollama ``{"response": "..."}`` payload or an OpenAI-compatible
``choices[0].message.content`` payload.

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

__all__ = ["LocalProvider"]

_DEFAULT_MODEL = "llama3"


class LocalProvider:
    """Generate answers with a locally hosted LLM HTTP server."""

    name = "local"

    def __init__(self, settings: Any = None, client: Any = None) -> None:
        self.settings = settings
        self._client = client

    # -- configuration -------------------------------------------------
    def _base_url(self) -> str:
        url = setting(self.settings, "local_llm_url", "")
        return str(url or "").strip().rstrip("/")

    def _model(self) -> str:
        model = setting(self.settings, "local_llm_model", _DEFAULT_MODEL)
        return str(model or _DEFAULT_MODEL)

    def _timeout(self) -> float:
        try:
            value = float(setting(self.settings, "request_timeout_seconds", 30.0))
        except (TypeError, ValueError):
            return 30.0
        return value if value > 0 else 30.0

    def is_available(self) -> bool:
        """Pure configuration check: never performs a network probe."""
        return bool(self._base_url())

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
                "Local provider requires LOCAL_LLM_URL (settings.local_llm_url). "
                "Configure it or use LLM_PROVIDER=mock."
            )

        model = self._model()
        url = "{base}/api/generate".format(base=self._base_url())
        headers = {"Content-Type": "application/json"}
        body = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens or 512,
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
                    "Local LLM request failed ({kind}). Check that the configured "
                    "LOCAL_LLM_URL is reachable.".format(kind=type(exc).__name__)
                ) from exc

            code = status_code(response)
            if code < 200 or code >= 300:
                raise ProviderRequestError(
                    "Local LLM request failed with status {code}: {excerpt}".format(
                        code=code,
                        excerpt=response_excerpt(response) or "<empty>",
                    )
                )

            data = response_json(response, "Local")
            answer_text = self._extract_text(data)
            if not answer_text or not answer_text.strip():
                raise ProviderRequestError(
                    "Local LLM provider returned an empty answer."
                )

            prompt_tokens = None
            completion_tokens = None
            if isinstance(data, dict):
                prompt_tokens = int_or_none(data.get("prompt_eval_count"))
                completion_tokens = int_or_none(data.get("eval_count"))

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
        native = data.get("response")
        if isinstance(native, str):
            return native
        # OpenAI-compatible fallback (e.g. llama.cpp / vLLM / LM Studio).
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                message = first.get("message")
                if isinstance(message, dict) and isinstance(message.get("content"), str):
                    return message["content"]
        return ""
