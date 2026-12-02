"""Client-side validation and payload mapping for ACWM settings.

Pure functions only: no Streamlit imports, no network access.  The backend
re-validates every payload; this module exists to give immediate, specific
feedback and to translate the UI field names into the API field names.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

#: Providers the backend accepts (mirrors ``_SUPPORTED_LLM_PROVIDERS``).
LLM_PROVIDER_CHOICES: Tuple[str, ...] = ("mock", "openai", "google", "local")

_WEIGHT_KEYS: Tuple[str, ...] = ("alpha", "beta", "gamma")

#: UI key -> API key for fields that are renamed on the wire.
_RENAMED_KEYS: Tuple[Tuple[str, str], ...] = (
    ("budget_min_tokens", "budget_min_tokens"),
    ("budget_min", "budget_min_tokens"),
    ("budget_max_tokens", "budget_max_tokens"),
    ("budget_max", "budget_max_tokens"),
)

#: Fields forwarded unchanged when present.
_PASSTHROUGH_KEYS: Tuple[str, ...] = (
    "alpha",
    "beta",
    "gamma",
    "mmr_lambda",
    "chunk_size",
    "chunk_overlap",
    "candidate_pool_size",
    "llm_provider",
    "embedding_model",
)


def _as_float(value: Any) -> Optional[float]:
    """Return *value* as a float, or ``None`` when it is not numeric."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _as_int(value: Any) -> Optional[int]:
    """Return *value* as an int, or ``None`` when it is not numeric."""
    number = _as_float(value)
    if number is None:
        return None
    try:
        return int(number)
    except (TypeError, ValueError, OverflowError):
        return None


def _pick(values: Mapping[str, Any], *keys: str) -> Tuple[bool, Any]:
    """Return ``(present, value)`` for the first present key."""
    for key in keys:
        if key in values:
            return True, values.get(key)
    return False, None


def validate_settings(values: Mapping[str, Any]) -> List[str]:
    """Return human-readable validation errors for a settings mapping.

    An empty list means the values are acceptable.  Missing keys are ignored,
    so ``validate_settings({}) == []``.  The rules mirror the backend:
    weights in ``[0, 1]`` summing to 1, budgets ordered, MMR lambda in
    ``[0, 1]``, chunk overlap smaller than the chunk size, a known provider
    and a non-empty embedding model.
    """
    errors: List[str] = []
    if not isinstance(values, Mapping):
        return ["Settings values must be a mapping of field names to values."]

    weights: Dict[str, float] = {}
    for key in _WEIGHT_KEYS:
        if key not in values:
            continue
        number = _as_float(values.get(key))
        if number is None:
            errors.append("{key} must be a number between 0 and 1.".format(key=key))
            continue
        weights[key] = number
        if number < 0.0 or number > 1.0:
            errors.append("{key} must be between 0.0 and 1.0 (got {v}).".format(
                key=key, v=number
            ))

    if len(weights) == len(_WEIGHT_KEYS):
        total = weights["alpha"] + weights["beta"] + weights["gamma"]
        if abs(total - 1.0) > 1e-6:
            errors.append(
                "alpha + beta + gamma must equal 1.0 (got {total:.6f}).".format(
                    total=total
                )
            )

    if "mmr_lambda" in values:
        lambda_value = _as_float(values.get("mmr_lambda"))
        if lambda_value is None:
            errors.append("mmr_lambda must be a number between 0 and 1.")
        elif lambda_value < 0.0 or lambda_value > 1.0:
            errors.append(
                "mmr_lambda must be between 0.0 and 1.0 (got {v}).".format(v=lambda_value)
            )

    has_min, min_value = _pick(values, "budget_min_tokens", "budget_min")
    has_max, max_value = _pick(values, "budget_max_tokens", "budget_max")

    budget_min: Optional[int] = None
    budget_max: Optional[int] = None
    if has_min:
        budget_min = _as_int(min_value)
        if budget_min is None:
            errors.append("budget_min_tokens must be a whole number.")
        elif budget_min < 1:
            errors.append("budget_min_tokens must be at least 1.")
    if has_max:
        budget_max = _as_int(max_value)
        if budget_max is None:
            errors.append("budget_max_tokens must be a whole number.")
    if budget_min is not None and budget_max is not None and budget_max < budget_min:
        errors.append("budget_max_tokens must be greater than or equal to budget_min_tokens.")

    chunk_size: Optional[int] = None
    if "chunk_size" in values:
        chunk_size = _as_int(values.get("chunk_size"))
        if chunk_size is None:
            errors.append("chunk_size must be a whole number.")
        elif chunk_size < 1:
            errors.append("chunk_size must be at least 1.")

    if "chunk_overlap" in values:
        overlap = _as_int(values.get("chunk_overlap"))
        if overlap is None:
            errors.append("chunk_overlap must be a whole number.")
        else:
            if overlap < 0:
                errors.append("chunk_overlap must be 0 or greater.")
            if chunk_size is not None and overlap >= chunk_size:
                errors.append("chunk_overlap must be smaller than chunk_size.")

    if "llm_provider" in values:
        provider = values.get("llm_provider")
        if not isinstance(provider, str) or not provider.strip():
            errors.append("llm_provider must be one of: {choices}.".format(
                choices=", ".join(LLM_PROVIDER_CHOICES)
            ))
        elif provider.strip() not in LLM_PROVIDER_CHOICES:
            errors.append("llm_provider must be one of: {choices}.".format(
                choices=", ".join(LLM_PROVIDER_CHOICES)
            ))

    if "embedding_model" in values:
        model = values.get("embedding_model")
        if not isinstance(model, str) or not model.strip():
            errors.append("embedding_model must be a non-empty name.")

    return errors


def settings_payload(values: Mapping[str, Any]) -> Dict[str, Any]:
    """Map UI settings values onto the ``PUT /settings`` payload.

    ``budget_min``/``budget_max`` are emitted as ``budget_min_tokens`` /
    ``budget_max_tokens`` (the API field names).  ``None`` and empty-string
    values are dropped so a partial form never overwrites unrelated fields.
    """
    payload: Dict[str, Any] = {}
    if not isinstance(values, Mapping):
        return payload

    for key in _PASSTHROUGH_KEYS:
        if key not in values:
            continue
        value = values.get(key)
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        payload[key] = value.strip() if isinstance(value, str) else value

    for ui_key, api_key in _RENAMED_KEYS:
        if api_key in payload:
            continue
        if ui_key not in values:
            continue
        value = values.get(ui_key)
        if value is None:
            continue
        payload[api_key] = value

    return payload
