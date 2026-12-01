"""Phase-1 SettingsUpdate alias contract tests.

Pydantic v2. Strict Python 3.9.6: no ``X | Y``; no ``list[``/``dict[``/
``tuple[``/``type[``. Canonical output field names are ``budget_min_tokens`` /
``budget_max_tokens``; backwards-compatible aliases accepted on input.
"""
from __future__ import annotations

import app.backend.main as backend_main
from app.backend.schemas.api_schemas import SettingsUpdate
from app.utils.config import ACWMSettings, get_settings


def test_settings_update_canonical_budget_tokens():
    m = SettingsUpdate(**{"budget_min_tokens": 256, "budget_max_tokens": 2048})
    dumped = m.model_dump(exclude_none=True)
    assert dumped == {"budget_min_tokens": 256, "budget_max_tokens": 2048}
    assert "budget_min" not in dumped
    assert "budget_max" not in dumped


def test_settings_update_backwards_compatible_budget_min_max():
    m = SettingsUpdate(**{"budget_min": 256, "budget_max": 2048})
    dumped = m.model_dump(exclude_none=True)
    assert dumped == {"budget_min_tokens": 256, "budget_max_tokens": 2048}
    assert "budget_min" not in dumped
    assert "budget_max" not in dumped


def test_settings_update_uppercase_canonical_aliases():
    m = SettingsUpdate(**{"BUDGET_MIN_TOKENS": 256, "BUDGET_MAX_TOKENS": 2048})
    dumped = m.model_dump(exclude_none=True)
    assert dumped == {"budget_min_tokens": 256, "budget_max_tokens": 2048}


def test_settings_update_uppercase_legacy_aliases():
    m = SettingsUpdate(**{"BUDGET_MIN": 256, "BUDGET_MAX": 2048})
    dumped = m.model_dump(exclude_none=True)
    assert dumped == {"budget_min_tokens": 256, "budget_max_tokens": 2048}


def test_settings_update_populate_by_name_and_no_emitted_aliases():
    assert SettingsUpdate.model_config["populate_by_name"] is True
    m = SettingsUpdate(budget_min_tokens=256, budget_max_tokens=2048)
    dumped = m.model_dump(exclude_none=True)
    assert "budget_min_tokens" in dumped
    assert "budget_max_tokens" in dumped
    assert "budget_min" not in dumped
    assert "budget_max" not in dumped


def test_settings_update_alias_choices_registered():
    f_min = SettingsUpdate.model_fields["budget_min_tokens"]
    f_max = SettingsUpdate.model_fields["budget_max_tokens"]
    # Pydantic v2 AliasChoices; verify legacy names are accepted via construction.
    assert SettingsUpdate(**{"budget_min": 1}).budget_min_tokens == 1
    assert SettingsUpdate(**{"BUDGET_MIN": 1}).budget_min_tokens == 1
    assert SettingsUpdate(**{"BUDGET_MIN_TOKENS": 1}).budget_min_tokens == 1
    assert SettingsUpdate(**{"budget_min_tokens": 1}).budget_min_tokens == 1
    assert f_min is not None and f_max is not None


def test_get_config_uses_app_utils_config_settings():
    backend_main._state.clear()
    get_settings.cache_clear()
    cfg = backend_main._get_config()
    assert isinstance(cfg, ACWMSettings)
    assert cfg.llm_provider == "mock"
    assert cfg.budget_min_tokens == 256
    assert cfg.budget_max_tokens == 2048
    assert ACWMSettings.model_config["populate_by_name"] is True
    backend_main._state.clear()
