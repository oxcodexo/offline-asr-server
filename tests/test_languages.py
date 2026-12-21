from __future__ import annotations

import pytest

from asr_gateway.languages import normalize_language, normalize_language_hint


def test_language_codes_are_normalized_to_canonical_forms() -> None:
    assert normalize_language(" EN ") == "en"
    assert normalize_language("French") == "fr"
    assert normalize_language("Darija") == "ary"
    assert normalize_language("moroccan_arabic") == "ary"
    assert normalize_language("ar_MA") == "ar-ma"
    assert normalize_language("zh-CN") == "zh-cn"


def test_missing_language_hint_stays_missing() -> None:
    assert normalize_language_hint(None) is None
    assert normalize_language_hint("") is None
    assert normalize_language_hint("   ") is None


@pytest.mark.parametrize("value", ["", "e", "en--US", "english!", "12"])
def test_invalid_language_codes_are_rejected(value: str) -> None:
    with pytest.raises(ValueError):
        normalize_language(value)
