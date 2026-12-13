"""Automated tests for multilingual NLP preprocessing and language identification."""

from __future__ import annotations

import pytest

from ml.language_detection import detect_language
from ml.preprocessing import clean_text, preprocess_text


def test_english_input():
    res = preprocess_text("Your behavior is disgusting")
    assert res.language == "English"
    assert res.script == "Latin"
    assert res.cleaned_text == "Your behavior is disgusting"


def test_hindi_native_script_input():
    res = preprocess_text("तुम बहुत बुरे हो")
    assert res.language == "Hindi"
    assert res.script == "Devanagari"
    assert "तुम" in res.cleaned_text


def test_kannada_native_script_input():
    res = preprocess_text("ನೀನು ತುಂಬಾ ಕೆಟ್ಟವನು")
    assert res.language == "Kannada"
    assert res.script == "Kannada"
    assert "ಕೆಟ್ಟವನು" in res.cleaned_text


def test_roman_hindi_input():
    res = preprocess_text("Tum bahut bure ho")
    assert res.language == "Roman Hindi"
    assert res.script == "Latin"
    assert res.cleaned_text == "Tum bahut bure ho"


def test_roman_kannada_input():
    res = preprocess_text("Neenu tumba kettavanu")
    assert res.language == "Roman Kannada"
    assert res.script == "Latin"
    assert res.cleaned_text == "Neenu tumba kettavanu"


def test_hindi_english_code_mixed_input():
    res = preprocess_text("Yaar tum bahut stupid ho")
    assert res.language == "Hindi-English Code-Mixed"
    assert res.is_code_mixed is True


def test_kannada_english_code_mixed_input():
    res = preprocess_text("Bro neenu tumba stupid mathadtiya")
    assert res.language == "Kannada-English Code-Mixed"
    assert res.is_code_mixed is True


def test_empty_and_whitespace_input_rejected():
    with pytest.raises(ValueError):
        preprocess_text("")
    with pytest.raises(ValueError):
        preprocess_text("    \n\t   ")


def test_extremely_long_input_truncated_safely():
    long_text = ("This comment is terrible! " * 400).strip()
    res = preprocess_text(long_text, max_chars=5000)
    assert res.was_truncated is True
    assert len(res.cleaned_text) <= 5000


def test_unsupported_language_detection():
    res = detect_language("こんにちは世界これはテストです")
    assert res.language == "Unsupported"
    assert res.script == "Other"


def test_uncertain_short_ambiguous_input():
    res = detect_language("xyz")
    assert res.language == "Uncertain"
    assert res.is_uncertain is True


def test_gentle_cleaning_preserves_emojis_slang_and_repeated_chars():
    raw = "Hey @john_doe check https://example.com stuuupid!!!!! 😡🔥"
    cleaned = clean_text(raw)
    assert "@user" in cleaned
    assert "[URL]" in cleaned
    assert "stuuupid!!!" in cleaned
    assert "😡" in cleaned
    assert "🔥" in cleaned


def test_manual_language_override():
    res = preprocess_text("Tum bahut bure ho", language="Hindi-English Code-Mixed")
    assert res.language == "Hindi-English Code-Mixed"
    assert res.language_source == "user"
