"""Preprocessing service wrapper."""

from __future__ import annotations

from ml.preprocessing import DEFAULT_MAX_CHARS, PreprocessedResult, preprocess_text


def preprocess_comment(
    text: str,
    language: str = "auto",
    max_chars: int = DEFAULT_MAX_CHARS,
) -> PreprocessedResult:
    """Validate and preprocess incoming comment text."""
    return preprocess_text(text=text, language=language, max_chars=max_chars)
