"""NLP preprocessing module preserving emojis, slang, punctuation, and multilingual scripts."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Optional

from ml.language_detection import (
    SUPPORTED_LANGUAGES,
    LanguageDetectionResult,
    detect_language,
)

# Regex patterns for gentle cleaning
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
# Match @mentions while avoiding email addresses like user@domain.com
_MENTION_RE = re.compile(r"(?<![A-Za-z0-9._%+-])@[A-Za-z0-9_.-]+")
_WHITESPACE_RE = re.compile(r"\s+")
# Collapse 4+ repeated identical punctuation marks to max 3 (preserves emphasis like !!! or ???)
_REPEAT_PUNCT_RE = re.compile(r"([!?.])\1{3,}")
# Strip non-printable control characters except standard whitespace and ZWJ/ZWNJ
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

DEFAULT_MAX_CHARS = 5000


@dataclass
class PreprocessedResult:
    original_text: str
    cleaned_text: str
    language: str
    script: str
    language_confidence: float
    is_code_mixed: bool
    is_uncertain: bool
    was_truncated: bool
    char_count: int
    language_source: str  # "auto" or "user"


def validate_input(text: object, max_chars: int = DEFAULT_MAX_CHARS) -> tuple[str, bool]:
    """Validate raw input text and apply character-length safeguard."""
    if text is None or not isinstance(text, str):
        raise ValueError("Input text must be a non-empty string.")
    stripped = text.strip()
    if not stripped:
        raise ValueError("Input text cannot be empty or whitespace only.")
    was_truncated = len(stripped) > max_chars
    if was_truncated:
        stripped = stripped[:max_chars].rstrip()
    return stripped, was_truncated


def normalize_unicode(text: str) -> str:
    """Apply NFC Unicode normalization and strip unsafe control characters."""
    normalized = unicodedata.normalize("NFC", text)
    return _CONTROL_CHARS_RE.sub("", normalized)


def replace_urls(text: str, replacement: str = "[URL]") -> str:
    """Replace URLs with a uniform token while preserving surrounding context."""
    return _URL_RE.sub(replacement, text)


def replace_mentions(text: str, replacement: str = "@user") -> str:
    """Anonymize social media @mentions while keeping conversational structure."""
    return _MENTION_RE.sub(replacement, text)


def normalize_punctuation(text: str) -> str:
    """Gently normalize excessive repeated punctuation without removing expressive cues."""
    return _REPEAT_PUNCT_RE.sub(r"\1\1\1", text)


def normalize_whitespace(text: str) -> str:
    """Collapse arbitrary whitespace runs into single spaces."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def clean_text(
    text: str,
    replace_url_tokens: bool = True,
    replace_mention_tokens: bool = True,
) -> str:
    """Gentle multilingual cleaning preserving emojis, slang, repeated letters, and scripts."""
    result = normalize_unicode(text)
    if replace_url_tokens:
        result = replace_urls(result)
    if replace_mention_tokens:
        result = replace_mentions(result)
    result = normalize_punctuation(result)
    result = normalize_whitespace(result)
    return result


def optional_roman_transliteration_stub(text: str, language: str, enabled: bool = False) -> str:
    """Optional transliteration hook, disabled by default for XLM-R native tokenization.

    Per project policy, Roman Hindi and Roman Kannada inputs are passed directly to
    XLM-RoBERTa's SentencePiece tokenizer unless an explicitly evaluated transliteration
    experiment enables this hook.
    """
    if not enabled:
        return text
    # Placeholder hook for controlled ablation studies only
    return text


def preprocess_text(
    text: str,
    language: Optional[str] = "auto",
    max_chars: int = DEFAULT_MAX_CHARS,
    enable_transliteration: bool = False,
) -> PreprocessedResult:
    """Full preprocessing pipeline: validation, gentle cleaning, and language/script ID."""
    validated, was_truncated = validate_input(text, max_chars=max_chars)
    cleaned = clean_text(validated)

    if not cleaned:
        raise ValueError("Input text contains no valid content after cleaning.")

    lang_arg = (language or "auto").strip()
    detection: LanguageDetectionResult = detect_language(cleaned)

    if lang_arg.lower() == "auto" or lang_arg == "":
        final_language = detection.language
        lang_source = "auto"
        lang_conf = detection.confidence
        is_uncertain = detection.is_uncertain
        is_code_mixed = detection.is_code_mixed
    else:
        # Accept canonical or user-supplied language label
        matched = next(
            (lang for lang in SUPPORTED_LANGUAGES if lang.lower() == lang_arg.lower()),
            lang_arg,
        )
        final_language = matched
        lang_source = "user"
        lang_conf = 1.0
        is_uncertain = matched == "Uncertain"
        is_code_mixed = "Code-Mixed" in matched

    if enable_transliteration:
        cleaned = optional_roman_transliteration_stub(
            cleaned, final_language, enabled=True
        )

    return PreprocessedResult(
        original_text=text,
        cleaned_text=cleaned,
        language=final_language,
        script=detection.script,
        language_confidence=lang_conf,
        is_code_mixed=is_code_mixed,
        is_uncertain=is_uncertain,
        was_truncated=was_truncated,
        char_count=len(cleaned),
        language_source=lang_source,
    )
