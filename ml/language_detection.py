"""Script and language identification for English, Hindi, Kannada, Romanized, and Code-Mixed text."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Set

# Supported canonical language labels used across dataset, ML, API, and UI
SUPPORTED_LANGUAGES = (
    "English",
    "Hindi",
    "Kannada",
    "Roman Hindi",
    "Roman Kannada",
    "Hindi-English Code-Mixed",
    "Kannada-English Code-Mixed",
    "Uncertain",
    "Unsupported",
)

# Common Roman Hindi vocabulary (functional words, pronouns, verbs, common slang/markers)
ROMAN_HINDI_LEXICON: Set[str] = {
    "tum", "tu", "aap", "main", "mai", "hum", "woh", "wo", "yeh", "ye",
    "kya", "kyu", "kyun", "kaise", "kaisa", "kaisi", "kahan", "kab", "kaun",
    "hai", "hain", "tha", "thi", "the", "ho", "hoga", "hogi", "honge",
    "nahi", "nahin", "na", "mat", "bhi", "hi", "toh", "to", "aur", "ya",
    "bahut", "bohot", "zyada", "kam", "accha", "achha", "bura", "bure", "buri",
    "yaar", "bhai", "dost", "behen", "pagal", "bewakoof", "bakwas", "ganda",
    "gandi", "kamina", "kamine", "kutta", "kutte", "harami", "saala", "sala",
    "chup", "nikal", "bhag", "kar", "karo", "karna", "raha", "rahi", "rahe",
    "mere", "mera", "meri", "tera", "teri", "tere", "tumhara", "tumhari",
    "hamara", "humara", "uska", "uski", "unke", "iske", "mein", "pe", "par",
    "se", "ko", "ka", "ki", "ke", "liye", "wala", "wali", "wale", "sab",
    "kuch", "koi", "abhi", "phir", "fir", "bas", "lekin", "magar", "kyunki",
    "sharam", "izzat", "dimag", "ghatiya", "wahiyat", "ullu", "gadha", "chu",
    "dekh", "sun", "bol", "samajh", "lagta", "lagti", "chahiye", "sakta",
}

# Common Roman Kannada vocabulary (pronouns, verbs, postpositions, common descriptors/slang)
ROMAN_KANNADA_LEXICON: Set[str] = {
    "naanu", "nanu", "neenu", "ninu", "neevu", "nivu", "avanu", "avalu",
    "avaru", "idu", "adu", "ivaru", "avaga", "ee", "aa", "yenu", "enu",
    "yake", "yaake", "hege", "yelli", "elli", "yavaga", "yaaru", "yaru",
    "tumba", "thumba", "channagi", "chennagi", "ketta", "kettavanu", "kettavalu",
    "kettadu", "olleya", "olle", "maga", "magane", "machan", "macha", "guru",
    "anna", "akka", "tangi", "tamma", "appa", "amma", "huduga", "hudugi",
    "illa", "illappa", "ide", "idhe", "ideeya", "idiya", "aagide", "aithu",
    "aythu", "madu", "maadu", "madbeda", "maadbeda", "hogu", "baa", "banni",
    "hogi", "kelsa", "kelasa", "nanna", "ninna", "namma", "nimma", "avana",
    "avala", "avara", "naale", "ivattu", "monne", "beku", "beda", "gottu",
    "gottilla", "tappu", "sari", "haudu", "howdu", "summane", "sumne",
    "tale", "thale", "buddhi", "moorkha", "naachike", "lofer", "kedi",
    "daridra", "huccha", "huchha", "ninage", "nanage", "namage", "avange",
    "nodappa", "nodu", "keli", "helu", "heli", "maadi", "madi", "bartini",
    "hogtini", "irbeku", "irabeku", "anthiya", "antha", "anta", "andre",
}

# Common high-frequency English stop/function words to disambiguate English vs Romanized/Code-mixed
ENGLISH_COMMON_WORDS: Set[str] = {
    "the", "is", "are", "was", "were", "am", "be", "been", "being", "have",
    "has", "had", "do", "does", "did", "will", "would", "could", "should",
    "can", "may", "might", "must", "shall", "a", "an", "and", "or", "but",
    "if", "because", "as", "until", "while", "of", "at", "by", "for", "with",
    "about", "against", "between", "into", "through", "during", "before",
    "after", "above", "below", "to", "from", "up", "down", "in", "out", "on",
    "off", "over", "under", "again", "further", "then", "once", "here", "there",
    "when", "where", "why", "how", "all", "any", "both", "each", "few", "more",
    "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same",
    "so", "than", "too", "very", "just", "don", "now", "you", "your", "yours",
    "i", "me", "my", "we", "our", "they", "them", "their", "he", "him", "his",
    "she", "her", "it", "its", "this", "that", "these", "those", "what", "which",
    "who", "whom", "behavior", "disgusting", "stupid", "idiot", "hate", "love",
    "good", "bad", "nice", "terrible", "awful", "great", "person", "people",
    "comment", "please", "thank", "thanks", "why", "stop", "shut", "trash",
}

# Simple non-English European/other Latin cues to avoid mislabeling clearly foreign Latin text as English
OTHER_LATIN_CUES: Set[str] = {
    "bonjour", "merci", "avec", "pour", "dans", "vous", "nous", "suis", "est",
    "hola", "gracias", "porque", "como", "pero", "para", "buenos", "dias",
    "danke", "bitte", "nicht", "ich", "und", "das", "ein", "eine", "ist",
    "ciao", "grazie", "perche", "sono", "questa", "molto",
}

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_WORD_RE = re.compile(r"[A-Za-z']+")
_URL_MENTION_STRIP_RE = re.compile(r"(https?://\S+|www\.\S+|@\w+|\[URL\]|@user)")


@dataclass
class LanguageDetectionResult:
    language: str
    script: str
    confidence: float
    is_code_mixed: bool
    is_uncertain: bool
    details: Dict[str, float] = field(default_factory=dict)


def detect_script(text: str) -> Dict[str, object]:
    """Identify Unicode script distribution in text."""
    stripped = _URL_MENTION_STRIP_RE.sub(" ", text or "")
    dev_count = len(_DEVANAGARI_RE.findall(stripped))
    kan_count = len(_KANNADA_RE.findall(stripped))
    lat_count = len(_LATIN_RE.findall(stripped))

    other_alpha = sum(
        1
        for ch in stripped
        if ch.isalpha()
        and not ("\u0900" <= ch <= "\u097F")
        and not ("\u0C80" <= ch <= "\u0CFF")
        and not ("A" <= ch <= "Z" or "a" <= ch <= "z")
    )

    total_alpha = dev_count + kan_count + lat_count + other_alpha
    if total_alpha == 0:
        return {
            "script": "Unknown",
            "devanagari_ratio": 0.0,
            "kannada_ratio": 0.0,
            "latin_ratio": 0.0,
            "other_ratio": 0.0,
            "total_alpha": 0,
        }

    dev_r = dev_count / total_alpha
    kan_r = kan_count / total_alpha
    lat_r = lat_count / total_alpha
    oth_r = other_alpha / total_alpha

    active_scripts = []
    if dev_r >= 0.12:
        active_scripts.append("Devanagari")
    if kan_r >= 0.12:
        active_scripts.append("Kannada")
    if lat_r >= 0.12:
        active_scripts.append("Latin")
    if oth_r >= 0.15:
        active_scripts.append("Other")

    if len(active_scripts) > 1:
        script = "Mixed"
    elif active_scripts:
        script = active_scripts[0]
    else:
        # Pick dominant script if none crossed threshold individually
        counts = {
            "Devanagari": dev_count,
            "Kannada": kan_count,
            "Latin": lat_count,
            "Other": other_alpha,
        }
        script = max(counts, key=counts.get)

    return {
        "script": script,
        "devanagari_ratio": round(dev_r, 4),
        "kannada_ratio": round(kan_r, 4),
        "latin_ratio": round(lat_r, 4),
        "other_ratio": round(oth_r, 4),
        "total_alpha": total_alpha,
    }


def detect_language(text: str) -> LanguageDetectionResult:
    """Detect language and script with explicit uncertainty and code-mixed support."""
    if not text or not text.strip():
        return LanguageDetectionResult(
            language="Uncertain",
            script="Unknown",
            confidence=0.0,
            is_code_mixed=False,
            is_uncertain=True,
        )

    script_info = detect_script(text)
    script = str(script_info["script"])
    total_alpha = int(script_info["total_alpha"])
    dev_r = float(script_info["devanagari_ratio"])
    kan_r = float(script_info["kannada_ratio"])
    lat_r = float(script_info["latin_ratio"])
    oth_r = float(script_info["other_ratio"])

    details = {
        "devanagari_ratio": dev_r,
        "kannada_ratio": kan_r,
        "latin_ratio": lat_r,
        "other_ratio": oth_r,
    }

    if total_alpha == 0:
        return LanguageDetectionResult(
            language="Uncertain",
            script="Unknown",
            confidence=0.1,
            is_code_mixed=False,
            is_uncertain=True,
            details=details,
        )

    # Unsupported non-Latin/non-Indic script (e.g., Japanese, Arabic, Russian)
    if script == "Other" or (oth_r > 0.5 and dev_r < 0.1 and kan_r < 0.1):
        return LanguageDetectionResult(
            language="Unsupported",
            script="Other",
            confidence=round(min(0.95, 0.5 + oth_r * 0.45), 3),
            is_code_mixed=False,
            is_uncertain=False,
            details=details,
        )

    # Native script cases & script-level code-mixing
    if dev_r >= 0.12 and lat_r >= 0.15:
        return LanguageDetectionResult(
            language="Hindi-English Code-Mixed",
            script="Mixed",
            confidence=0.88,
            is_code_mixed=True,
            is_uncertain=False,
            details=details,
        )

    if kan_r >= 0.12 and lat_r >= 0.15:
        return LanguageDetectionResult(
            language="Kannada-English Code-Mixed",
            script="Mixed",
            confidence=0.88,
            is_code_mixed=True,
            is_uncertain=False,
            details=details,
        )

    if dev_r >= 0.70:
        return LanguageDetectionResult(
            language="Hindi",
            script="Devanagari",
            confidence=round(min(0.99, 0.75 + dev_r * 0.24), 3),
            is_code_mixed=False,
            is_uncertain=False,
            details=details,
        )

    if kan_r >= 0.70:
        return LanguageDetectionResult(
            language="Kannada",
            script="Kannada",
            confidence=round(min(0.99, 0.75 + kan_r * 0.24), 3),
            is_code_mixed=False,
            is_uncertain=False,
            details=details,
        )

    # Latin script disambiguation: English vs Roman Hindi vs Roman Kannada vs Code-Mixed vs Unsupported
    stripped = _URL_MENTION_STRIP_RE.sub(" ", text)
    words = [w.lower().strip("'") for w in _WORD_RE.findall(stripped) if w.strip("'")]
    if not words:
        return LanguageDetectionResult(
            language="Uncertain",
            script=script,
            confidence=0.2,
            is_code_mixed=False,
            is_uncertain=True,
            details=details,
        )

    hi_hits = sum(1 for w in words if w in ROMAN_HINDI_LEXICON)
    kn_hits = sum(1 for w in words if w in ROMAN_KANNADA_LEXICON)
    en_hits = sum(1 for w in words if w in ENGLISH_COMMON_WORDS)
    other_latin_hits = sum(1 for w in words if w in OTHER_LATIN_CUES)

    n_words = len(words)
    hi_ratio = hi_hits / n_words
    kn_ratio = kn_hits / n_words
    en_ratio = en_hits / n_words

    details.update(
        {
            "roman_hindi_ratio": round(hi_ratio, 3),
            "roman_kannada_ratio": round(kn_ratio, 3),
            "english_ratio": round(en_ratio, 3),
        }
    )

    if other_latin_hits >= 2 and hi_hits == 0 and kn_hits == 0 and en_hits <= 1:
        return LanguageDetectionResult(
            language="Unsupported",
            script="Latin",
            confidence=0.78,
            is_code_mixed=False,
            is_uncertain=False,
            details=details,
        )

    # Disambiguate Roman Hindi / Hindi-English Code-Mixed
    if hi_hits > 0 and hi_hits >= kn_hits:
        # If there are substantial English cues alongside Hindi cues, classify as code-mixed
        if en_hits >= 1 and (en_ratio >= 0.20 or (n_words >= 4 and hi_ratio < 0.75 and en_hits >= 1)):
            # Check if purely Roman Hindi words dominate (e.g. "Tum bahut bure ho" has 4/4 hi_hits, 0 en_hits)
            return LanguageDetectionResult(
                language="Hindi-English Code-Mixed",
                script="Latin",
                confidence=round(min(0.92, 0.65 + (hi_ratio + en_ratio) * 0.25), 3),
                is_code_mixed=True,
                is_uncertain=False,
                details=details,
            )
        if hi_ratio >= 0.34 or hi_hits >= 2:
            return LanguageDetectionResult(
                language="Roman Hindi",
                script="Latin",
                confidence=round(min(0.94, 0.62 + hi_ratio * 0.32), 3),
                is_code_mixed=False,
                is_uncertain=False,
                details=details,
            )

    # Disambiguate Roman Kannada / Kannada-English Code-Mixed
    if kn_hits > 0 and kn_hits > hi_hits:
        if en_hits >= 1 and (en_ratio >= 0.20 or (n_words >= 4 and kn_ratio < 0.75 and en_hits >= 1)):
            return LanguageDetectionResult(
                language="Kannada-English Code-Mixed",
                script="Latin",
                confidence=round(min(0.92, 0.65 + (kn_ratio + en_ratio) * 0.25), 3),
                is_code_mixed=True,
                is_uncertain=False,
                details=details,
            )
        if kn_ratio >= 0.34 or kn_hits >= 2:
            return LanguageDetectionResult(
                language="Roman Kannada",
                script="Latin",
                confidence=round(min(0.94, 0.62 + kn_ratio * 0.32), 3),
                is_code_mixed=False,
                is_uncertain=False,
                details=details,
            )

    # Very short ambiguous Latin text with zero known cues -> Uncertain
    if n_words <= 2 and en_hits == 0 and hi_hits == 0 and kn_hits == 0:
        return LanguageDetectionResult(
            language="Uncertain",
            script="Latin",
            confidence=0.35,
            is_code_mixed=False,
            is_uncertain=True,
            details=details,
        )

    # Default Latin fallback when English cues exist or multi-word Latin sentence without Indic cues
    if en_hits >= 1 or (n_words >= 3 and other_latin_hits == 0):
        conf = round(min(0.95, 0.58 + en_ratio * 0.37), 3)
        return LanguageDetectionResult(
            language="English",
            script="Latin",
            confidence=conf,
            is_code_mixed=False,
            is_uncertain=conf < 0.6,
            details=details,
        )

    return LanguageDetectionResult(
        language="Uncertain",
        script=script,
        confidence=0.3,
        is_code_mixed=False,
        is_uncertain=True,
        details=details,
    )
