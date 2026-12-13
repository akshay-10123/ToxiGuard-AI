"""Dataset loading, harmonization, deduplication, and stratified splitting pipeline."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.language_detection import detect_language
from ml.preprocessing import clean_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw"
PROCESSED_DIR = BASE_DIR / "processed"

COMMON_COLUMNS = ["text", "language", "label", "source", "script"]

# Documented annotation policy:
# Hate speech, profanity, and offensive language are distinct linguistic phenomena,
# yet all pose safety risks in comment moderation. For unified binary toxic screening:
#   0 = Non-toxic (clean, neutral, benign, or non-offensive commentary)
#   1 = Toxic (hate speech, severe toxicity, identity attacks, threats, targeted/untargeted
#       offensive language, or abusive profanity)
ANNOTATION_POLICY: Dict[str, Dict[str, str]] = {
    "jigsaw_english": {
        "positive_rule": "1 if any of [toxic, severe_toxic, obscene, threat, insult, identity_hate] == 1",
        "negative_rule": "0 if all six toxicity indicators == 0",
        "notes": "Collapses multi-label toxicity/profanity/threat indicators into binary screening target.",
    },
    "hasoc_hindi": {
        "positive_rule": "1 for HOF (Hate and Offensive), HATE, OFFN, PRFN, 1, toxic, offensive",
        "negative_rule": "0 for NOT (Non Hate-Offensive), NONE, 0, non-toxic",
        "notes": "Maps HASOC Task-1 binary (HOF/NOT) and fine-grained Task-2 (HATE/OFFN/PRFN) consistently.",
    },
    "hinglish_codemixed": {
        "positive_rule": "1 for hate, offensive, abusive, toxic, HOF, 1",
        "negative_rule": "0 for non-offensive, normal, neither, NOT, 0",
        "notes": "Covers Romanized Hindi and Hindi-English code-mixed social media datasets.",
    },
    "dravidian_kannada": {
        "positive_rule": "1 for Offensive_Untargeted, Offensive_Targeted_Insult_Individual/Group/Other, Offensive, 1",
        "negative_rule": "0 for Not_offensive, not_offensive, 0; rows labeled 'not-Kannada' are excluded.",
        "notes": "Excludes 'not-Kannada' noise tag where present so Kannada labels remain valid.",
    },
}


def _read_tabular(path: Path) -> pd.DataFrame:
    """Read CSV or TSV with UTF-8 / fallback encoding."""
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, sep=sep, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Unable to decode dataset file: {path}")


def _find_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _map_generic_label(val: object, source_key: str) -> Optional[int]:
    if pd.isna(val):
        return None
    s = str(val).strip()
    sl = s.lower()

    if source_key == "dravidian_kannada" and sl in {"not-kannada", "not_kannada", "other_language"}:
        return None

    if sl in {"0", "0.0", "not", "none", "non-toxic", "non_toxic", "not_offensive", "non-offensive", "normal", "neither", "clean"}:
        return 0
    if sl in {
        "1", "1.0", "hof", "hate", "offn", "prfn", "offensive", "abusive", "toxic",
        "offensive_untargeted", "offensive_targeted_insult_individual",
        "offensive_targeted_insult_group", "offensive_targeted_insult_other",
        "hate_speech", "profanity",
    }:
        return 1
    if "offensive" in sl and "not" not in sl and "non" not in sl:
        return 1
    if "not_offensive" in sl or "non-offensive" in sl or "non_offensive" in sl:
        return 0
    return None


def load_english_jigsaw(raw_dir: Path = RAW_DIR / "english") -> pd.DataFrame:
    """Load Jigsaw Toxic Comment Classification CSV files."""
    frames: List[pd.DataFrame] = []
    toxicity_cols = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

    for file_path in sorted(raw_dir.glob("*.csv")) + sorted(raw_dir.glob("*.tsv")):
        df = _read_tabular(file_path)
        text_col = _find_column(df, ["comment_text", "text", "comment"])
        if not text_col:
            logger.warning("Skipping %s: no text column found.", file_path.name)
            continue

        present_tox = [c for c in toxicity_cols if c in df.columns]
        if present_tox:
            labels = (df[present_tox].fillna(0).astype(float).max(axis=1) >= 1).astype(int)
        else:
            lbl_col = _find_column(df, ["label", "toxic", "class"])
            if not lbl_col:
                logger.warning("Skipping %s: no label columns found.", file_path.name)
                continue
            labels = df[lbl_col].map(lambda x: _map_generic_label(x, "jigsaw_english"))

        sub = pd.DataFrame(
            {
                "text": df[text_col],
                "label": labels,
                "source": f"jigsaw:{file_path.name}",
                "expected_lang": "English",
            }
        )
        frames.append(sub)
        logger.info("Loaded %d rows from %s", len(sub), file_path)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_hindi_datasets(raw_dir: Path = RAW_DIR / "hindi") -> pd.DataFrame:
    """Load HASOC Hindi and Hindi-English code-mixed datasets."""
    frames: List[pd.DataFrame] = []
    for file_path in sorted(raw_dir.glob("*.csv")) + sorted(raw_dir.glob("*.tsv")):
        df = _read_tabular(file_path)
        text_col = _find_column(df, ["text", "tweet", "comment", "sentence"])
        lbl_col = _find_column(df, ["task_1", "label", "class", "category", "offensive", "task1"])
        if not text_col or not lbl_col:
            logger.warning("Skipping %s: missing text or label column.", file_path.name)
            continue

        source_tag = "hinglish" if any(k in file_path.name.lower() for k in ("hinglish", "codemix", "code_mix", "bohra")) else "hasoc_hindi"
        labels = df[lbl_col].map(lambda x: _map_generic_label(x, source_tag))
        sub = pd.DataFrame(
            {
                "text": df[text_col],
                "label": labels,
                "source": f"{source_tag}:{file_path.name}",
                "expected_lang": "auto",
            }
        )
        frames.append(sub)
        logger.info("Loaded %d rows from %s", len(sub), file_path)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_kannada_datasets(raw_dir: Path = RAW_DIR / "kannada") -> pd.DataFrame:
    """Load DravidianLangTech Kannada offensive-language datasets."""
    frames: List[pd.DataFrame] = []
    for file_path in sorted(raw_dir.glob("*.csv")) + sorted(raw_dir.glob("*.tsv")):
        df = _read_tabular(file_path)
        text_col = _find_column(df, ["text", "comment", "sentence", "tweet"])
        lbl_col = _find_column(df, ["category", "label", "class", "task_1"])
        if not text_col or not lbl_col:
            logger.warning("Skipping %s: missing text or label column.", file_path.name)
            continue

        labels = df[lbl_col].map(lambda x: _map_generic_label(x, "dravidian_kannada"))
        sub = pd.DataFrame(
            {
                "text": df[text_col],
                "label": labels,
                "source": f"dravidian_kannada:{file_path.name}",
                "expected_lang": "auto",
            }
        )
        frames.append(sub)
        logger.info("Loaded %d rows from %s", len(sub), file_path)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def harmonize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean text, drop missing/invalid rows, infer language/script, and deduplicate."""
    if df.empty:
        return pd.DataFrame(columns=COMMON_COLUMNS)

    df = df.dropna(subset=["text", "label"]).copy()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df[df["label"].isin([0, 1])].copy()
    df["label"] = df["label"].astype(int)

    cleaned_texts: List[str] = []
    languages: List[str] = []
    scripts: List[str] = []

    for raw_text, expected in zip(df["text"].astype(str), df["expected_lang"].astype(str)):
        cleaned = clean_text(raw_text)
        cleaned_texts.append(cleaned)
        det = detect_language(cleaned)
        # Preserve expected language only when auto-detection is Uncertain on short Latin items
        if expected != "auto" and det.is_uncertain and det.script == "Latin":
            languages.append(expected)
        else:
            languages.append(det.language)
        scripts.append(det.script)

    out = pd.DataFrame(
        {
            "text": cleaned_texts,
            "language": languages,
            "label": df["label"].values,
            "source": df["source"].astype(str).values,
            "script": scripts,
        }
    )
    out = out[out["text"].str.len() > 0].copy()

    # Deduplicate on normalized lowercase text BEFORE train/val/test splitting to prevent leakage
    out["_dedup_key"] = out["text"].str.lower().str.strip()
    before = len(out)
    out = out.drop_duplicates(subset=["_dedup_key"], keep="first").drop(columns=["_dedup_key"])
    logger.info("Deduplicated %d -> %d unique comments.", before, len(out))
    return out.reset_index(drop=True)


def split_dataset(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform language- and source-aware stratified train/val/test split."""
    if len(df) < 10:
        raise ValueError("Dataset must contain at least 10 rows to perform train/val/test splitting.")
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0.")

    strat_key = df["language"].astype(str) + "_" + df["label"].astype(str)
    # Fall back to label-only stratification if any language+label stratum has < 3 examples
    counts = strat_key.value_counts()
    if (counts < 3).any():
        stratify_first = df["label"] if (df["label"].value_counts() >= 3).all() else None
    else:
        stratify_first = strat_key

    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - train_ratio),
        random_state=random_state,
        stratify=stratify_first,
    )

    relative_test = test_ratio / (val_ratio + test_ratio)
    temp_strat = temp_df["language"].astype(str) + "_" + temp_df["label"].astype(str)
    if (temp_strat.value_counts() < 2).any():
        stratify_second = temp_df["label"] if (temp_df["label"].value_counts() >= 2).all() else None
    else:
        stratify_second = temp_strat

    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        random_state=random_state,
        stratify=stratify_second,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def merge_all_datasets(
    raw_dir: Path = RAW_DIR,
    output_dir: Path = PROCESSED_DIR,
    random_state: int = 42,
) -> Optional[pd.DataFrame]:
    """Load, harmonize, merge, split, and export English, Hindi, and Kannada datasets."""
    en_df = load_english_jigsaw(raw_dir / "english")
    hi_df = load_hindi_datasets(raw_dir / "hindi")
    kn_df = load_kannada_datasets(raw_dir / "kannada")

    parts = [d for d in (en_df, hi_df, kn_df) if not d.empty]
    if not parts:
        logger.warning(
            "No raw dataset files found in %s/{english,hindi,kannada}. "
            "See dataset/raw/README.md for public dataset download instructions.",
            raw_dir,
        )
        return None

    combined = pd.concat(parts, ignore_index=True)
    harmonized = harmonize_dataframe(combined)

    output_dir.mkdir(parents=True, exist_ok=True)
    harmonized.to_csv(output_dir / "merged.csv", index=False, encoding="utf-8")

    train_df, val_df, test_df = split_dataset(harmonized, random_state=random_state)
    train_df.to_csv(output_dir / "train.csv", index=False, encoding="utf-8")
    val_df.to_csv(output_dir / "val.csv", index=False, encoding="utf-8")
    test_df.to_csv(output_dir / "test.csv", index=False, encoding="utf-8")

    with open(output_dir / "annotation_policy.json", "w", encoding="utf-8") as f:
        json.dump(ANNOTATION_POLICY, f, indent=2)

    logger.info(
        "Exported merged (%d), train (%d), val (%d), test (%d) to %s",
        len(harmonized),
        len(train_df),
        len(val_df),
        len(test_df),
        output_dir,
    )
    return harmonized


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge and split multilingual toxicity datasets.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    merge_all_datasets(raw_dir=args.raw_dir, output_dir=args.output_dir, random_state=args.seed)


if __name__ == "__main__":
    main()
