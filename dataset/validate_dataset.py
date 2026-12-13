"""Dataset validation checks for schema integrity, labels, and train/val/test leakage."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List

import pandas as pd

from dataset.merge_datasets import COMMON_COLUMNS, PROCESSED_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def validate_dataframe(df: pd.DataFrame, name: str = "dataset") -> List[str]:
    """Validate schema, null values, and binary label integrity for a single dataframe."""
    errors: List[str] = []
    missing_cols = [c for c in COMMON_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"[{name}] Missing required columns: {missing_cols}")
        return errors

    if df.empty:
        errors.append(f"[{name}] Dataframe is empty.")
        return errors

    for col in COMMON_COLUMNS:
        null_cnt = int(df[col].isna().sum())
        if null_cnt > 0:
            errors.append(f"[{name}] Column '{col}' has {null_cnt} null values.")

    empty_text = int((df["text"].astype(str).str.strip() == "").sum())
    if empty_text > 0:
        errors.append(f"[{name}] Found {empty_text} empty text rows.")

    invalid_labels = set(df["label"].dropna().unique()) - {0, 1}
    if invalid_labels:
        errors.append(f"[{name}] Invalid labels found: {invalid_labels}. Expected {{0, 1}}.")

    dup_cnt = int(df["text"].astype(str).str.lower().str.strip().duplicated().sum())
    if dup_cnt > 0:
        errors.append(f"[{name}] Found {dup_cnt} duplicate texts within split.")

    return errors


def validate_processed_directory(processed_dir: Path = PROCESSED_DIR) -> Dict[str, object]:
    """Validate merged, train, val, and test CSV files and verify zero cross-split leakage."""
    all_errors: List[str] = []
    summary: Dict[str, object] = {"valid": True, "splits": {}, "errors": []}

    split_texts: Dict[str, set] = {}
    for split_name in ("merged", "train", "val", "test"):
        path = processed_dir / f"{split_name}.csv"
        if not path.exists():
            all_errors.append(f"Missing processed file: {path}")
            continue
        df = pd.read_csv(path, encoding="utf-8")
        errs = validate_dataframe(df, name=split_name)
        all_errors.extend(errs)
        summary["splits"][split_name] = {
            "rows": len(df),
            "toxic_ratio": round(float(df["label"].mean()), 4) if "label" in df.columns and len(df) else 0.0,
            "languages": df["language"].value_counts().to_dict() if "language" in df.columns else {},
        }
        if split_name in {"train", "val", "test"} and "text" in df.columns:
            split_texts[split_name] = set(df["text"].astype(str).str.lower().str.strip())

    # Cross-split leakage check
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for a, b in pairs:
        if a in split_texts and b in split_texts:
            overlap = split_texts[a] & split_texts[b]
            if overlap:
                all_errors.append(f"Data leakage detected: {len(overlap)} overlapping texts between {a} and {b}.")

    summary["errors"] = all_errors
    summary["valid"] = len(all_errors) == 0
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate processed multilingual toxicity datasets.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()

    result = validate_processed_directory(args.processed_dir)
    if result["valid"]:
        logger.info("Dataset validation PASSED: %s", result["splits"])
    else:
        for err in result["errors"]:
            logger.error("Validation error: %s", err)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
