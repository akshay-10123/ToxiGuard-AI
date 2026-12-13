"""Evaluation metrics, per-language reporting, error analysis, and experiment runners."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

from ml.config import DEFAULT_DATASET_DIR, DEFAULT_MODEL_DIR, DEFAULT_REPORTS_DIR
from ml.data_loader import ToxicityDataset
from ml.model import load_model_artifacts

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

TARGET_EVAL_LANGUAGES = [
    "English",
    "Hindi",
    "Kannada",
    "Roman Hindi",
    "Roman Kannada",
    "Hindi-English Code-Mixed",
    "Kannada-English Code-Mixed",
]


def compute_classification_metrics(
    y_true: List[int],
    y_pred: List[int],
) -> Dict[str, Any]:
    """Compute Accuracy, Precision, Recall, Macro F1, confusion matrix, and classification report."""
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    toxic_f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Non-toxic", "Toxic"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "support": len(y_true),
        "accuracy": round(acc, 4),
        "macro_precision": round(prec, 4),
        "macro_recall": round(rec, 4),
        "macro_f1": round(macro_f1, 4),
        "toxic_f1": round(toxic_f1, 4),
        "confusion_matrix": cm,
        "classification_report": report,
    }


def evaluate_per_language(
    df: pd.DataFrame,
    y_pred: List[int],
    min_examples: int = 1,
) -> Dict[str, Dict[str, Any]]:
    """Compute separate evaluation metrics for each language slice present in df."""
    if "language" not in df.columns:
        return {}

    work = df.copy()
    work["_pred"] = y_pred
    results: Dict[str, Dict[str, Any]] = {}

    for lang in sorted(work["language"].dropna().unique()):
        sub = work[work["language"] == lang]
        if len(sub) < min_examples:
            continue
        metrics = compute_classification_metrics(
            sub["label"].astype(int).tolist(),
            sub["_pred"].astype(int).tolist(),
        )
        results[str(lang)] = metrics

    # Also compute combined Roman & Code-Mixed slice (Experiment 4)
    roman_codemix = work[
        work["language"].isin(
            [
                "Roman Hindi",
                "Roman Kannada",
                "Hindi-English Code-Mixed",
                "Kannada-English Code-Mixed",
            ]
        )
    ]
    if len(roman_codemix) >= min_examples:
        results["Roman & Code-Mixed (Combined)"] = compute_classification_metrics(
            roman_codemix["label"].astype(int).tolist(),
            roman_codemix["_pred"].astype(int).tolist(),
        )
    return results


def analyze_errors(
    df: pd.DataFrame,
    y_pred: List[int],
    y_prob: List[float],
    max_examples: int = 25,
) -> Dict[str, List[Dict[str, Any]]]:
    """Extract highest-confidence false positives and false negatives for qualitative error analysis."""
    work = df.copy().reset_index(drop=True)
    work["pred"] = y_pred
    work["toxic_prob"] = y_prob

    fp_df = work[(work["label"] == 0) & (work["pred"] == 1)].sort_values(
        by="toxic_prob", ascending=False
    )
    fn_df = work[(work["label"] == 1) & (work["pred"] == 0)].sort_values(
        by="toxic_prob", ascending=True
    )

    def _serialize(sub: pd.DataFrame) -> List[Dict[str, Any]]:
        rows = []
        for _, row in sub.head(max_examples).iterrows():
            rows.append(
                {
                    "text": str(row["text"])[:300],
                    "language": str(row.get("language", "Unknown")),
                    "source": str(row.get("source", "unknown")),
                    "true_label": int(row["label"]),
                    "predicted_label": int(row["pred"]),
                    "toxic_probability": round(float(row["toxic_prob"]), 4),
                }
            )
        return rows

    return {
        "false_positives": _serialize(fp_df),
        "false_negatives": _serialize(fn_df),
        "total_false_positives": int(len(fp_df)),
        "total_false_negatives": int(len(fn_df)),
    }


def _save_confusion_matrix_plot(cm: List[List[int]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non-toxic", "Toxic"],
        yticklabels=["Non-toxic", "Toxic"],
    )
    plt.title("Confusion Matrix (Test Set)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def run_full_evaluation(
    df: pd.DataFrame,
    y_pred: List[int],
    y_prob: List[float],
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> Dict[str, Any]:
    """Generate overall metrics, per-language breakdown, error analysis, and charts."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    y_true = df["label"].astype(int).tolist()

    overall = compute_classification_metrics(y_true, y_pred)
    per_language = evaluate_per_language(df, y_pred)
    errors = analyze_errors(df, y_pred, y_prob)

    _save_confusion_matrix_plot(overall["confusion_matrix"], reports_dir / "confusion_matrix.png")

    report = {
        "overall": overall,
        "per_language": per_language,
        "error_analysis": errors,
    }
    with open(reports_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def check_cross_lingual_isolation(
    train_languages: List[str],
    held_out_language: str,
) -> None:
    """Guard against claiming zero-shot cross-lingual transfer when target language appeared in training."""
    normalized = {lang.strip().lower() for lang in train_languages}
    if held_out_language.strip().lower() in normalized:
        raise ValueError(
            f"Cross-lingual transfer violation: '{held_out_language}' was present in the training set. "
            "Remove all examples of the target language before running zero-shot cross-lingual evaluation."
        )


def evaluate_saved_model(
    model_dir: Path = DEFAULT_MODEL_DIR,
    test_csv: Path = DEFAULT_DATASET_DIR / "test.csv",
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Load saved checkpoint and evaluate on test_csv."""
    if not test_csv.exists():
        raise FileNotFoundError(f"Test dataset not found: {test_csv}")

    model, tokenizer, cfg, device = load_model_artifacts(model_dir)
    test_df = pd.read_csv(test_csv, encoding="utf-8")

    ds = ToxicityDataset(test_df["text"].tolist(), tokenizer, max_length=cfg.max_length, labels=test_df["label"].tolist())
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    preds: List[int] = []
    probs: List[float] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            p = torch.softmax(logits, dim=-1)[:, 1]
            yhat = torch.argmax(logits, dim=-1)
            preds.extend(yhat.cpu().tolist())
            probs.extend(p.cpu().tolist())

    report = run_full_evaluation(test_df, preds, probs, reports_dir=reports_dir)
    logger.info("Evaluation complete: overall Macro F1 = %.4f", report["overall"]["macro_f1"])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained XLM-RoBERTa model on test data.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_DATASET_DIR / "test.csv")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    args = parser.parse_args()
    evaluate_saved_model(args.model_dir, args.test_csv, args.reports_dir)


if __name__ == "__main__":
    main()
