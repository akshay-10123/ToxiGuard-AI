"""Experiment 5: Model comparison pipeline (TF-IDF + Logistic Regression vs XLM-RoBERTa vs optional MuRIL)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from ml.config import DEFAULT_DATASET_DIR, DEFAULT_MODEL_DIR, DEFAULT_REPORTS_DIR, TrainingConfig
from ml.evaluate import compute_classification_metrics, evaluate_per_language, evaluate_saved_model
from ml.model import is_trained_model_available

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def train_and_evaluate_tfidf_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train TF-IDF (word + char n-grams) + Logistic Regression baseline on multilingual text."""
    features = FeatureUnion(
        [
            ("word_tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True)),
            ("char_tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=30000, sublinear_tf=True)),
        ]
    )
    clf = Pipeline(
        [
            ("features", features),
            ("logreg", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
        ]
    )
    clf.fit(train_df["text"].astype(str), train_df["label"].astype(int))
    preds = clf.predict(test_df["text"].astype(str)).tolist()

    return {
        "model": "TF-IDF + Logistic Regression",
        "overall": compute_classification_metrics(test_df["label"].astype(int).tolist(), preds),
        "per_language": evaluate_per_language(test_df, preds),
    }


def prepare_muril_config(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    output_dir: Optional[Path] = None,
) -> TrainingConfig:
    """Return optional MuRIL (google/muril-base-cased) configuration for Indic comparison studies."""
    target = output_dir or (DEFAULT_MODEL_DIR.parent / "muril_comparison")
    return TrainingConfig(
        model_name="google/muril-base-cased",
        dataset_dir=str(dataset_dir),
        output_dir=str(target),
        reports_dir=str(DEFAULT_REPORTS_DIR / "muril"),
    )


def compare_models(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    xlmr_model_dir: Path = DEFAULT_MODEL_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> Dict[str, Any]:
    """Compare TF-IDF + Logistic Regression baseline against trained XLM-RoBERTa Base."""
    train_path = dataset_dir / "train.csv"
    test_path = dataset_dir / "test.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(f"Expected train.csv and test.csv in {dataset_dir}")

    train_df = pd.read_csv(train_path, encoding="utf-8")
    test_df = pd.read_csv(test_path, encoding="utf-8")

    baseline_results = train_and_evaluate_tfidf_baseline(train_df, test_df)
    comparison: Dict[str, Any] = {"tfidf_logreg": baseline_results}

    if is_trained_model_available(xlmr_model_dir):
        xlmr_report = evaluate_saved_model(
            model_dir=xlmr_model_dir,
            test_csv=test_path,
            reports_dir=reports_dir,
        )
        comparison["xlm_roberta_base"] = {
            "model": "FacebookAI/xlm-roberta-base",
            "overall": xlmr_report["overall"],
            "per_language": xlmr_report["per_language"],
        }
    else:
        comparison["xlm_roberta_base"] = {
            "model": "FacebookAI/xlm-roberta-base",
            "status": "not_trained_yet",
            "message": f"No checkpoint found at {xlmr_model_dir}.",
        }

    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)
    logger.info("Saved model comparison report to %s", reports_dir / "model_comparison.json")
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare TF-IDF baseline vs XLM-RoBERTa.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    args = parser.parse_args()
    compare_models(args.dataset_dir, args.model_dir, args.reports_dir)


if __name__ == "__main__":
    main()
