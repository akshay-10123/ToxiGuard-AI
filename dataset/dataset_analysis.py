"""Dataset exploratory analysis and visualization generator."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from dataset.merge_datasets import PROCESSED_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_CHARTS_DIR = Path(__file__).resolve().parent.parent / "reports" / "dataset_charts"


def _save_bar_chart(series: pd.Series, title: str, xlabel: str, ylabel: str, output_path: Path, palette: str = "viridis") -> None:
    plt.figure(figsize=(9, 5))
    sns.set_theme(style="whitegrid")
    ax = sns.barplot(x=series.index.astype(str), y=series.values, palette=palette, hue=series.index.astype(str), legend=False)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.xticks(rotation=25, ha="right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%d", padding=3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def analyze_dataset(
    csv_path: Path = PROCESSED_DIR / "merged.csv",
    charts_dir: Path = DEFAULT_CHARTS_DIR,
) -> Dict[str, object]:
    """Compute distribution statistics and export dataset charts."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {csv_path}. Run merge_datasets.py first.")

    df = pd.read_csv(csv_path, encoding="utf-8")
    charts_dir.mkdir(parents=True, exist_ok=True)

    lang_counts = df["language"].value_counts()
    label_counts = df["label"].map({0: "Non-toxic", 1: "Toxic"}).value_counts()
    source_counts = df["source"].value_counts()
    script_counts = df["script"].value_counts()

    _save_bar_chart(lang_counts, "Language Distribution", "Language", "Count", charts_dir / "language_distribution.png", "crest")
    _save_bar_chart(label_counts, "Toxic vs Non-toxic Distribution", "Class", "Count", charts_dir / "toxicity_distribution.png", "coolwarm")
    _save_bar_chart(source_counts, "Dataset Source Distribution", "Source", "Count", charts_dir / "source_distribution.png", "mako")
    _save_bar_chart(script_counts, "Unicode Script Distribution", "Script", "Count", charts_dir / "script_distribution.png", "flare")

    char_lengths = df["text"].astype(str).str.len()
    word_lengths = df["text"].astype(str).str.split().str.len()

    summary: Dict[str, object] = {
        "total_rows": int(len(df)),
        "language_distribution": lang_counts.to_dict(),
        "toxicity_distribution": label_counts.to_dict(),
        "source_distribution": source_counts.to_dict(),
        "script_distribution": script_counts.to_dict(),
        "char_length_stats": {
            "mean": round(float(char_lengths.mean()), 2),
            "median": float(char_lengths.median()),
            "max": int(char_lengths.max()),
        },
        "word_length_stats": {
            "mean": round(float(word_lengths.mean()), 2),
            "median": float(word_lengths.median()),
            "max": int(word_lengths.max()),
        },
        "charts_generated": [
            str(charts_dir / "language_distribution.png"),
            str(charts_dir / "toxicity_distribution.png"),
            str(charts_dir / "source_distribution.png"),
            str(charts_dir / "script_distribution.png"),
        ],
    }

    with open(charts_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Dataset analysis complete. Charts saved to %s", charts_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze processed dataset and generate charts.")
    parser.add_argument("--input", type=Path, default=PROCESSED_DIR / "merged.csv")
    parser.add_argument("--charts-dir", type=Path, default=DEFAULT_CHARTS_DIR)
    args = parser.parse_args()
    analyze_dataset(csv_path=args.input, charts_dir=args.charts_dir)


if __name__ == "__main__":
    main()
