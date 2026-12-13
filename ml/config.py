"""Configuration dataclasses and defaults for Multilingual ToxicGuard AI."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset" / "processed"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "xlmr_toxiguard"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports" / "evaluation"

LABEL_ID_TO_API = {0: "non_toxic", 1: "toxic"}
LABEL_ID_TO_DISPLAY = {0: "Non-toxic", 1: "Toxic"}
DISPLAY_TO_LABEL_ID = {"Non-toxic": 0, "Toxic": 1}


@dataclass
class TrainingConfig:
    """Hyperparameters and paths for unified XLM-RoBERTa training."""

    model_name: str = "FacebookAI/xlm-roberta-base"
    max_length: int = 128
    batch_size: int = 16
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    epochs: int = 4
    warmup_ratio: float = 0.1
    early_stopping_patience: int = 2
    seed: int = 42
    use_class_weights: bool = True
    num_labels: int = 2
    classifier_dropout: float = 0.2
    grad_clip_norm: float = 1.0
    dataset_dir: str = str(DEFAULT_DATASET_DIR)
    output_dir: str = str(DEFAULT_MODEL_DIR)
    reports_dir: str = str(DEFAULT_REPORTS_DIR)
    id2label: Dict[int, str] = field(default_factory=lambda: dict(LABEL_ID_TO_DISPLAY))
    label2id: Dict[str, int] = field(default_factory=lambda: dict(DISPLAY_TO_LABEL_ID))

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "TrainingConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "id2label" in data:
            data["id2label"] = {int(k): v for k, v in data["id2label"].items()}
        return cls(**data)
