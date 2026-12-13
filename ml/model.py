"""Unified XLM-RoBERTa classifier loading, saving, and device management."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from ml.config import LABEL_ID_TO_API, LABEL_ID_TO_DISPLAY, TrainingConfig

logger = logging.getLogger(__name__)


class ModelNotReadyError(RuntimeError):
    """Raised when a trained model checkpoint is not yet available on disk."""


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise log clearly and fall back to CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info("Using GPU device: %s", torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        logger.warning(
            "CUDA GPU is unavailable. Running in CPU mode; training will be slow and inference runs on CPU."
        )
    return device


def create_model_and_tokenizer(
    config: TrainingConfig,
) -> Tuple[AutoModelForSequenceClassification, AutoTokenizer]:
    """Initialize pretrained XLM-RoBERTa Base model and tokenizer for binary classification."""
    hf_config = AutoConfig.from_pretrained(
        config.model_name,
        num_labels=config.num_labels,
        id2label=config.id2label,
        label2id=config.label2id,
        classifier_dropout=config.classifier_dropout,
    )
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(config.model_name, config=hf_config)
    return model, tokenizer


def is_trained_model_available(model_dir: Path) -> bool:
    """Verify whether a saved model checkpoint exists in model_dir."""
    if not model_dir.exists() or not model_dir.is_dir():
        return False
    has_config = (model_dir / "config.json").exists()
    has_weights = (model_dir / "model.safetensors").exists() or (model_dir / "pytorch_model.bin").exists()
    has_tokenizer = (model_dir / "tokenizer_config.json").exists() or (model_dir / "sentencepiece.bpe.model").exists()
    return has_config and has_weights and has_tokenizer


def save_model_artifacts(
    model,
    tokenizer,
    config: TrainingConfig,
    metrics: Dict[str, object],
    output_dir: Optional[Path] = None,
) -> Path:
    """Save model weights, tokenizer, label mapping, training config, and metrics."""
    target_dir = Path(output_dir or config.output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(target_dir)
    tokenizer.save_pretrained(target_dir)
    config.save(target_dir / "training_config.json")

    label_payload = {
        "id2api": {str(k): v for k, v in LABEL_ID_TO_API.items()},
        "id2display": {str(k): v for k, v in LABEL_ID_TO_DISPLAY.items()},
    }
    with open(target_dir / "label_mapping.json", "w", encoding="utf-8") as f:
        json.dump(label_payload, f, indent=2)

    with open(target_dir / "eval_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Saved model artifacts to %s", target_dir)
    return target_dir


def load_model_artifacts(
    model_dir: Path,
    device: Optional[torch.device] = None,
) -> Tuple[AutoModelForSequenceClassification, AutoTokenizer, TrainingConfig, torch.device]:
    """Load trained model checkpoint and tokenizer once for inference/evaluation."""
    if not is_trained_model_available(model_dir):
        raise ModelNotReadyError(
            f"Trained model not found at '{model_dir}'. "
            "Train the model in Google Colab (notebooks/multilingual_toxicity_training.ipynb) "
            "or via `python -m ml.train` and place the exported checkpoint in models/xlmr_toxiguard/."
        )

    target_device = device or get_device()
    cfg_path = model_dir / "training_config.json"
    config = TrainingConfig.load(cfg_path) if cfg_path.exists() else TrainingConfig(output_dir=str(model_dir))

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(target_device)
    model.eval()
    return model, tokenizer, config, target_device
