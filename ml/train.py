"""Training pipeline for unified XLM-RoBERTa Base multilingual toxicity classifier."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

from ml.config import TrainingConfig
from ml.data_loader import (
    compute_balanced_class_weights,
    create_dataloaders,
    load_dataset_splits,
)
from ml.evaluate import run_full_evaluation
from ml.model import create_model_and_tokenizer, get_device, save_model_artifacts

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Set reproducible random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float, List[int], List[float]]:
    """Evaluate model on a DataLoader and return loss, accuracy, macro F1, preds, toxic probs."""
    model.eval()
    total_loss = 0.0
    all_labels: List[int] = []
    all_preds: List[int] = []
    all_probs: List[float] = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            loss = criterion(logits, labels)
            total_loss += loss.item() * input_ids.size(0)

            probs = torch.softmax(logits, dim=-1)[:, 1]
            preds = torch.argmax(logits, dim=-1)

            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())

    avg_loss = total_loss / max(1, len(all_labels))
    acc = float(accuracy_score(all_labels, all_preds))
    macro_f1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1, all_preds, all_probs


def _plot_training_curves(history: List[Dict[str, float]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    train_losses = [h["train_loss"] for h in history]
    val_losses = [h["val_loss"] for h in history]
    val_f1s = [h["val_macro_f1"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(epochs, train_losses, marker="o", label="Train Loss")
    ax1.plot(epochs, val_losses, marker="s", label="Val Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, val_f1s, marker="o", color="teal", label="Val Macro F1")
    ax2.set_title("Validation Macro F1")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Macro F1")
    ax2.set_ylim(0, 1.05)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def train_model(
    config: TrainingConfig,
    train_df: Optional[pd.DataFrame] = None,
    val_df: Optional[pd.DataFrame] = None,
    test_df: Optional[pd.DataFrame] = None,
) -> Dict[str, object]:
    """Train XLM-RoBERTa Base, select best checkpoint via validation Macro F1, and evaluate on test set."""
    set_seed(config.seed)
    device = get_device()

    if train_df is None or val_df is None or test_df is None:
        train_df, val_df, test_df = load_dataset_splits(Path(config.dataset_dir))

    model, tokenizer = create_model_and_tokenizer(config)
    model.to(device)

    train_loader, val_loader, test_loader = create_dataloaders(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        tokenizer=tokenizer,
        max_length=config.max_length,
        batch_size=config.batch_size,
    )

    if config.use_class_weights:
        class_weights = compute_balanced_class_weights(train_df["label"].tolist()).to(device)
        logger.info("Using balanced class weights: %s", class_weights.tolist())
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    total_steps = max(1, len(train_loader) * config.epochs)
    warmup_steps = int(total_steps * config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    best_val_f1 = -1.0
    best_state = None
    patience_counter = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        total_examples = 0

        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item() * input_ids.size(0)
            total_examples += input_ids.size(0)

        train_loss = running_loss / max(1, total_examples)
        val_loss, val_acc, val_f1, _, _ = evaluate_epoch(model, val_loader, criterion, device)

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_accuracy": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
        }
        history.append(epoch_record)
        logger.info("Epoch %d/%d -> %s", epoch, config.epochs, epoch_record)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.early_stopping_patience:
                logger.info("Early stopping triggered at epoch %d.", epoch)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Final isolated test evaluation
    test_loss, test_acc, test_f1, test_preds, test_probs = evaluate_epoch(
        model, test_loader, criterion, device
    )

    reports_dir = Path(config.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    _plot_training_curves(history, reports_dir / "training_loss_curve.png")

    eval_report = run_full_evaluation(
        df=test_df,
        y_pred=test_preds,
        y_prob=test_probs,
        reports_dir=reports_dir,
    )
    eval_report["training_history"] = history
    eval_report["best_val_macro_f1"] = round(best_val_f1, 4)
    eval_report["test_loss"] = round(test_loss, 4)

    save_model_artifacts(model, tokenizer, config, eval_report)
    with open(reports_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return eval_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train unified XLM-RoBERTa toxicity classifier.")
    parser.add_argument("--dataset-dir", type=str, default=TrainingConfig.dataset_dir)
    parser.add_argument("--output-dir", type=str, default=TrainingConfig.output_dir)
    parser.add_argument("--reports-dir", type=str, default=TrainingConfig.reports_dir)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = TrainingConfig(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        reports_dir=args.reports_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_length=args.max_length,
        seed=args.seed,
    )
    train_model(cfg)


if __name__ == "__main__":
    main()
