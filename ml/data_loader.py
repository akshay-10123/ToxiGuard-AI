"""PyTorch Dataset and DataLoader utilities for multilingual toxicity classification."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset


class ToxicityDataset(Dataset):
    """Tokenized PyTorch dataset returning input_ids, attention_mask, and optional labels."""

    def __init__(
        self,
        texts: List[str],
        tokenizer,
        max_length: int = 128,
        labels: Optional[List[int]] = None,
    ) -> None:
        self.texts = [str(t) for t in texts]
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.labels = [int(y) for y in labels] if labels is not None else None

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item: Dict[str, torch.Tensor] = {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def compute_balanced_class_weights(labels: List[int]) -> torch.Tensor:
    """Compute balanced binary class weights for CrossEntropyLoss."""
    arr = np.asarray(labels, dtype=np.int64)
    unique_classes = np.unique(arr)
    if len(unique_classes) < 2:
        return torch.tensor([1.0, 1.0], dtype=torch.float32)
    weights = compute_class_weight(class_weight="balanced", classes=np.array([0, 1]), y=arr)
    return torch.tensor(weights, dtype=torch.float32)


def load_dataset_splits(
    dataset_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, val, and test splits from processed dataset directory."""
    train_path = dataset_dir / "train.csv"
    val_path = dataset_dir / "val.csv"
    test_path = dataset_dir / "test.csv"
    for p in (train_path, val_path, test_path):
        if not p.exists():
            raise FileNotFoundError(f"Expected dataset split not found: {p}")

    train_df = pd.read_csv(train_path, encoding="utf-8")
    val_df = pd.read_csv(val_path, encoding="utf-8")
    test_df = pd.read_csv(test_path, encoding="utf-8")
    return train_df, val_df, test_df


def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    tokenizer,
    max_length: int = 128,
    batch_size: int = 16,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create PyTorch DataLoaders for train, validation, and test splits."""
    train_ds = ToxicityDataset(
        train_df["text"].tolist(), tokenizer, max_length=max_length, labels=train_df["label"].tolist()
    )
    val_ds = ToxicityDataset(
        val_df["text"].tolist(), tokenizer, max_length=max_length, labels=val_df["label"].tolist()
    )
    test_ds = ToxicityDataset(
        test_df["text"].tolist(), tokenizer, max_length=max_length, labels=test_df["label"].tolist()
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader
