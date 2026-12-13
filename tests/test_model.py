"""Automated tests for dataset pipeline, ML model wrapper, evaluation, and Captum explainability."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
import torch.nn as nn

from dataset.dataset_analysis import analyze_dataset
from dataset.merge_datasets import merge_all_datasets
from dataset.validate_dataset import validate_processed_directory
from ml.compare_models import train_and_evaluate_tfidf_baseline
from ml.config import DEFAULT_MODEL_DIR
from ml.evaluate import (
    analyze_errors,
    check_cross_lingual_isolation,
    compute_classification_metrics,
    evaluate_per_language,
)
from ml.explainability import ToxicGuardExplainer
from ml.model import ModelNotReadyError, is_trained_model_available, load_model_artifacts
from ml.predict import ToxicGuardPredictor


class TinySentencePieceTokenizer:
    """Deterministic lightweight tokenizer mimicking XLM-R SentencePiece '▁' tokens for unit tests."""

    pad_token_id = 0
    mask_token = "[MASK]"
    all_special_tokens = ["<s>", "</s>", "<pad>", "<unk>"]

    def __init__(self) -> None:
        self.vocab = {
            "<pad>": 0,
            "<s>": 1,
            "</s>": 2,
            "<unk>": 3,
            "▁stupid": 4,
            "▁disgusting": 5,
            "▁bure": 6,
            "▁kettavanu": 7,
            "▁you": 8,
            "▁are": 9,
            "▁a": 10,
            "▁person": 11,
            "▁nice": 12,
            "▁thank": 13,
        }
        self.id_to_tok = {v: k for k, v in self.vocab.items()}

    def _tokenize(self, text: str):
        tokens = ["<s>"]
        for word in text.strip().split():
            sp = f"▁{word.lower().strip('.,!?')}"
            tokens.append(sp if sp in self.vocab else "<unk>")
        tokens.append("</s>")
        return tokens

    def __call__(self, text: str, truncation=True, max_length=128, padding=False, return_tensors="pt"):
        toks = self._tokenize(text)[:max_length]
        ids = [self.vocab.get(t, 3) for t in toks]
        mask = [1] * len(ids)
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.tensor([mask], dtype=torch.long),
        }

    def convert_ids_to_tokens(self, ids):
        return [self.id_to_tok.get(int(i), "<unk>") for i in ids]


class TinyToxicityClassifier(nn.Module):
    """Differentiable embedding + pooling classifier compatible with Captum LayerIntegratedGradients."""

    def __init__(self, vocab_size: int = 20, embed_dim: int = 16) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        with torch.no_grad():
            self.embedding.weight.zero_()
            # Make toxic cue tokens (ids 4, 5, 6, 7) push strongly toward class 1
            for tox_id in (4, 5, 6, 7):
                self.embedding.weight[tox_id, 0] = 3.0
            # Make benign cue tokens (ids 12, 13) push toward class 0
            for ok_id in (12, 13):
                self.embedding.weight[ok_id, 1] = 2.5

        self.head = nn.Linear(embed_dim, 2)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.zero_()
            self.head.weight[1, 0] = 2.0
            self.head.weight[0, 1] = 2.0

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        emb = self.embedding(input_ids)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (emb * mask).sum(dim=1)
        logits = self.head(pooled)
        return SimpleNamespace(logits=logits)


def test_missing_model_raises_model_not_ready(tmp_path: Path):
    assert is_trained_model_available(tmp_path) is False
    with pytest.raises(ModelNotReadyError):
        load_model_artifacts(tmp_path)


def test_predictor_and_captum_integrated_gradients_explainability():
    model = TinyToxicityClassifier()
    tok = TinySentencePieceTokenizer()
    predictor = ToxicGuardPredictor(model=model, tokenizer=tok)

    tox_res = predictor.predict("You are a stupid person.")
    assert tox_res["prediction"] == "toxic"
    assert tox_res["probabilities"]["toxic"] > 0.5
    assert tox_res["language"] == "English"

    ok_res = predictor.predict("Thank you nice person")
    assert ok_res["prediction"] == "non_toxic"

    explainer = ToxicGuardExplainer(model=model, tokenizer=tok, n_steps=16)
    exp = explainer.explain("You are a stupid person.")
    assert exp["method"] == "Captum LayerIntegratedGradients"
    assert len(exp["highlights"]) >= 4
    assert exp["word_attributions"][0]["word"] == "stupid"
    assert exp["validation"]["faithfulness_verified"] is True
    assert exp["validation"]["confidence_drop"] > 0.0


def test_dataset_merge_validate_and_analysis_pipeline(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    (raw_dir / "english").mkdir(parents=True)
    (raw_dir / "hindi").mkdir(parents=True)
    (raw_dir / "kannada").mkdir(parents=True)
    out_dir = tmp_path / "processed"
    charts_dir = tmp_path / "charts"

    pd.DataFrame(
        [
            {"id": 1, "comment_text": "Your behavior is disgusting", "toxic": 1, "severe_toxic": 0, "obscene": 0, "threat": 0, "insult": 1, "identity_hate": 0},
            {"id": 2, "comment_text": "Your behavior is disgusting", "toxic": 1, "severe_toxic": 0, "obscene": 0, "threat": 0, "insult": 1, "identity_hate": 0},
            {"id": 3, "comment_text": "Thank you for helping everyone today", "toxic": 0, "severe_toxic": 0, "obscene": 0, "threat": 0, "insult": 0, "identity_hate": 0},
            {"id": 4, "comment_text": "That was a wonderful explanation", "toxic": 0, "severe_toxic": 0, "obscene": 0, "threat": 0, "insult": 0, "identity_hate": 0},
            {"id": 5, "comment_text": "You are completely useless and stupid", "toxic": 1, "severe_toxic": 0, "obscene": 0, "threat": 0, "insult": 1, "identity_hate": 0},
        ]
    ).to_csv(raw_dir / "english" / "train.csv", index=False)

    pd.DataFrame(
        [
            {"text": "तुम बहुत बुरे हो", "task_1": "HOF"},
            {"text": "आपका बहुत धन्यवाद मित्र", "task_1": "NOT"},
            {"text": "Tum bahut bure ho yaar", "task_1": "HOF"},
            {"text": "Yaar tum bahut stupid ho", "task_1": "HOF"},
            {"text": "Aaj mausam bahut accha hai", "task_1": "NOT"},
        ]
    ).to_csv(raw_dir / "hindi" / "hasoc_hinglish.csv", index=False)

    pd.DataFrame(
        [
            {"text": "ನೀನು ತುಂಬಾ ಕೆಟ್ಟವನು", "category": "Offensive_Targeted_Insult_Individual"},
            {"text": "ನಿಮ್ಮ ಸಹಾಯಕ್ಕೆ ಧನ್ಯವಾದಗಳು", "category": "Not_offensive"},
            {"text": "Neenu tumba kettavanu", "category": "Offensive_Untargeted"},
            {"text": "Neevu tumba olleya vyakti", "category": "Not_offensive"},
            {"text": "Invalid row tag", "category": "not-Kannada"},
        ]
    ).to_csv(raw_dir / "kannada" / "kannada_offensive.tsv", sep="\t", index=False)

    merged = merge_all_datasets(raw_dir=raw_dir, output_dir=out_dir, random_state=42)
    assert merged is not None
    # 1 duplicate English row and 1 'not-Kannada' row should be removed (15 -> 13)
    assert len(merged) == 13

    validation = validate_processed_directory(out_dir)
    assert validation["valid"] is True
    assert validation["errors"] == []

    summary = analyze_dataset(csv_path=out_dir / "merged.csv", charts_dir=charts_dir)
    assert summary["total_rows"] == 13
    for chart in summary["charts_generated"]:
        assert Path(chart).exists()


def test_evaluation_metrics_and_cross_lingual_guard():
    df = pd.DataFrame(
        {
            "text": ["a", "b", "c", "d"],
            "language": ["English", "English", "Roman Hindi", "Roman Kannada"],
            "label": [1, 0, 1, 0],
            "source": ["s1", "s1", "s2", "s3"],
        }
    )
    preds = [1, 1, 1, 0]
    probs = [0.9, 0.7, 0.85, 0.1]

    overall = compute_classification_metrics(df["label"].tolist(), preds)
    assert overall["accuracy"] == 0.75
    assert "macro_f1" in overall

    per_lang = evaluate_per_language(df, preds)
    assert "English" in per_lang
    assert "Roman & Code-Mixed (Combined)" in per_lang

    errors = analyze_errors(df, preds, probs)
    assert errors["total_false_positives"] == 1
    assert errors["total_false_negatives"] == 0

    with pytest.raises(ValueError):
        check_cross_lingual_isolation(["English", "Hindi"], "Hindi")
    check_cross_lingual_isolation(["English", "Hindi"], "Kannada")


def test_tfidf_logistic_regression_baseline():
    train_df = pd.DataFrame(
        {
            "text": [
                "you are stupid and disgusting",
                "terrible awful idiot",
                "thank you very much",
                "great explanation friend",
                "tum bahut bure ho",
                "tum bahut acche ho",
            ],
            "language": ["English", "English", "English", "English", "Roman Hindi", "Roman Hindi"],
            "label": [1, 1, 0, 0, 1, 0],
        }
    )
    res = train_and_evaluate_tfidf_baseline(train_df, train_df)
    assert res["model"] == "TF-IDF + Logistic Regression"
    assert res["overall"]["accuracy"] >= 0.8


@pytest.mark.skipif(
    not is_trained_model_available(DEFAULT_MODEL_DIR),
    reason="Trained XLM-R checkpoint not yet present in models/xlmr_toxiguard/",
)
def test_real_trained_model_if_available():
    predictor = ToxicGuardPredictor(model_dir=DEFAULT_MODEL_DIR)
    res = predictor.predict("You are a stupid person.")
    assert res["prediction"] in {"toxic", "non_toxic"}
