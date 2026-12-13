"""Single-load inference wrapper for Multilingual ToxicGuard AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from ml.config import DEFAULT_MODEL_DIR, LABEL_ID_TO_API
from ml.model import ModelNotReadyError, load_model_artifacts
from ml.preprocessing import preprocess_text


class ToxicGuardPredictor:
    """Loads a trained XLM-RoBERTa checkpoint once and serves multilingual predictions."""

    def __init__(
        self,
        model_dir: Optional[Path] = None,
        model: Any = None,
        tokenizer: Any = None,
        max_length: int = 128,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model_dir = Path(model_dir or DEFAULT_MODEL_DIR)
        if model is not None and tokenizer is not None:
            self.model = model
            self.tokenizer = tokenizer
            self.max_length = max_length
            self.device = device or torch.device("cpu")
            self.model.to(self.device)
            self.model.eval()
        else:
            loaded_model, loaded_tok, cfg, resolved_device = load_model_artifacts(
                self.model_dir, device=device
            )
            self.model = loaded_model
            self.tokenizer = loaded_tok
            self.max_length = cfg.max_length
            self.device = resolved_device

    @classmethod
    def try_load(cls, model_dir: Optional[Path] = None) -> Optional["ToxicGuardPredictor"]:
        try:
            return cls(model_dir=model_dir)
        except ModelNotReadyError:
            return None

    def predict(self, text: str, language: str = "auto") -> Dict[str, Any]:
        """Run preprocessing, tokenization, and binary toxicity classification."""
        prep = preprocess_text(text, language=language)

        encoded = self.tokenizer(
            prep.cleaned_text,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items() if torch.is_tensor(v)}

        with torch.no_grad():
            outputs = self.model(**encoded)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            probs = F.softmax(logits, dim=-1).squeeze(0).detach().cpu().tolist()

        non_toxic_prob = float(probs[0])
        toxic_prob = float(probs[1])
        pred_id = 1 if toxic_prob >= non_toxic_prob else 0
        pred_label = LABEL_ID_TO_API[pred_id]
        confidence = toxic_prob if pred_id == 1 else non_toxic_prob

        return {
            "prediction": pred_label,
            "confidence": round(confidence, 4),
            "language": prep.language,
            "script": prep.script,
            "language_confidence": round(prep.language_confidence, 4),
            "is_uncertain": prep.is_uncertain,
            "was_truncated": prep.was_truncated,
            "preprocessed_text": prep.cleaned_text,
            "probabilities": {
                "toxic": round(toxic_prob, 4),
                "non_toxic": round(non_toxic_prob, 4),
            },
        }
