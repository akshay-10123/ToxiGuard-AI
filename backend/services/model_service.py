"""Model lifecycle service: loads trained XLM-RoBERTa once at startup."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from ml.explainability import ToxicGuardExplainer
from ml.model import ModelNotReadyError, is_trained_model_available
from ml.predict import ToxicGuardPredictor

logger = logging.getLogger(__name__)


class ModelService:
    """Holds single loaded predictor & explainer instances without training on server boot."""

    def __init__(
        self,
        model_dir: Path,
        ig_steps: int = 24,
        predictor: Optional[Any] = None,
        explainer: Optional[Any] = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.ig_steps = ig_steps
        self.predictor = predictor
        self.explainer = explainer
        self.model_ready: bool = predictor is not None
        self.load_error: Optional[str] = None
        self.device: str = str(getattr(predictor, "device", "cpu")) if predictor else ("cuda" if torch.cuda.is_available() else "cpu")

        if self.predictor is None:
            self._load_once()

    def _load_once(self) -> None:
        if not is_trained_model_available(self.model_dir):
            self.model_ready = False
            self.load_error = (
                f"Trained model checkpoint not found at '{self.model_dir}'. "
                "Train the model using notebooks/multilingual_toxicity_training.ipynb (Google Colab GPU) "
                "or `python -m ml.train`, then place the exported checkpoint in models/xlmr_toxiguard/."
            )
            logger.warning(self.load_error)
            return

        try:
            self.predictor = ToxicGuardPredictor(model_dir=self.model_dir)
            self.explainer = ToxicGuardExplainer(
                model=self.predictor.model,
                tokenizer=self.predictor.tokenizer,
                device=self.predictor.device,
                max_length=self.predictor.max_length,
                n_steps=self.ig_steps,
            )
            self.device = str(self.predictor.device)
            self.model_ready = True
            self.load_error = None
            logger.info("Loaded trained model from %s on device=%s", self.model_dir, self.device)
        except Exception as exc:
            self.model_ready = False
            self.load_error = f"Failed to load trained model: {exc}"
            logger.exception("Model initialization failed")

    def require_ready(self) -> None:
        if not self.model_ready or self.predictor is None:
            raise ModelNotReadyError(
                self.load_error
                or "Trained model is unavailable. Upload or train a checkpoint first."
            )

    def predict(self, text: str, language: str = "auto") -> Dict[str, Any]:
        self.require_ready()
        return self.predictor.predict(text=text, language=language)

    def explain(self, text: str, language: str = "auto") -> Dict[str, Any]:
        self.require_ready()
        if self.explainer is None:
            raise ModelNotReadyError("Explainability engine is not initialized.")
        return self.explainer.explain(text=text, language=language)

    def get_status(self) -> Dict[str, Any]:
        return {
            "model_ready": self.model_ready,
            "model_name": "FacebookAI/xlm-roberta-base",
            "model_dir": str(self.model_dir),
            "device": self.device,
            "gpu_available": torch.cuda.is_available(),
            "message": "Model loaded and ready for inference." if self.model_ready else self.load_error,
        }
