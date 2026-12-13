"""Explainability service wrapper."""

from __future__ import annotations

from typing import Any, Dict

from backend.services.model_service import ModelService


def generate_explanation(
    model_service: ModelService,
    text: str,
    language: str = "auto",
) -> Dict[str, Any]:
    """Run Captum Integrated Gradients explanation for an input comment."""
    return model_service.explain(text=text, language=language)
