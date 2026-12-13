"""Explainability API route: POST /api/explain."""

from __future__ import annotations

import logging

from flask import Blueprint, current_app, jsonify, request

from backend.services.explanation_service import generate_explanation
from ml.model import ModelNotReadyError

logger = logging.getLogger(__name__)
explain_bp = Blueprint("explain", __name__)


@explain_bp.route("/api/explain", methods=["POST"])
def explain_comment():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "INVALID_REQUEST", "message": "Request body must be valid JSON."}), 400

    text = payload.get("text")
    language = payload.get("language", "auto")

    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "INVALID_INPUT", "message": "Field 'text' must be a non-empty string."}), 400

    model_service = current_app.extensions["model_service"]
    try:
        explanation = generate_explanation(model_service=model_service, text=text, language=language or "auto")
    except ValueError as exc:
        return jsonify({"error": "VALIDATION_ERROR", "message": str(exc)}), 400
    except ModelNotReadyError as exc:
        return jsonify({"error": "MODEL_NOT_READY", "message": str(exc)}), 503
    except Exception:
        logger.exception("Unexpected error during /api/explain")
        return jsonify({"error": "EXPLANATION_ERROR", "message": "Unable to generate model explanation."}), 500

    return jsonify(explanation), 200
