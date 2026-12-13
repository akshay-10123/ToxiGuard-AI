"""Prediction API route: POST /api/predict."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from flask import Blueprint, current_app, jsonify, request

from backend.database.models import PredictionHistory
from ml.model import ModelNotReadyError

logger = logging.getLogger(__name__)
predict_bp = Blueprint("predict", __name__)


@predict_bp.route("/api/predict", methods=["POST"])
def predict_comment():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "INVALID_REQUEST", "message": "Request body must be valid JSON."}), 400

    text = payload.get("text")
    language = payload.get("language", "auto")

    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "INVALID_INPUT", "message": "Field 'text' must be a non-empty string."}), 400

    if language is not None and not isinstance(language, str):
        return jsonify({"error": "INVALID_INPUT", "message": "Field 'language' must be a string."}), 400

    model_service = current_app.extensions["model_service"]
    session_factory = current_app.extensions["db_session"]

    try:
        result = model_service.predict(text=text, language=language or "auto")
    except ValueError as exc:
        return jsonify({"error": "VALIDATION_ERROR", "message": str(exc)}), 400
    except ModelNotReadyError as exc:
        return jsonify({"error": "MODEL_NOT_READY", "message": str(exc)}), 503
    except Exception:
        logger.exception("Unexpected error during /api/predict")
        return jsonify({"error": "INFERENCE_ERROR", "message": "Unable to process prediction request."}), 500

    session = session_factory()
    try:
        record = PredictionHistory(
            input_text=result["preprocessed_text"],
            detected_language=result["language"],
            script=result.get("script", "Unknown"),
            predicted_label=result["prediction"],
            confidence=result["confidence"],
            toxic_probability=result["probabilities"]["toxic"],
            non_toxic_probability=result["probabilities"]["non_toxic"],
            created_at=datetime.now(timezone.utc),
        )
        session.add(record)
        session.commit()
        result["id"] = record.id
        result["created_at"] = record.created_at.isoformat()
    except Exception:
        session.rollback()
        logger.exception("Failed to save prediction history")
        return jsonify({"error": "DATABASE_ERROR", "message": "Prediction succeeded but history save failed."}), 500
    finally:
        session.close()

    return jsonify(result), 200
