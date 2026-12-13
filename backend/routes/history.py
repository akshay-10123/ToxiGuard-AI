"""Prediction history API routes: GET /api/history, DELETE /api/history[/<id>]."""

from __future__ import annotations

import logging

from flask import Blueprint, current_app, jsonify, request

from backend.database.models import PredictionHistory

logger = logging.getLogger(__name__)
history_bp = Blueprint("history", __name__)


@history_bp.route("/api/history", methods=["GET"])
def get_history():
    search = (request.args.get("search") or "").strip()
    language = (request.args.get("language") or "").strip()
    prediction = (request.args.get("prediction") or "").strip().lower()

    try:
        limit = min(max(int(request.args.get("limit", 50)), 1), 200)
        offset = max(int(request.args.get("offset", 0)), 0)
    except ValueError:
        return jsonify({"error": "INVALID_INPUT", "message": "Parameters 'limit' and 'offset' must be integers."}), 400

    session_factory = current_app.extensions["db_session"]
    session = session_factory()
    try:
        query = session.query(PredictionHistory)
        if search:
            query = query.filter(PredictionHistory.input_text.ilike(f"%{search}%"))
        if language and language.lower() != "all":
            query = query.filter(PredictionHistory.detected_language == language)
        if prediction and prediction != "all":
            query = query.filter(PredictionHistory.predicted_label == prediction)

        total = query.count()
        rows = (
            query.order_by(PredictionHistory.created_at.desc(), PredictionHistory.id.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )
        return jsonify({"items": [r.to_dict() for r in rows], "total": total}), 200
    except Exception:
        logger.exception("Failed to query prediction history")
        return jsonify({"error": "DATABASE_ERROR", "message": "Unable to fetch prediction history."}), 500
    finally:
        session.close()


@history_bp.route("/api/history/<int:record_id>", methods=["DELETE"])
def delete_history_item(record_id: int):
    session_factory = current_app.extensions["db_session"]
    session = session_factory()
    try:
        record = session.get(PredictionHistory, record_id)
        if record is None:
            return jsonify({"error": "NOT_FOUND", "message": f"History record {record_id} not found."}), 404
        session.delete(record)
        session.commit()
        return jsonify({"deleted_id": record_id, "message": "History record deleted."}), 200
    except Exception:
        session.rollback()
        logger.exception("Failed to delete history record %d", record_id)
        return jsonify({"error": "DATABASE_ERROR", "message": "Unable to delete history record."}), 500
    finally:
        session.close()


@history_bp.route("/api/history", methods=["DELETE"])
def clear_all_history():
    session_factory = current_app.extensions["db_session"]
    session = session_factory()
    try:
        deleted_count = session.query(PredictionHistory).delete()
        session.commit()
        return jsonify({"deleted_count": deleted_count, "message": "Prediction history cleared."}), 200
    except Exception:
        session.rollback()
        logger.exception("Failed to clear prediction history")
        return jsonify({"error": "DATABASE_ERROR", "message": "Unable to clear prediction history."}), 500
    finally:
        session.close()
