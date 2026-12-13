"""Analytics API route: GET /api/analytics."""

from __future__ import annotations

import logging
from collections import defaultdict

from flask import Blueprint, current_app, jsonify

from backend.database.models import PredictionHistory

logger = logging.getLogger(__name__)
analytics_bp = Blueprint("analytics", __name__)


@analytics_bp.route("/api/analytics", methods=["GET"])
def get_analytics():
    session_factory = current_app.extensions["db_session"]
    session = session_factory()
    try:
        records = session.query(PredictionHistory).order_by(PredictionHistory.created_at.asc()).all()
        total = len(records)
        toxic_count = sum(1 for r in records if r.predicted_label == "toxic")
        non_toxic_count = total - toxic_count
        detection_rate = round((toxic_count / total) * 100, 2) if total > 0 else 0.0

        lang_counts = defaultdict(int)
        lang_tox = defaultdict(lambda: {"language": "", "toxic": 0, "non_toxic": 0, "total": 0})
        daily_counts = defaultdict(lambda: {"date": "", "toxic": 0, "non_toxic": 0, "total": 0})

        for r in records:
            lang = r.detected_language or "Unknown"
            lang_counts[lang] += 1
            lang_tox[lang]["language"] = lang
            lang_tox[lang]["total"] += 1
            if r.predicted_label == "toxic":
                lang_tox[lang]["toxic"] += 1
            else:
                lang_tox[lang]["non_toxic"] += 1

            date_key = r.created_at.strftime("%Y-%m-%d") if r.created_at else "unknown"
            daily_counts[date_key]["date"] = date_key
            daily_counts[date_key]["total"] += 1
            if r.predicted_label == "toxic":
                daily_counts[date_key]["toxic"] += 1
            else:
                daily_counts[date_key]["non_toxic"] += 1

        language_distribution = [
            {"language": k, "count": v}
            for k, v in sorted(lang_counts.items(), key=lambda item: item[1], reverse=True)
        ]

        return jsonify(
            {
                "total_predictions": total,
                "toxic_predictions": toxic_count,
                "non_toxic_predictions": non_toxic_count,
                "detection_rate": detection_rate,
                "toxicity_distribution": [
                    {"name": "Toxic", "value": toxic_count},
                    {"name": "Non-toxic", "value": non_toxic_count},
                ],
                "language_distribution": language_distribution,
                "language_toxicity_breakdown": list(lang_tox.values()),
                "predictions_over_time": [daily_counts[k] for k in sorted(daily_counts.keys())],
            }
        ), 200
    except Exception:
        logger.exception("Failed to compute analytics")
        return jsonify({"error": "DATABASE_ERROR", "message": "Unable to compute analytics."}), 500
    finally:
        session.close()
