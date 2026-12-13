"""Flask application factory and entrypoint for Multilingual ToxicGuard AI."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from flask import Flask, jsonify
from flask_cors import CORS

from backend.config import BackendConfig
from backend.database.db import check_db_health, init_db
from backend.routes.analytics import analytics_bp
from backend.routes.explain import explain_bp
from backend.routes.history import history_bp
from backend.routes.predict import predict_bp
from backend.services.model_service import ModelService

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def create_app(
    config_overrides: Optional[Dict[str, Any]] = None,
    model_service: Optional[ModelService] = None,
) -> Flask:
    """Create and configure the Flask REST API application."""
    app = Flask(__name__)

    model_dir = Path(
        (config_overrides or {}).get("MODEL_DIR", BackendConfig.MODEL_DIR)
    )
    db_path = Path(
        (config_overrides or {}).get("DATABASE_PATH", BackendConfig.DATABASE_PATH)
    )
    cors_origins_raw = str(
        (config_overrides or {}).get("CORS_ORIGINS", BackendConfig.CORS_ORIGINS)
    )
    origins = [o.strip() for o in cors_origins_raw.split(",") if o.strip()]

    CORS(app, resources={r"/api/*": {"origins": origins or "*"}})

    engine, session_factory = init_db(db_path)
    app.extensions["db_engine"] = engine
    app.extensions["db_session"] = session_factory

    if model_service is None:
        model_service = ModelService(model_dir=model_dir, ig_steps=BackendConfig.IG_STEPS)
    app.extensions["model_service"] = model_service

    app.register_blueprint(predict_bp)
    app.register_blueprint(explain_bp)
    app.register_blueprint(history_bp)
    app.register_blueprint(analytics_bp)

    @app.route("/api/health", methods=["GET"])
    def health_check():
        db_ok = check_db_health(app.extensions["db_session"])
        ms: ModelService = app.extensions["model_service"]
        status_info = ms.get_status()
        overall_status = "ok" if db_ok else "degraded"
        return jsonify(
            {
                "status": overall_status,
                "database": "connected" if db_ok else "error",
                **status_info,
            }
        ), 200

    @app.errorhandler(404)
    def not_found(_err):
        return jsonify({"error": "NOT_FOUND", "message": "Requested endpoint does not exist."}), 404

    @app.errorhandler(405)
    def method_not_allowed(_err):
        return jsonify({"error": "METHOD_NOT_ALLOWED", "message": "HTTP method not allowed."}), 405

    @app.errorhandler(500)
    def internal_error(_err):
        return jsonify({"error": "INTERNAL_ERROR", "message": "An unexpected internal error occurred."}), 500

    return app


if __name__ == "__main__":
    application = create_app()
    logger.info("Starting ToxicGuard AI backend on %s:%s", BackendConfig.HOST, BackendConfig.PORT)
    application.run(host=BackendConfig.HOST, port=BackendConfig.PORT, debug=BackendConfig.DEBUG)
