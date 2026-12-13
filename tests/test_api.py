"""Automated Flask REST API & SQLite integration tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app import create_app
from backend.services.model_service import ModelService
from ml.explainability import ToxicGuardExplainer
from ml.predict import ToxicGuardPredictor
from tests.test_model import TinySentencePieceTokenizer, TinyToxicityClassifier


@pytest.fixture()
def app_without_model(tmp_path: Path):
    return create_app(
        config_overrides={
            "MODEL_DIR": str(tmp_path / "missing_model"),
            "DATABASE_PATH": str(tmp_path / "test_nomodel.db"),
        }
    )


@pytest.fixture()
def app_with_model(tmp_path: Path):
    model = TinyToxicityClassifier()
    tok = TinySentencePieceTokenizer()
    predictor = ToxicGuardPredictor(model=model, tokenizer=tok)
    explainer = ToxicGuardExplainer(model=model, tokenizer=tok, n_steps=16)
    ms = ModelService(model_dir=tmp_path, predictor=predictor, explainer=explainer)
    return create_app(
        config_overrides={
            "MODEL_DIR": str(tmp_path),
            "DATABASE_PATH": str(tmp_path / "test_api.db"),
        },
        model_service=ms,
    )


def test_health_and_model_unavailable_returns_503(app_without_model):
    client = app_without_model.test_client()
    health = client.get("/api/health")
    assert health.status_code == 200
    data = health.get_json()
    assert data["status"] == "ok"
    assert data["database"] == "connected"
    assert data["model_ready"] is False

    pred = client.post("/api/predict", json={"text": "Your behavior is disgusting"})
    assert pred.status_code == 503
    assert pred.get_json()["error"] == "MODEL_NOT_READY"

    exp = client.post("/api/explain", json={"text": "Your behavior is disgusting"})
    assert exp.status_code == 503
    assert exp.get_json()["error"] == "MODEL_NOT_READY"


def test_predict_all_languages_validation_history_and_analytics(app_with_model):
    client = app_with_model.test_client()

    # Empty input -> 400
    bad = client.post("/api/predict", json={"text": "   "})
    assert bad.status_code == 400

    samples = [
        ("Your behavior is disgusting", "English"),
        ("तुम बहुत बुरे हो", "Hindi"),
        ("Tum bahut bure ho", "Roman Hindi"),
        ("ನೀನು ತುಂಬಾ ಕೆಟ್ಟವನು", "Kannada"),
        ("Neenu tumba kettavanu", "Roman Kannada"),
        ("Yaar tum bahut stupid ho", "Hindi-English Code-Mixed"),
        ("Bro neenu tumba stupid mathadtiya", "Kannada-English Code-Mixed"),
        ("こんにちは世界", "Unsupported"),
    ]

    created_ids = []
    for text, expected_lang in samples:
        resp = client.post("/api/predict", json={"text": text, "language": "auto"})
        assert resp.status_code == 200
        body = resp.get_json()
        assert body["language"] == expected_lang
        assert body["prediction"] in {"toxic", "non_toxic"}
        assert "toxic" in body["probabilities"]
        assert "non_toxic" in body["probabilities"]
        created_ids.append(body["id"])

    # Extremely long input handled safely
    long_resp = client.post("/api/predict", json={"text": "stupid " * 1200})
    assert long_resp.status_code == 200
    assert long_resp.get_json()["was_truncated"] is True

    # Explainability endpoint
    exp_resp = client.post("/api/explain", json={"text": "You are a stupid person."})
    assert exp_resp.status_code == 200
    exp_body = exp_resp.get_json()
    assert exp_body["method"] == "Captum LayerIntegratedGradients"
    assert exp_body["word_attributions"][0]["word"] == "stupid"
    assert exp_body["validation"]["faithfulness_verified"] is True

    # History search and filtering
    hist_all = client.get("/api/history").get_json()
    assert hist_all["total"] == len(samples) + 1

    hist_search = client.get("/api/history?search=kettavanu").get_json()
    assert hist_search["total"] == 1
    assert hist_search["items"][0]["detected_language"] == "Roman Kannada"

    # Analytics endpoint
    analytics = client.get("/api/analytics").get_json()
    assert analytics["total_predictions"] == len(samples) + 1
    assert analytics["toxic_predictions"] + analytics["non_toxic_predictions"] == len(samples) + 1
    assert len(analytics["language_distribution"]) >= 5

    # Delete individual record
    del_resp = client.delete(f"/api/history/{created_ids[0]}")
    assert del_resp.status_code == 200
    assert client.get("/api/history").get_json()["total"] == len(samples)

    # Clear remaining history
    clear_resp = client.delete("/api/history")
    assert clear_resp.status_code == 200
    assert client.get("/api/history").get_json()["total"] == 0
