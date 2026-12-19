"""Integration tests for the PhishGuard FastAPI backend."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from ml.config import MAX_BODY_LENGTH, MODEL_VERSION


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Provide a TestClient with FastAPI lifespan startup executed once."""
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_valid_email_schema(client: TestClient) -> None:
    response = client.post(
        "/predict",
        json={
            "subject": "Weekly sync",
            "body": "Hi team, let us review the roadmap tomorrow at 10am.",
            "sender": "colleague@company.example",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert set(data.keys()) == {"label", "phishing_probability", "top_terms", "model_version"}
    assert data["label"] in {"phishing", "safe"}
    assert 0.0 <= data["phishing_probability"] <= 1.0
    assert isinstance(data["top_terms"], list)
    assert len(data["top_terms"]) <= 5
    assert data["model_version"] == MODEL_VERSION


def test_predict_accepts_null_sender_and_scores_phishing_higher(client: TestClient) -> None:
    phish = client.post(
        "/predict",
        json={
            "subject": "Urgent Action Required",
            "body": "Verify your account now, click https://evil.example/login or your password will be suspended.",
            "sender": None,
        },
    )
    safe = client.post(
        "/predict",
        json={
            "subject": "Lunch plans",
            "body": "Are you free for lunch on Friday around noon?",
            "sender": None,
        },
    )
    assert phish.status_code == 200
    assert safe.status_code == 200
    assert phish.json()["phishing_probability"] > safe.json()["phishing_probability"]
    assert phish.json()["label"] == "phishing"
    assert safe.json()["label"] == "safe"


def test_predict_rejects_empty_and_whitespace_input(client: TestClient) -> None:
    empty_resp = client.post("/predict", json={"subject": "", "body": "", "sender": None})
    ws_resp = client.post("/predict", json={"subject": "   ", "body": "\n\t  ", "sender": None})
    assert empty_resp.status_code == 422
    assert ws_resp.status_code == 422


def test_predict_rejects_non_text_input_after_cleaning(client: TestClient) -> None:
    resp = client.post(
        "/predict",
        json={"subject": "", "body": "<script>alert(1)</script> !!! ???", "sender": None},
    )
    assert resp.status_code == 422


def test_predict_truncates_oversized_body(client: TestClient) -> None:
    huge_body = ("project update meeting notes " * 1000)
    assert len(huge_body) > MAX_BODY_LENGTH
    resp = client.post("/predict", json={"subject": "Long thread", "body": huge_body})
    assert resp.status_code == 200
    assert resp.json()["label"] in {"phishing", "safe"}


def test_cors_allows_extension_and_localhost_only(client: TestClient) -> None:
    ext_origin = "chrome-extension://" + ("a" * 32)
    ok_ext = client.options(
        "/predict",
        headers={
            "Origin": ext_origin,
            "Access-Control-Request-Method": "POST",
        },
    )
    assert ok_ext.headers.get("access-control-allow-origin") == ext_origin

    ok_local = client.options(
        "/predict",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert ok_local.headers.get("access-control-allow-origin") == "http://localhost:3000"

    blocked = client.options(
        "/predict",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in blocked.headers
