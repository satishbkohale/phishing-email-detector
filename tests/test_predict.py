"""Unit tests for model inference and explanations in ml.predict."""

from __future__ import annotations

from ml.predict import predict


def test_predict_output_schema_and_bounds() -> None:
    result = predict(
        subject="Project update",
        body="Hi team, the quarterly budget review meeting is scheduled for Tuesday at 10am.",
    )
    assert set(result.keys()) == {"label", "phishing_probability", "top_terms"}
    assert result["label"] in {"phishing", "safe"}
    assert isinstance(result["phishing_probability"], float)
    assert 0.0 <= result["phishing_probability"] <= 1.0
    assert isinstance(result["top_terms"], list)
    assert len(result["top_terms"]) <= 5
    assert all(isinstance(term, str) for term in result["top_terms"])


def test_obvious_phishing_scores_higher_than_normal_email() -> None:
    phishing = predict(
        subject="Urgent Action Required",
        body="urgent: verify your account now, click here or your password will be suspended",
    )
    normal = predict(
        subject="Lunch plans",
        body="Hi Sarah, thanks for sending over the meeting notes from yesterday. Let us catch up on Friday.",
    )
    assert phishing["phishing_probability"] > normal["phishing_probability"]


def test_threshold_controls_label() -> None:
    text = "Hello, please review the attached project schedule before Thursday."
    always_phishing = predict(subject="Schedule", body=text, threshold=0.0)
    never_phishing = predict(subject="Schedule", body=text, threshold=1.01)
    assert always_phishing["label"] == "phishing"
    assert never_phishing["label"] == "safe"


def test_empty_input_does_not_crash() -> None:
    result = predict(subject="", body="")
    assert set(result.keys()) == {"label", "phishing_probability", "top_terms"}
    assert 0.0 <= result["phishing_probability"] <= 1.0
    assert result["top_terms"] == []
