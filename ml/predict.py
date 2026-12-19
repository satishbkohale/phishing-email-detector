"""Inference and term-level explanation module for PhishGuard."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from ml.config import DECISION_THRESHOLD, MODEL_PATH, TOP_K_TERMS
from ml.preprocess import clean_text

logger = logging.getLogger(__name__)

_cached_model: Optional[Pipeline] = None
_cached_model_path: Optional[Path] = None
_cached_feature_names: Optional[np.ndarray] = None
_cached_log_prob_diff: Optional[np.ndarray] = None
_cached_phishing_idx: int = 1


def _populate_feature_cache(model: Pipeline) -> None:
    """Cache vocabulary names and class log-prob diffs once per loaded model.

    Avoids rebuilding millions of bigram feature strings on every request,
    cutting per-email inference latency from ~1.4 s to ~2 ms.
    """
    global _cached_feature_names, _cached_log_prob_diff, _cached_phishing_idx

    classes = list(model.classes_)
    phishing_idx = classes.index(1)
    safe_idx = classes.index(0)

    tfidf = model.named_steps["tfidf"]
    nb = model.named_steps["nb"]

    _cached_phishing_idx = phishing_idx
    _cached_feature_names = tfidf.get_feature_names_out()
    _cached_log_prob_diff = nb.feature_log_prob_[phishing_idx] - nb.feature_log_prob_[safe_idx]


def load_model(model_path: Path = MODEL_PATH, force_reload: bool = False) -> Pipeline:
    """Load and cache the trained sklearn Pipeline from disk.

    Args:
        model_path: Path to the serialized ``joblib`` model file.
        force_reload: Reload from disk even if already cached.

    Returns:
        Trained sklearn ``Pipeline`` containing ``tfidf`` and ``nb`` steps.
    """
    global _cached_model, _cached_model_path

    resolved = model_path.resolve()
    if not force_reload and _cached_model is not None and _cached_model_path == resolved:
        return _cached_model

    if not resolved.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {resolved}. Run `python -m ml.train` first."
        )

    model: Pipeline = joblib.load(resolved)
    _populate_feature_cache(model)
    _cached_model = model
    _cached_model_path = resolved
    logger.info("Loaded model and cached feature weights from %s", resolved)
    return model


def format_email_text(subject: Optional[str], body: Optional[str]) -> str:
    """Combine email subject and body to match the training dataset format.

    Args:
        subject: Email subject line (may be empty or ``None``).
        body: Email body text (may be empty or ``None``).

    Returns:
        Combined raw email string ready for ``clean_text()``.
    """
    clean_subject = (subject or "").strip()
    clean_body = (body or "").strip()
    if clean_subject and clean_body:
        return f"Subject: {clean_subject}\n{clean_body}"
    if clean_subject:
        return f"Subject: {clean_subject}"
    return clean_body


def _extract_top_phishing_terms(
    model: Pipeline,
    cleaned_text: str,
    phishing_idx: int,
    safe_idx: int,
    top_k: int = TOP_K_TERMS,
) -> list[str]:
    """Return the terms pushing this email most strongly toward phishing.

    Scores each term present in ``cleaned_text`` by:
        ``(feature_log_prob_[phishing] - feature_log_prob_[safe]) * tfidf_value``

    Args:
        model: Trained sklearn Pipeline with ``tfidf`` and ``nb`` steps.
        cleaned_text: Preprocessed email text produced by ``clean_text()``.
        phishing_idx: Class index for phishing/spam (label ``1``).
        safe_idx: Class index for safe/legitimate (label ``0``).
        top_k: Maximum number of terms to return.

    Returns:
        Ordered list of up to ``top_k`` terms with positive phishing contribution.
    """
    if not cleaned_text or top_k <= 0:
        return []

    tfidf = model.named_steps["tfidf"]
    vec = tfidf.transform([cleaned_text])
    if vec.nnz == 0:
        return []

    if model is _cached_model and _cached_feature_names is not None and _cached_log_prob_diff is not None:
        feature_names = _cached_feature_names
        log_prob_diff = _cached_log_prob_diff
    else:
        nb = model.named_steps["nb"]
        feature_names = tfidf.get_feature_names_out()
        log_prob_diff = nb.feature_log_prob_[phishing_idx] - nb.feature_log_prob_[safe_idx]

    indices = vec.indices
    values = vec.data
    contributions = log_prob_diff[indices] * values

    # Keep only terms that pushed the decision toward the phishing class.
    positive_mask = contributions > 0
    if not np.any(positive_mask):
        return []

    pos_indices = indices[positive_mask]
    pos_scores = contributions[positive_mask]
    top_order = np.argsort(pos_scores)[::-1][:top_k]

    return [str(feature_names[pos_indices[i]]) for i in top_order]


def predict(
    subject: str,
    body: str,
    threshold: float = DECISION_THRESHOLD,
    top_k: int = TOP_K_TERMS,
    model: Optional[Pipeline] = None,
) -> dict[str, Any]:
    """Classify an email as ``"phishing"`` or ``"safe"`` with explanation terms.

    Args:
        subject: Email subject line.
        body: Email body content.
        threshold: Probability cutoff above which emails are labeled ``"phishing"``.
        top_k: Maximum number of suspicious terms to include in ``top_terms``.
        model: Optional pre-loaded Pipeline; if omitted, loads the cached model.

    Returns:
        Dictionary with keys ``label``, ``phishing_probability``, and ``top_terms``.
    """
    pipeline = model if model is not None else load_model()
    combined = format_email_text(subject, body)
    cleaned = clean_text(combined)

    classes = list(pipeline.classes_)
    phishing_idx = classes.index(1)
    safe_idx = classes.index(0)

    proba = float(pipeline.predict_proba([cleaned])[0, phishing_idx])
    proba = float(np.clip(proba, 0.0, 1.0))
    label = "phishing" if proba >= threshold else "safe"

    top_terms = _extract_top_phishing_terms(
        model=pipeline,
        cleaned_text=cleaned,
        phishing_idx=phishing_idx,
        safe_idx=safe_idx,
        top_k=top_k,
    )

    return {
        "label": label,
        "phishing_probability": round(proba, 6),
        "top_terms": top_terms,
    }
