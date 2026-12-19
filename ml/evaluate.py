"""Evaluation utilities for the PhishGuard phishing/spam classifier.

Evaluates a trained sklearn Pipeline strictly on the held-out test set,
writes ``models/metrics.json``, and renders ``models/confusion_matrix.png``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional, Sequence

import joblib
import matplotlib

# Use a non-interactive backend so plotting works in headless/CLI environments.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from ml.config import (
    CONFUSION_MATRIX_PATH,
    DECISION_THRESHOLD,
    METRICS_PATH,
    MODEL_PATH,
    MODEL_VERSION,
    TARGET_ACCURACY,
    TARGET_PRECISION,
    TEST_SPLIT_PATH,
)

logger = logging.getLogger(__name__)


def _get_positive_class_index(model: Pipeline, positive_label: int = 1) -> int:
    """Return the column index for ``positive_label`` in ``predict_proba``."""
    classes = list(model.classes_)
    if positive_label not in classes:
        raise ValueError(
            f"Positive label {positive_label} not found in model classes: {classes}"
        )
    return classes.index(positive_label)


def plot_confusion_matrix(
    cm: np.ndarray,
    output_path: Path = CONFUSION_MATRIX_PATH,
) -> Path:
    """Save a labeled confusion matrix heatmap (counts and row percentages).

    Args:
        cm: 2x2 confusion matrix ordered ``[[TN, FP], [FN, TP]]``.
        output_path: Destination PNG file path.

    Returns:
        Path to the saved PNG file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    row_sums = cm.sum(axis=1, keepdims=True)
    percentages = np.divide(
        cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0
    ) * 100.0
    annot = np.array(
        [
            [f"{cm[i, j]}\n({percentages[i, j]:.1f}%)" for j in range(cm.shape[1])]
            for i in range(cm.shape[0])
        ]
    )

    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted Safe (0)", "Predicted Phishing (1)"],
        yticklabels=["Actual Safe (0)", "Actual Phishing (1)"],
        linewidths=0.8,
        linecolor="#e0e0e0",
        ax=ax,
    )
    ax.set_title("PhishGuard — Test Set Confusion Matrix", pad=12)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    logger.info("Saved confusion matrix plot to %s", output_path)
    return output_path


def _log_evaluation_commentary(
    metrics: dict[str, Any],
    tn: int,
    fp: int,
    fn: int,
    tp: int,
) -> None:
    """Log honest metric analysis, recall commentary, and improvement ideas."""
    precision = metrics["precision"]
    recall = metrics["recall"]
    accuracy = metrics["accuracy"]

    logger.info(
        "Recall commentary: caught %d/%d phishing emails (recall=%.4f). "
        "Missed phishing emails (false negatives): %d; false alarms (false positives): %d. "
        "In phishing detection, a false negative is costlier than a false positive "
        "because a missed attack can lead to credential theft or malware.",
        tp,
        tp + fn,
        recall,
        fn,
        fp,
    )

    if precision < TARGET_PRECISION or accuracy < TARGET_ACCURACY:
        suggestions = [
            "Lower or tune DECISION_THRESHOLD on a validation set to balance precision vs. recall.",
            "Try ComplementNB or LogisticRegression alongside MultinomialNB for imbalanced classes.",
            "Add engineered features (URL count, suspicious TLDs, sender domain mismatch, uppercase ratio).",
            "Expand the training corpus with recent real-world phishing datasets (not only spam/ham).",
            "Tune subword/character n-grams (analyzer='char_wb') to catch obfuscated words.",
        ]
        logger.warning(
            "One or more target benchmarks were not met "
            "(precision=%.4f vs target %.2f, accuracy=%.4f vs target %.2f). "
            "Suggested improvements: %s",
            precision,
            TARGET_PRECISION,
            accuracy,
            TARGET_ACCURACY,
            " | ".join(suggestions),
        )
    else:
        logger.info(
            "Target benchmarks met on the held-out test set "
            "(precision=%.4f >= %.2f, accuracy=%.4f >= %.2f).",
            precision,
            TARGET_PRECISION,
            accuracy,
            TARGET_ACCURACY,
        )


def evaluate_model(
    model: Pipeline,
    x_test: Sequence[str],
    y_test: Sequence[int],
    threshold: float = DECISION_THRESHOLD,
    metrics_path: Path = METRICS_PATH,
    cm_path: Path = CONFUSION_MATRIX_PATH,
    extra_metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Evaluate ``model`` on held-out test data and persist metrics and plot.

    Args:
        model: Trained sklearn Pipeline supporting ``predict_proba``.
        x_test: Preprocessed email strings from the held-out test split.
        y_test: True binary labels (``0`` = safe, ``1`` = phishing/spam).
        threshold: Probability threshold for assigning the phishing label.
        metrics_path: Destination JSON file for evaluation metrics.
        cm_path: Destination PNG file for the confusion matrix plot.
        extra_metadata: Optional training metadata (best params, CV scores, etc.).

    Returns:
        Dictionary of real, unrounded-up evaluation metrics and metadata.
    """
    y_true = np.asarray(y_test, dtype=int)
    pos_idx = _get_positive_class_index(model, positive_label=1)
    y_proba = model.predict_proba(list(x_test))[:, pos_idx]
    y_pred = (y_proba >= threshold).astype(int)

    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_true, y_proba))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=["safe", "phishing"],
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=["safe", "phishing"],
        zero_division=0,
    )

    metrics: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "threshold": float(threshold),
        "test_samples": int(len(y_true)),
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "roc_auc": round(roc_auc, 6),
        "confusion_matrix": {
            "matrix": cm.tolist(),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "classification_report": report_dict,
    }

    if extra_metadata:
        metrics.update(extra_metadata)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    plot_confusion_matrix(cm, output_path=cm_path)

    logger.info("Saved evaluation metrics to %s", metrics_path)
    logger.info(
        "Held-out test metrics -> accuracy=%.4f, precision=%.4f, recall=%.4f, "
        "f1=%.4f, roc_auc=%.4f",
        accuracy,
        precision,
        recall,
        f1,
        roc_auc,
    )
    logger.info("Classification report:\n%s", report_text)
    _log_evaluation_commentary(metrics, tn, fp, fn, tp)

    return metrics


def main() -> None:
    """Run standalone evaluation on the saved model and held-out test split."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run `python -m ml.train` first."
        )
    if not TEST_SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Held-out test split not found at {TEST_SPLIT_PATH}. Run `python -m ml.train` first."
        )

    model: Pipeline = joblib.load(MODEL_PATH)
    test_df = pd.read_csv(TEST_SPLIT_PATH)
    x_test = test_df["clean_text"].fillna("").astype(str).tolist()
    y_test = test_df["label"].astype(int).tolist()

    existing_meta: dict[str, Any] = {}
    if METRICS_PATH.exists():
        with METRICS_PATH.open("r", encoding="utf-8") as fh:
            previous = json.load(fh)
        for key in ("dataset", "best_params", "cv_scores"):
            if key in previous:
                existing_meta[key] = previous[key]

    evaluate_model(
        model=model,
        x_test=x_test,
        y_test=y_test,
        threshold=DECISION_THRESHOLD,
        metrics_path=METRICS_PATH,
        cm_path=CONFUSION_MATRIX_PATH,
        extra_metadata=existing_meta,
    )


if __name__ == "__main__":
    main()
