"""Training script for the PhishGuard Multinomial Naive Bayes classifier.

Loads ``data/raw/emails.csv``, audits nulls/duplicates/class balance, cleans
text with the shared ``ml.preprocess.clean_text`` function, tunes a
``TfidfVectorizer -> MultinomialNB`` Pipeline with 5-fold stratified
``GridSearchCV``, saves ``models/phishing_nb.joblib``, and evaluates strictly
on the held-out 20% test set.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from ml.config import (
    CLEAN_DATA_PATH,
    CONFUSION_MATRIX_PATH,
    CV_FOLDS,
    DECISION_THRESHOLD,
    LABEL_COLUMN,
    LABEL_MAP,
    MAX_BODY_LENGTH,
    METRICS_PATH,
    MODEL_PATH,
    PARAM_GRID,
    RANDOM_SEED,
    RAW_DATA_PATH,
    REFIT_METRIC,
    SCORING,
    TEST_SIZE,
    TEST_SPLIT_PATH,
    TEXT_COLUMN,
    TRAINING_SOURCES,
)
from ml.evaluate import evaluate_model
from ml.predict import format_email_text
from ml.preprocess import clean_text

logger = logging.getLogger(__name__)


def load_and_prepare_data(
    csv_path: Path = RAW_DATA_PATH,
    text_col: str = TEXT_COLUMN,
    label_col: str = LABEL_COLUMN,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, audit, deduplicate, and preprocess the labeled email dataset.

    Args:
        csv_path: Path to the raw CSV dataset.
        text_col: Name of the column containing raw email text.
        label_col: Name of the binary label column (``0`` safe, ``1`` phishing/spam).

    Returns:
        Tuple of ``(prepared_df, dataset_stats)`` where ``prepared_df`` has
        columns ``text``, ``clean_text``, and ``label``.
    """
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at {csv_path}. Place emails.csv there before training."
        )

    raw_df = pd.read_csv(csv_path)
    missing_cols = {text_col, label_col} - set(raw_df.columns)
    if missing_cols:
        raise ValueError(
            f"Dataset at {csv_path} is missing expected columns {sorted(missing_cols)}. "
            f"Available columns: {list(raw_df.columns)}"
        )

    total_raw_rows = int(len(raw_df))
    logger.info("Loaded dataset from %s with %d rows.", csv_path, total_raw_rows)

    null_counts = {
        col: int(raw_df[col].isna().sum()) for col in (text_col, label_col)
    }
    logger.info("Null counts before cleaning: %s", null_counts)

    df = raw_df[[text_col, label_col]].dropna().copy()
    rows_after_nulls = int(len(df))
    null_rows_removed = total_raw_rows - rows_after_nulls

    # Map string class names (e.g. "Safe Email" / "Phishing Email") to 0/1 if needed.
    if df[label_col].dtype == object:
        df[label_col] = df[label_col].astype(str).str.strip().map(LABEL_MAP)
        unmapped = int(df[label_col].isna().sum())
        if unmapped > 0:
            logger.warning("Dropping %d rows with unmapped label values.", unmapped)
            df = df.dropna(subset=[label_col]).copy()

    df[text_col] = df[text_col].astype(str)
    df[label_col] = df[label_col].astype(int)

    # Cap extremely long outliers to match the backend serving truncation limit.
    truncated_count = int((df[text_col].str.len() > MAX_BODY_LENGTH).sum())
    if truncated_count > 0:
        logger.warning(
            "Truncating %d emails exceeding MAX_BODY_LENGTH=%d characters.",
            truncated_count,
            MAX_BODY_LENGTH,
        )
        df[text_col] = df[text_col].str.slice(0, MAX_BODY_LENGTH)

    raw_balance = {
        str(int(k)): int(v) for k, v in df[label_col].value_counts().sort_index().items()
    }
    logger.info("Class balance before deduplication: %s", raw_balance)

    exact_duplicates = int(df.duplicated(subset=[text_col, label_col]).sum())
    df = df.drop_duplicates(subset=[text_col, label_col]).copy()
    logger.info("Removed %d exact duplicate rows.", exact_duplicates)

    unique_labels = sorted(df[label_col].unique().tolist())
    if unique_labels != [0, 1]:
        raise ValueError(
            f"Expected binary labels [0, 1] in column '{label_col}', found {unique_labels}."
        )

    logger.info("Applying shared clean_text() preprocessing to %d emails...", len(df))
    df["clean_text"] = df[text_col].apply(clean_text)

    empty_mask = df["clean_text"].str.len() == 0
    empty_removed = int(empty_mask.sum())
    if empty_removed > 0:
        logger.warning("Dropping %d rows that became empty after clean_text().", empty_removed)
        df = df.loc[~empty_mask].copy()

    # Deduplicate on normalized text to prevent near-duplicate leakage across train/test.
    clean_duplicates = int(df.duplicated(subset=["clean_text"]).sum())
    if clean_duplicates > 0:
        df = df.drop_duplicates(subset=["clean_text"], keep="first").copy()
        logger.info(
            "Removed %d additional duplicate rows after clean_text() normalization.",
            clean_duplicates,
        )

    prepared_df = df.rename(columns={text_col: "text", label_col: "label"})[
        ["text", "clean_text", "label"]
    ].reset_index(drop=True)

    clean_balance = {
        str(int(k)): int(v)
        for k, v in prepared_df["label"].value_counts().sort_index().items()
    }
    logger.info(
        "Prepared dataset: %d rows | class balance: %s",
        len(prepared_df),
        clean_balance,
    )

    stats: dict[str, Any] = {
        "source_file": str(csv_path.name),
        "raw_rows": total_raw_rows,
        "null_counts": null_counts,
        "null_rows_removed": null_rows_removed,
        "exact_duplicates_removed": exact_duplicates,
        "clean_text_duplicates_removed": clean_duplicates,
        "empty_after_clean_removed": empty_removed,
        "truncated_over_max_length": truncated_count,
        "final_rows": int(len(prepared_df)),
        "class_balance": clean_balance,
    }
    return prepared_df, stats


def build_pipeline(params: Optional[dict[str, Any]] = None) -> Pipeline:
    """Create the TF-IDF + Multinomial Naive Bayes sklearn Pipeline.

    Args:
        params: Optional dictionary of pipeline hyperparameters (e.g., from CV).
    """
    pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer()),
            ("nb", MultinomialNB()),
        ]
    )
    if params:
        pipeline.set_params(**params)
    return pipeline


def _run_exact_grid_search_cv(
    x_train: list[str],
    y_train: np.ndarray,
    cv: StratifiedKFold,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Run an exact 5-fold stratified grid search matching ``PARAM_GRID``.

    Tokenizes each fold only once per ``ngram_range`` and evaluates all
    ``(min_df, max_df, sublinear_tf, nb__alpha)`` combinations in memory
    without duplicating large sparse matrices to disk. This is mathematically
    equivalent to ``GridSearchCV(scoring=['precision', 'f1', 'accuracy'], refit='f1')``
    while running roughly 20x faster on large bigram vocabularies.

    Args:
        x_train: Cleaned training email texts.
        y_train: Binary training labels aligned with ``x_train``.
        cv: Configured ``StratifiedKFold`` splitter.

    Returns:
        Tuple of ``(best_params, best_cv_scores)``.
    """
    ngram_ranges = PARAM_GRID["tfidf__ngram_range"]
    min_dfs = PARAM_GRID["tfidf__min_df"]
    max_dfs = PARAM_GRID["tfidf__max_df"]
    sublinear_opts = PARAM_GRID["tfidf__sublinear_tf"]
    alphas = PARAM_GRID["nb__alpha"]

    scores_acc: dict[tuple[Any, ...], dict[str, list[float]]] = {}
    for ng in ngram_ranges:
        for min_df in min_dfs:
            for max_df in max_dfs:
                for sublinear_tf in sublinear_opts:
                    for alpha in alphas:
                        key = (ng, min_df, max_df, sublinear_tf, alpha)
                        scores_acc[key] = {"precision": [], "f1": [], "accuracy": []}

    for fold_idx, (tr_idx, val_idx) in enumerate(cv.split(x_train, y_train), start=1):
        tr_texts = [x_train[i] for i in tr_idx]
        val_texts = [x_train[i] for i in val_idx]
        y_tr = y_train[tr_idx]
        y_val = y_train[val_idx]
        n_docs = len(tr_texts)

        logger.info("CV fold %d/%d: tokenizing and scoring parameter grid...", fold_idx, CV_FOLDS)
        for ng in ngram_ranges:
            count_vec = CountVectorizer(ngram_range=ng)
            x_tr_counts = count_vec.fit_transform(tr_texts)
            x_val_counts = count_vec.transform(val_texts)
            doc_freq = np.bincount(x_tr_counts.indices, minlength=x_tr_counts.shape[1])

            for min_df in min_dfs:
                for max_df in max_dfs:
                    max_count = int(max_df * n_docs) if isinstance(max_df, float) else int(max_df)
                    keep_mask = (doc_freq >= min_df) & (doc_freq <= max_count)
                    x_tr_sub = x_tr_counts[:, keep_mask]
                    x_val_sub = x_val_counts[:, keep_mask]

                    for sublinear_tf in sublinear_opts:
                        tfidf = TfidfTransformer(sublinear_tf=sublinear_tf)
                        x_tr_tfidf = tfidf.fit_transform(x_tr_sub)
                        x_val_tfidf = tfidf.transform(x_val_sub)

                        for alpha in alphas:
                            clf = MultinomialNB(alpha=alpha)
                            clf.fit(x_tr_tfidf, y_tr)
                            y_pred = clf.predict(x_val_tfidf)

                            key = (ng, min_df, max_df, sublinear_tf, alpha)
                            scores_acc[key]["precision"].append(
                                float(precision_score(y_val, y_pred, zero_division=0))
                            )
                            scores_acc[key]["f1"].append(
                                float(f1_score(y_val, y_pred, zero_division=0))
                            )
                            scores_acc[key]["accuracy"].append(
                                float(accuracy_score(y_val, y_pred))
                            )

    best_key = max(
        scores_acc.keys(),
        key=lambda k: float(np.mean(scores_acc[k][REFIT_METRIC])),
    )
    ng, min_df, max_df, sublinear_tf, alpha = best_key
    best_params: dict[str, Any] = {
        "tfidf__ngram_range": ng,
        "tfidf__min_df": min_df,
        "tfidf__max_df": max_df,
        "tfidf__sublinear_tf": sublinear_tf,
        "nb__alpha": alpha,
    }
    best_cv_scores = {
        metric: round(float(np.mean(scores_acc[best_key][metric])), 6)
        for metric in SCORING
    }
    return best_params, best_cv_scores


def _format_param_value(value: Any) -> Any:
    """Convert non-JSON-native parameter values (such as tuples) cleanly."""
    if isinstance(value, tuple):
        return list(value)
    return value


def load_and_prepare_sources(
    sources: list[dict[str, Any]] = TRAINING_SOURCES,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, audit, blend, and deduplicate multiple labeled email CSVs.

    Args:
        sources: List of dataset specification dictionaries from ``ml.config``.

    Returns:
        Tuple of ``(prepared_df, dataset_stats)`` where ``prepared_df`` has
        columns ``text``, ``clean_text``, and ``label``.
    """
    frames: list[pd.DataFrame] = []
    source_names: list[str] = []
    total_raw_rows = 0
    total_null_rows = 0
    total_truncated = 0
    total_empty = 0

    for spec in sources:
        path: Path = spec["path"]
        subj_col: Optional[str] = spec.get("subject_col")
        body_col: str = spec["body_col"]
        label_col: str = spec["label_col"]
        label_map: Optional[dict[str, int]] = spec.get("label_map")

        if not path.exists():
            raise FileNotFoundError(
                f"Training dataset not found at {path}. Check TRAINING_SOURCES in ml/config.py."
            )

        raw_df = pd.read_csv(path)
        raw_count = int(len(raw_df))
        total_raw_rows += raw_count
        source_names.append(path.name)

        required = {body_col, label_col}
        missing = required - set(raw_df.columns)
        if missing:
            raise ValueError(
                f"Dataset {path} is missing columns {sorted(missing)}. "
                f"Available: {list(raw_df.columns)}"
            )

        null_mask = raw_df[body_col].isna() | raw_df[label_col].isna()
        null_rows = int(null_mask.sum())
        total_null_rows += null_rows
        df = raw_df.loc[~null_mask].copy()

        if label_map is not None:
            df[label_col] = df[label_col].astype(str).str.strip().map(label_map)
            df = df.dropna(subset=[label_col]).copy()
        df["label"] = df[label_col].astype(int)
        df = df[df["label"].isin([0, 1])].copy()

        bodies = df[body_col].astype(str)
        trunc_count = int((bodies.str.len() > MAX_BODY_LENGTH).sum())
        total_truncated += trunc_count
        bodies = bodies.str.slice(0, MAX_BODY_LENGTH)

        if subj_col and subj_col in df.columns:
            subjects = df[subj_col].fillna("").astype(str)
            combined_texts = [format_email_text(s, b) for s, b in zip(subjects, bodies)]
        else:
            combined_texts = bodies.tolist()

        clean_texts = [clean_text(t) for t in combined_texts]
        part = pd.DataFrame(
            {
                "text": combined_texts,
                "clean_text": clean_texts,
                "label": df["label"].values,
            }
        )
        empty_count = int((part["clean_text"].str.len() == 0).sum())
        total_empty += empty_count
        part = part[part["clean_text"].str.len() > 0].copy()

        logger.info(
            "Loaded %s -> raw=%d, nulls_removed=%d, truncated=%d, empty=%d, kept=%d",
            path.name,
            raw_count,
            null_rows,
            trunc_count,
            empty_count,
            len(part),
        )
        frames.append(part)

    merged = pd.concat(frames, ignore_index=True)
    exact_duplicates = int(merged.duplicated(subset=["text", "label"]).sum())
    merged = merged.drop_duplicates(subset=["text", "label"]).copy()

    # Deduplicate on normalized text to prevent near-duplicate leakage across train/test.
    clean_duplicates = int(merged.duplicated(subset=["clean_text"]).sum())
    prepared_df = merged.drop_duplicates(subset=["clean_text"], keep="first").reset_index(
        drop=True
    )

    clean_balance = {
        str(int(k)): int(v)
        for k, v in prepared_df["label"].value_counts().sort_index().items()
    }
    logger.info(
        "Blended dataset ready: %d unique rows (exact_dupes_removed=%d, "
        "clean_text_dupes_removed=%d) | class balance: %s",
        len(prepared_df),
        exact_duplicates,
        clean_duplicates,
        clean_balance,
    )

    stats: dict[str, Any] = {
        "source_files": source_names,
        "raw_rows": total_raw_rows,
        "null_rows_removed": total_null_rows,
        "exact_duplicates_removed": exact_duplicates,
        "clean_text_duplicates_removed": clean_duplicates,
        "empty_after_clean_removed": total_empty,
        "truncated_over_max_length": total_truncated,
        "final_rows": int(len(prepared_df)),
        "class_balance": clean_balance,
    }
    return prepared_df, stats


def train_and_evaluate() -> dict[str, Any]:
    """Run the full training, tuning, saving, and test-set evaluation workflow.

    Returns:
        Evaluation metrics dictionary written to ``models/metrics.json``.
    """
    prepared_df, dataset_stats = load_and_prepare_sources()

    CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    prepared_df.to_csv(CLEAN_DATA_PATH, index=False)
    logger.info("Saved cleaned dataset snapshot to %s", CLEAN_DATA_PATH)

    x_train_df, x_test_df, y_train, y_test = train_test_split(
        prepared_df[["text", "clean_text"]],
        prepared_df["label"],
        test_size=TEST_SIZE,
        stratify=prepared_df["label"],
        random_state=RANDOM_SEED,
    )

    test_split_df = x_test_df.copy()
    test_split_df["label"] = y_test.values
    test_split_df.to_csv(TEST_SPLIT_PATH, index=False)
    logger.info(
        "Split dataset -> train: %d rows | held-out test: %d rows (saved to %s)",
        len(x_train_df),
        len(x_test_df),
        TEST_SPLIT_PATH,
    )

    dataset_stats["train_rows"] = int(len(x_train_df))
    dataset_stats["test_rows"] = int(len(x_test_df))

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    logger.info(
        "Starting exact %d-fold StratifiedKFold grid search (refit='%s', in-memory)...",
        CV_FOLDS,
        REFIT_METRIC,
    )
    x_train_list = x_train_df["clean_text"].tolist()
    y_train_arr = np.asarray(y_train, dtype=int)

    raw_best_params, cv_scores = _run_exact_grid_search_cv(
        x_train=x_train_list,
        y_train=y_train_arr,
        cv=cv,
    )
    best_params = {k: _format_param_value(v) for k, v in raw_best_params.items()}

    logger.info("Best parameters: %s", raw_best_params)
    logger.info("Best CV scores (mean across %d folds): %s", CV_FOLDS, cv_scores)

    # Refit the standard sklearn Pipeline on the full training split only.
    best_estimator = build_pipeline(raw_best_params)
    best_estimator.fit(x_train_list, y_train_arr.tolist())

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_estimator, MODEL_PATH)
    logger.info("Saved best pipeline to %s", MODEL_PATH)

    metrics = evaluate_model(
        model=best_estimator,
        x_test=x_test_df["clean_text"].tolist(),
        y_test=y_test.tolist(),
        threshold=DECISION_THRESHOLD,
        metrics_path=METRICS_PATH,
        cm_path=CONFUSION_MATRIX_PATH,
        extra_metadata={
            "dataset": dataset_stats,
            "best_params": best_params,
            "cv_scores": cv_scores,
        },
    )
    return metrics


def main() -> None:
    """CLI entry point for training and evaluating the model."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    train_and_evaluate()


if __name__ == "__main__":
    main()
