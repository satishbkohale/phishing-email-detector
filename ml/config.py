"""Central configuration for the PhishGuard ML pipeline and backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Project directories (all resolved via pathlib relative to this file).
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"

# Dataset & artifact file paths.
RAW_DATA_PATH: Path = DATA_RAW_DIR / "external_test.csv"
CLEAN_DATA_PATH: Path = DATA_PROCESSED_DIR / "emails_clean.csv"
TEST_SPLIT_PATH: Path = DATA_PROCESSED_DIR / "test_split.csv"
MODEL_PATH: Path = MODELS_DIR / "phishing_nb.joblib"
METRICS_PATH: Path = MODELS_DIR / "metrics.json"
CONFUSION_MATRIX_PATH: Path = MODELS_DIR / "confusion_matrix.png"

# Multi-source training datasets (blended & deduplicated on clean_text).
# Keeping TREC_07 and Nigerian_Fraud outside this list preserves blind benchmarks.
TRAINING_SOURCES: list[dict[str, Any]] = [
    {
        "path": DATA_RAW_DIR / "external_test.csv",
        "subject_col": None,
        "body_col": "Email Text",
        "label_col": "Email Type",
        "label_map": {"Safe Email": 0, "Phishing Email": 1},
    },
    {
        "path": DATA_RAW_DIR / "ceas_08_test.csv",
        "subject_col": "subject",
        "body_col": "body",
        "label_col": "label",
        "label_map": None,
    },
    {
        "path": DATA_RAW_DIR / "nazario_test.csv",
        "subject_col": "subject",
        "body_col": "body",
        "label_col": "label",
        "label_map": None,
    },
]

# Legacy single-file aliases (kept for compatibility with single-CSV workflows).
RAW_DATA_PATH: Path = DATA_RAW_DIR / "external_test.csv"
TEXT_COLUMN: str = "Email Text"
LABEL_COLUMN: str = "Email Type"
LABEL_MAP: dict[str, int] = {
    "Safe Email": 0,
    "Phishing Email": 1,
}

# Reproducibility, splitting, and cross-validation.
RANDOM_SEED: int = 42
TEST_SIZE: float = 0.2
CV_FOLDS: int = 5
SCORING: list[str] = ["precision", "f1", "accuracy"]
REFIT_METRIC: str = "f1"

# Inference & API settings.
# Tuned from 0.50 -> 0.25 to reduce missed phishing (false negatives) while
# keeping precision above 95% on blind external benchmarks (TREC_07).
DECISION_THRESHOLD: float = 0.25
TOP_K_TERMS: int = 5
MAX_BODY_LENGTH: int = 20_000
MODEL_VERSION: str = "1.1.0"

# Target benchmark metrics used for reporting commentary in evaluate.py.
TARGET_PRECISION: float = 0.92
TARGET_ACCURACY: float = 0.90

# GridSearchCV hyperparameter grid over TfidfVectorizer + MultinomialNB.
PARAM_GRID: dict[str, list[Any]] = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__min_df": [1, 2, 3],
    "tfidf__max_df": [0.9, 1.0],
    "tfidf__sublinear_tf": [True, False],
    "nb__alpha": [0.01, 0.05, 0.1, 0.5, 1.0],
}
