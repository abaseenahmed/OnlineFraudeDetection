"""Train and tune a baseline and improved chronological fraud model."""
from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
except ImportError:
    xgb = None

ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = ROOT / "artifacts"
TRAIN_PATH = ARTIFACT_DIR / "train_features.parquet"
TEST_PATH = ARTIFACT_DIR / "test_features.parquet"
METADATA_PATH = ARTIFACT_DIR / "feature_metadata.json"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger("train")


def load_features() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Load feature artifacts and fail if the cleaning stage was skipped."""
    if not TRAIN_PATH.exists() or not TEST_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("Feature artifacts missing; run clean_data.py then features.py")
    train = pd.read_parquet(TRAIN_PATH)
    test = pd.read_parquet(TEST_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    if "is_fraud" not in train.columns:
        raise ValueError("Target is missing from training features")
    assert train["timestamp"].max() <= test["timestamp"].min()
    for name in metadata["feature_names"]:
        assert "fraud" not in name.lower(), f"Forbidden target-derived feature: {name}"
    LOGGER.info("Training received %d rows; test has %d rows; schema=%s",
                len(train), len(test), list(train.columns))
    return train, test, metadata


def tune_scale_pos_weight(
    X: np.ndarray,
    y: np.ndarray,
    candidates: Tuple[int, ...] = (5, 10, 20, 50),
) -> Tuple[float, float]:
    """Tune XGBoost scale_pos_weight using chronological training folds only."""
    if xgb is None:
        raise RuntimeError("XGBoost is required for the improved model")
    tscv = TimeSeriesSplit(n_splits=3)
    best_weight, best_score = candidates[0], -1.0
    for weight in candidates:
        scores = []
        for train_index, validation_index in tscv.split(X):
            model = xgb.XGBClassifier(
                n_estimators=220,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                scale_pos_weight=weight,
                eval_metric="aucpr",
                random_state=42,
                n_jobs=-1,
            )
            model.fit(X[train_index], y[train_index])
            probability = model.predict_proba(X[validation_index])[:, 1]
            scores.append(average_precision_score(y[validation_index], probability))
        mean_score = float(np.mean(scores))
        LOGGER.info("scale_pos_weight=%d mean validation PR-AUC=%.6f", weight, mean_score)
        if mean_score > best_score:
            best_score, best_weight = mean_score, weight
    return float(best_weight), float(best_score)


def choose_threshold(y: np.ndarray, probability: np.ndarray) -> Tuple[float, str]:
    """Choose the training-only threshold with the strongest F1 score."""
    precision, recall, thresholds = precision_recall_curve(y, probability)
    if len(thresholds) == 0:
        return 0.5, "No scored threshold was available; defaulted to 0.5."
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], np.finfo(float).eps
    )
    index = int(np.argmax(f1))
    threshold = float(thresholds[index])
    reason = (
        f"Selected threshold {threshold:.4f} as the training-only threshold maximizing "
        f"F1 (approximately {f1[index]:.4f})."
    )
    return threshold, reason


def main() -> None:
    """Train baseline and improved models and persist artifacts."""
    train, test, metadata = load_features()
    clean_path = ROOT / "data" / "clean_transactions.csv"
    if not clean_path.exists():
        raise FileNotFoundError(f"train.py requires cleaned data: {clean_path}")
    cleaned = pd.read_csv(clean_path)
    LOGGER.info("Exact cleaned row count received: %d", len(cleaned))
    LOGGER.info("Cleaned schema: %s", list(cleaned.columns))

    names = metadata["feature_names"]
    X_train = train[names].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(dtype=float)
    y_train = train["is_fraud"].to_numpy(dtype=int)
    X_test = test[names].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(dtype=float)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    baseline = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
        solver="liblinear",
    )
    baseline.fit(X_train_scaled, y_train)

    weight, cv_score = tune_scale_pos_weight(X_train_scaled, y_train)
    improved = xgb.XGBClassifier(
        n_estimators=220,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=weight,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    )
    improved.fit(X_train_scaled, y_train)

    train_probability = improved.predict_proba(X_train_scaled)[:, 1]
    threshold, threshold_reason = choose_threshold(y_train, train_probability)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    with (ARTIFACT_DIR / "model.pkl").open("wb") as handle:
        pickle.dump(improved, handle)
    with (ARTIFACT_DIR / "scaler.pkl").open("wb") as handle:
        pickle.dump(scaler, handle)
    with (ARTIFACT_DIR / "baseline.pkl").open("wb") as handle:
        pickle.dump(baseline, handle)
    with (ARTIFACT_DIR / "encoders.pkl").open("wb") as handle:
        pickle.dump(metadata["encoders"], handle)

    threshold_config = {
        "recommended_threshold": threshold,
        "reason": threshold_reason,
        "model_type": "XGBClassifier",
        "scale_pos_weight": weight,
        "training_cv_pr_auc": cv_score,
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    (ARTIFACT_DIR / "threshold_config.json").write_text(
        json.dumps(threshold_config, indent=2), encoding="utf-8"
    )
    LOGGER.info("Saved improved model; threshold=%.4f; scale_pos_weight=%s", threshold, weight)


if __name__ == "__main__":
    main()
