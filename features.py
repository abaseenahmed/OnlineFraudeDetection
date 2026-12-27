"""Build chronological, leakage-safe model feature artifacts."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CLEAN_PATH = ROOT / "data" / "clean_transactions.csv"
ARTIFACT_DIR = ROOT / "artifacts"
TRAIN_PATH = ARTIFACT_DIR / "train_features.parquet"
TEST_PATH = ARTIFACT_DIR / "test_features.parquet"
METADATA_PATH = ARTIFACT_DIR / "feature_metadata.json"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger("features")


def chronological_split(data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create the first 80% / final 20% chronological split."""
    data = data.sort_values("timestamp", kind="stable").reset_index(drop=True)
    split_at = int(len(data) * 0.8)
    split_at = max(1, min(split_at, len(data) - 1))
    return data.iloc[:split_at].copy(), data.iloc[split_at:].copy()


def rolling_features(group: pd.DataFrame) -> pd.DataFrame:
    """Compute past-only rolling features, always shifting before rolling."""
    group = group.sort_values("timestamp").copy()
    group = group.set_index("timestamp")
    past_amount = group["amount"].shift(1)
    past_count_24 = past_amount.rolling("24h", min_periods=1).count()
    past_count_7d = past_amount.rolling("168h", min_periods=1).count()
    past_avg_7d = past_amount.rolling("168h", min_periods=1).mean()
    group["transaction_count_last_24h"] = past_count_24.fillna(0)
    group["transaction_count_last_7d"] = past_count_7d.fillna(0)
    group["avg_amount_last_7d"] = past_avg_7d.fillna(group["amount"].median())
    group["amount_to_avg_ratio"] = group["amount"] / group["avg_amount_last_7d"].clip(lower=1.0)
    group = group.reset_index()
    return group


def smoothed_target_encode(
    train: pd.DataFrame,
    test: pd.DataFrame,
    column: str,
    target: str,
) -> Tuple[pd.Series, pd.Series, Dict[str, float]]:
    """Fit smoothed target encoding on training rows only."""
    global_mean = float(train[target].mean())
    counts = train.groupby(column)[target].agg(["count", "mean"])
    smoothing = 20.0
    counts["encoded"] = (
        (counts["count"] * counts["mean"] + smoothing * global_mean)
        / (counts["count"] + smoothing)
    )
    mapping = counts["encoded"].to_dict()
    train_encoded = train[column].map(mapping).fillna(global_mean)
    test_encoded = test[column].map(mapping).fillna(global_mean)
    return train_encoded, test_encoded, {"global_mean": global_mean, "mapping": mapping}


def build_features() -> Dict[str, object]:
    """Read cleaned data and write train/test feature artifacts."""
    if not CLEAN_PATH.exists():
        raise FileNotFoundError(f"Cleaned dataset missing: {CLEAN_PATH}")
    data = pd.read_csv(CLEAN_PATH)
    required = {"timestamp", "amount", "customer_id", "merchant_id", "payment_channel", "is_fraud"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Cleaned dataset missing required columns: {sorted(missing)}")

    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="raise")
    train_raw, test_raw = chronological_split(data)
    assert train_raw["timestamp"].max() <= test_raw["timestamp"].min(), "Split is not chronological"

    def engineer(raw: pd.DataFrame, customer_stats: pd.DataFrame | None = None) -> pd.DataFrame:
        out = raw.copy()
        out["hour"] = out["timestamp"].dt.hour
        out["day_of_week"] = out["timestamp"].dt.dayofweek
        out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
        out["is_night"] = (out["hour"] <= 5).astype(int)
        out["log_amount"] = np.log1p(out["amount"].clip(lower=0))

        if customer_stats is None:
            stats = out.groupby("customer_id")["amount"].agg(["mean", "std"]).rename(
                columns={"mean": "customer_mean", "std": "customer_std"}
            )
            out = out.merge(stats, left_on="customer_id", right_index=True, how="left")
        else:
            out = out.merge(customer_stats, left_on="customer_id", right_index=True, how="left")
        out["customer_std"] = out["customer_std"].fillna(0).replace(0, 1.0)
        out["customer_mean"] = out["customer_mean"].fillna(out["amount"].median())
        out["amount_zscore_within_customer"] = (
            (out["amount"] - out["customer_mean"]) / out["customer_std"]
        )

        if "old_balance" in out and "new_balance" in out:
            out["balance_delta_orig"] = out["new_balance"] - out["old_balance"]
            out["balance_delta_dest"] = 0.0
            out["balance_cleared_flag"] = (
                (out["old_balance"] > 0) & (out["new_balance"] == 0)
            ).astype(int)

        out = pd.concat(
            [rolling_features(part) for _, part in out.groupby("customer_id", sort=False)],
            ignore_index=True,
        )
        return out

    train_features = engineer(train_raw)
    customer_stats = train_features.groupby("customer_id").agg(
        customer_mean=("amount", "mean"),
        customer_std=("amount", "std"),
    )
    test_features = engineer(test_raw, customer_stats)

    encoders: Dict[str, object] = {}
    feature_names = [
        "hour", "day_of_week", "is_weekend", "is_night", "log_amount",
        "amount_zscore_within_customer", "transaction_count_last_24h",
        "transaction_count_last_7d", "avg_amount_last_7d", "amount_to_avg_ratio",
    ]
    if "old_balance" in train_raw:
        feature_names += ["balance_delta_orig", "balance_delta_dest", "balance_cleared_flag"]

    categorical = ["payment_channel", "device_type", "ip_country"]
    categorical = [column for column in categorical if column in train_features.columns]
    for column in categorical:
        if train_features[column].nunique(dropna=False) <= 20:
            train_dummies = pd.get_dummies(train_features[column].astype(str), prefix=column, dtype=int)
            test_dummies = pd.get_dummies(test_features[column].astype(str), prefix=column, dtype=int)
            test_dummies = test_dummies.reindex(columns=train_dummies.columns, fill_value=0)
            train_features = pd.concat([train_features, train_dummies], axis=1)
            test_features = pd.concat([test_features, test_dummies], axis=1)
            feature_names += list(train_dummies.columns)
            encoders[column] = {"type": "one_hot", "columns": list(train_dummies.columns)}
        else:
            train_enc, test_enc, state = smoothed_target_encode(
                train_features, test_features, column, "is_fraud"
            )
            train_features[f"{column}_target_encoded"] = train_enc
            test_features[f"{column}_target_encoded"] = test_enc
            feature_names.append(f"{column}_target_encoded")
            encoders[column] = {"type": "target_encoding", **state}

    # Customer and merchant identifiers are high-cardinality PII; use train-only smoothed encoding.
    for column in ("customer_id", "merchant_id"):
        if column in train_features:
            train_enc, test_enc, state = smoothed_target_encode(
                train_features, test_features, column, "is_fraud"
            )
            train_features[f"{column}_target_encoded"] = train_enc
            test_features[f"{column}_target_encoded"] = test_enc
            feature_names.append(f"{column}_target_encoded")
            encoders[column] = {"type": "target_encoding", **state}

    train_features["timestamp"] = train_features["timestamp"]
    test_features["timestamp"] = test_features["timestamp"]
    train_features["is_fraud"] = train_features["is_fraud"]
    test_features["is_fraud"] = test_features["is_fraud"]

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    train_features[["timestamp", "is_fraud", *feature_names]].to_parquet(TRAIN_PATH, index=False)
    test_features[["timestamp", "is_fraud", *feature_names]].to_parquet(TEST_PATH, index=False)

    dtypes = {name: str(train_features[name].dtype) for name in feature_names}
    metadata = {
        "feature_names": feature_names,
        "dtypes": dtypes,
        "encoders": encoders,
        "train_rows": len(train_features),
        "test_rows": len(test_features),
        "chronological_split": True,
        "leakage_prevention": "Features use only pre-transaction fields and shift(1) rolling windows; encoders and customer statistics fit on the training split only.",
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    LOGGER.info("Wrote %d train rows and %d test rows; %d features",
                len(train_features), len(test_features), len(feature_names))
    return metadata


def main() -> None:
    build_features()


if __name__ == "__main__":
    main()
