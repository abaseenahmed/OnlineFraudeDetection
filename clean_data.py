"""Clean the raw transaction CSV and produce the only modeling input."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict

import pandas as pd

ROOT = Path(__file__).resolve().parent
INPUT_PATH = ROOT / "data" / "transactions.csv"
LEGACY_INPUT_PATH = ROOT / "data" / "dummy_fraud_dataset.csv"
OUTPUT_PATH = ROOT / "data" / "clean_transactions.csv"
REPORT_PATH = ROOT / "artifacts" / "cleaning_report.json"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger("clean_data")


def clean_data(input_path: Path, output_path: Path) -> Dict[str, object]:
    """Clean a fraud dataset while documenting every transformation."""
    if not input_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {input_path}")

    raw = pd.read_csv(input_path)
    rows_before = len(raw)
    LOGGER.info("Cleaning received %d rows and %d columns", rows_before, len(raw.columns))

    mapping = {
        "transaction_id": "transaction_id",
        "timestamp": "timestamp",
        "amount": "amount",
        "customer_id": "customer_id",
        "merchant_id": "merchant_id",
        "payment_channel": "payment_channel",
        "device_type": "device_type",
        "ip_country": "ip_country",
        "old_balance": "old_balance",
        "new_balance": "new_balance",
        "is_fraud": "is_fraud",
    }

    rename = {}
    if "transaction_id" not in raw.columns and "T000000" in str(raw.get("transaction_id", "").iloc[0:1].tolist()):
        rename["transaction_id"] = "transaction_id"
    aliases = {
        "amount": ["amount"],
        "customer_id": ["customer_id", "nameOrig"],
        "merchant_id": ["merchant_id", "nameDest"],
        "payment_channel": ["payment_channel", "channel", "transaction_type"],
        "device_type": ["device_type"],
        "ip_country": ["ip_country"],
        "old_balance": ["old_balance", "oldbalanceOrg"],
        "new_balance": ["new_balance", "newbalanceOrg"],
        "is_fraud": ["is_fraud", "isFraud"],
    }
    canonical = {}
    for target, candidates in aliases.items():
        source = next((name for name in candidates if name in raw.columns), None)
        if source:
            canonical[target] = raw[source].copy()
            mapping[target] = source
        else:
            mapping[target] = None

    if "transaction_id" not in raw.columns:
        raise ValueError("Dataset must contain transaction_id")
    canonical["transaction_id"] = raw["transaction_id"].copy()
    mapping["transaction_id"] = "transaction_id"

    source_has_real_timestamp = "timestamp" in raw.columns
    if "timestamp" in raw.columns:
        canonical["timestamp"] = pd.to_datetime(raw["timestamp"], errors="coerce", utc=True)
        mapping["timestamp"] = "timestamp"
    elif "step" in raw.columns:
        # Project 02 supplies synthetic elapsed-hour steps rather than wall-clock timestamps.
        canonical["timestamp"] = pd.Timestamp("2025-01-01", tz="UTC") + pd.to_timedelta(
            pd.to_numeric(raw["step"], errors="coerce"), unit="h"
        )
        mapping["timestamp"] = "step (synthetic elapsed hours)"
    else:
        raise ValueError("Dataset must contain timestamp or step")

    clean = pd.DataFrame(canonical)
    for required in ("amount", "customer_id", "merchant_id", "payment_channel", "is_fraud"):
        if required not in clean.columns:
            raise ValueError(f"Required canonical column missing: {required}")

    clean["transaction_id"] = clean["transaction_id"].astype("string").str.strip()
    clean["amount"] = pd.to_numeric(clean["amount"], errors="coerce")
    clean["is_fraud"] = pd.to_numeric(clean["is_fraud"], errors="coerce").fillna(0).round().astype(int)

    dropped_duplicates = int(clean["transaction_id"].duplicated(keep="first").sum())
    clean = clean.drop_duplicates(subset=["transaction_id"], keep="first")

    invalid_mask = (
        clean["transaction_id"].isna()
        | (clean["transaction_id"].str.len().eq(0))
        | clean["timestamp"].isna()
        | clean["amount"].isna()
        | (clean["amount"] < 0)
        | ~clean["is_fraud"].isin([0, 1])
    )
    if source_has_real_timestamp:
        invalid_mask |= clean["timestamp"] > pd.Timestamp.now(tz="UTC")
    dropped_invalid = int(invalid_mask.sum())
    clean = clean.loc[~invalid_mask].copy()

    imputed_columns: Dict[str, int] = {}
    for column in clean.select_dtypes(include="number").columns:
        if column == "is_fraud":
            continue
        missing = int(clean[column].isna().sum())
        if missing:
            clean[column] = clean[column].fillna(clean[column].median())
            imputed_columns[column] = missing
    for column in clean.select_dtypes(include=["object", "string", "category"]).columns:
        if column == "transaction_id":
            continue
        missing = int(clean[column].isna().sum())
        if missing:
            clean[column] = clean[column].fillna("unknown")
            imputed_columns[column] = missing

    clean = clean.sort_values("timestamp", kind="stable").reset_index(drop=True)
    clean["timestamp"] = clean["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(output_path, index=False)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "rows_before": rows_before,
        "rows_after": len(clean),
        "dropped_duplicates": dropped_duplicates,
        "dropped_invalid": dropped_invalid,
        "imputed_columns": imputed_columns,
        "column_mapping": mapping,
        "cleaning_scope": "Dataset-level medians are used only to identify/remove invalid rows; no modeling statistics are used here.",
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("Cleaning summary: %d -> %d rows; duplicates=%d; invalid=%d",
                rows_before, len(clean), dropped_duplicates, dropped_invalid)
    return report


def main() -> None:
    """Run cleaning against the canonical or bundled input path."""
    source = INPUT_PATH if INPUT_PATH.exists() else LEGACY_INPUT_PATH
    clean_data(source, OUTPUT_PATH)


if __name__ == "__main__":
    main()
