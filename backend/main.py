"""FastAPI service for leakage-safe online fraud prediction."""
from __future__ import annotations

import csv
import io
import json
import logging
import pickle
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .schemas import BatchResult, ExplainResponse, Factor, PredictionResponse, TransactionInput

try:
    import shap
except ImportError:
    shap = None

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger("fraud_api")


def required_artifact(name: str) -> Path:
    path = ARTIFACT_DIR / name
    if not path.exists():
        raise RuntimeError(f"Required model artifact is missing: {path}")
    return path


MODEL_PATH = required_artifact("model.pkl")
SCALER_PATH = required_artifact("scaler.pkl")
ENCODERS_PATH = required_artifact("encoders.pkl")
METADATA_PATH = required_artifact("feature_metadata.json")
THRESHOLD_PATH = required_artifact("threshold_config.json")

with MODEL_PATH.open("rb") as handle:
    model = pickle.load(handle)
with SCALER_PATH.open("rb") as handle:
    scaler = pickle.load(handle)
with ENCODERS_PATH.open("rb") as handle:
    encoders = pickle.load(handle)

metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
threshold_config = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
FEATURE_NAMES: List[str] = metadata["feature_names"]

app = FastAPI(title="Online Fraud Detection API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging(request: Request, call_next):
    request_id = str(uuid.uuid4())
    LOGGER.info("request_id=%s method=%s path=%s", request_id, request.method, request.url.path)
    response = await call_next(request)
    LOGGER.info("request_id=%s status=%d", request_id, response.status_code)
    response.headers["X-Request-ID"] = request_id
    return response


def target_encoding_value(column: str, value: str) -> float:
    state = encoders.get(column)
    if not isinstance(state, dict) or state.get("type") != "target_encoding":
        return 0.0
    mapping = state.get("mapping", {})
    return float(mapping.get(str(value), state.get("global_mean", 0.0)))


def build_feature_row(payload: TransactionInput) -> np.ndarray:
    timestamp = pd.to_datetime(payload.timestamp, utc=True, errors="coerce") if payload.timestamp else pd.Timestamp.now(tz="UTC")
    if pd.isna(timestamp):
        timestamp = pd.Timestamp.now(tz="UTC")
    hour = int(timestamp.hour)
    day_of_week = int(timestamp.dayofweek)
    values: Dict[str, float] = {
        "hour": float(hour),
        "day_of_week": float(day_of_week),
        "is_weekend": float(day_of_week >= 5),
        "is_night": float(hour <= 5),
        "log_amount": float(np.log1p(max(payload.amount, 0))),
        "amount_zscore_within_customer": 0.0,
        "transaction_count_last_24h": 0.0,
        "transaction_count_last_7d": 0.0,
        "avg_amount_last_7d": float(payload.amount),
        "amount_to_avg_ratio": 1.0,
        "balance_delta_orig": float((payload.new_balance or 0) - (payload.old_balance or 0)),
        "balance_delta_dest": 0.0,
        "balance_cleared_flag": float(bool(payload.old_balance) and payload.new_balance == 0),
    }

    for column, value in (
        ("payment_channel", payload.payment_channel),
        ("device_type", payload.device_type),
        ("ip_country", payload.ip_country),
    ):
        state = encoders.get(column)
        if isinstance(state, dict) and state.get("type") == "one_hot":
            for column_name in state["columns"]:
                prefix = f"{column}_"
                suffix = column_name[len(prefix):] if column_name.startswith(prefix) else ""
                values[column_name] = float(suffix == str(value))
        elif isinstance(state, dict) and state.get("type") == "target_encoding":
            values[f"{column}_target_encoded"] = target_encoding_value(column, str(value))

    values["customer_id_target_encoded"] = target_encoding_value("customer_id", payload.customer_id)
    values["merchant_id_target_encoded"] = target_encoding_value("merchant_id", payload.merchant_id)
    row = np.asarray([[values.get(name, 0.0) for name in FEATURE_NAMES]], dtype=float)
    row = np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0)
    return row


def probability_and_factors(payload: TransactionInput) -> tuple[float, List[Factor]]:
    row = build_feature_row(payload)
    scaled = scaler.transform(row)
    probability = float(model.predict_proba(scaled)[0, 1])

    contributions: Dict[str, float] = {}
    if shap is not None:
        try:
            explainer = shap.TreeExplainer(model)
            raw = explainer.shap_values(scaled)
            if isinstance(raw, list):
                raw = raw[1]
            values = np.asarray(raw)
            for name, contribution in zip(FEATURE_NAMES, values[0]):
                contributions[name] = float(contribution)
        except Exception:
            LOGGER.exception("SHAP contribution calculation failed; using model fallback")
    if not contributions:
        gain = getattr(model, "feature_importances_", np.ones(len(FEATURE_NAMES)))
        contributions = {name: float(gain[index]) for index, name in enumerate(FEATURE_NAMES)}

    top_names = sorted(contributions, key=lambda name: abs(contributions[name]), reverse=True)[:3]
    factors = []
    for name in top_names:
        contribution = contributions[name]
        direction = "increases" if contribution > 0 else "decreases"
        factors.append(Factor(
            name=name,
            contribution=contribution,
            explanation=f"{name.replace('_', ' ')} {direction} the estimated fraud risk.",
        ))
    return probability, factors


def risk_tier(probability: float, threshold: float) -> str:
    if probability >= max(threshold, 0.7):
        return "High"
    if probability >= threshold:
        return "Medium"
    return "Low"


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: TransactionInput) -> PredictionResponse:
    probability, factors = probability_and_factors(payload)
    threshold = float(threshold_config["recommended_threshold"])
    return PredictionResponse(
        fraud_probability=probability,
        risk_tier=risk_tier(probability, threshold),
        threshold_used=threshold,
        top_features=factors,
    )


@app.post("/explain", response_model=ExplainResponse)
def explain(payload: TransactionInput) -> ExplainResponse:
    probability, factors = probability_and_factors(payload)
    return ExplainResponse(fraud_probability=probability, top_features=factors)


@app.post("/predict/batch")
async def predict_batch(file: UploadFile = File(...)) -> JSONResponse:
    content = (await file.read()).decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(content))
    if not reader.fieldnames:
        raise HTTPException(status_code=400, detail="CSV file is missing headers")

    results: List[Dict[str, object]] = []
    invalid_rows: List[Dict[str, object]] = []
    for index, row in enumerate(reader, start=2):
        try:
            payload = TransactionInput(
                timestamp=row.get("timestamp") or row.get("step"),
                amount=float(row.get("amount", 0)),
                customer_id=row.get("customer_id") or row.get("nameOrig") or "unknown",
                merchant_id=row.get("merchant_id") or row.get("nameDest") or "unknown",
                payment_channel=row.get("payment_channel") or row.get("channel") or "unknown",
                device_type=row.get("device_type", "unknown"),
                ip_country=row.get("ip_country", "unknown"),
                old_balance=float(row["old_balance"]) if row.get("old_balance") not in (None, "") else (
                    float(row["oldbalanceOrg"]) if row.get("oldbalanceOrg") not in (None, "") else None
                ),
                new_balance=float(row["new_balance"]) if row.get("new_balance") not in (None, "") else (
                    float(row["newbalanceOrg"]) if row.get("newbalanceOrg") not in (None, "") else None
                ),
            )
            probability, _ = probability_and_factors(payload)
            threshold = float(threshold_config["recommended_threshold"])
            results.append(BatchResult(
                row=index,
                fraud_probability=probability,
                risk_tier=risk_tier(probability, threshold),
                threshold_used=threshold,
            ).model_dump())
        except Exception as exc:
            invalid_rows.append({"row": index, "error": "Invalid transaction data"})
    return JSONResponse({
        "results": results,
        "invalid_rows": invalid_rows,
        "summary": {"valid": len(results), "invalid": len(invalid_rows)},
    })


@app.get("/health")
def health() -> Dict[str, object]:
    return {
        "status": "ok",
        "model_version": "1.0",
        "training_date": threshold_config["trained_at"],
        "feature_count": len(FEATURE_NAMES),
    }
