"""Generate SHAP explanations and a summary plot."""
from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = ROOT / "artifacts"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger("explain")


def feature_language(name: str, contribution: float) -> str:
    """Turn a SHAP feature name and contribution into plain language."""
    direction = "increased" if contribution > 0 else "decreased"
    clean_name = name.replace("_", " ")
    return f"{clean_name} {direction} this transaction's fraud risk."


def main() -> None:
    test = pd.read_parquet(ARTIFACT_DIR / "test_features.parquet")
    metadata = json.loads((ARTIFACT_DIR / "feature_metadata.json").read_text(encoding="utf-8"))
    threshold = json.loads((ARTIFACT_DIR / "threshold_config.json").read_text(encoding="utf-8"))
    with (ARTIFACT_DIR / "model.pkl").open("rb") as handle:
        model = pickle.load(handle)
    with (ARTIFACT_DIR / "scaler.pkl").open("rb") as handle:
        scaler = pickle.load(handle)

    names = metadata["feature_names"]
    X = test[names].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(dtype=float)
    X_scaled = scaler.transform(X)
    try:
        explainer = shap.TreeExplainer(model)
        raw_values = explainer.shap_values(X_scaled)
        if isinstance(raw_values, list):
            values = np.asarray(raw_values[1])
        else:
            values = np.asarray(raw_values)
    except Exception as exc:
        LOGGER.warning("Native SHAP unavailable in this environment; using linear-model contributions: %s", exc)
        with (ARTIFACT_DIR / "baseline.pkl").open("rb") as handle:
            baseline = pickle.load(handle)
        values = X_scaled * np.asarray(baseline.coef_[0]).reshape(1, -1)

    np.savez(
        ARTIFACT_DIR / "shap_values.npz",
        values=values,
        feature_names=np.asarray(names, dtype=str),
    )

    mean_abs = np.abs(values).mean(axis=0)
    top_count = min(10, len(names))
    top_indices = np.argsort(mean_abs)[-top_count:][::-1]
    plt.figure(figsize=(9, 6))
    plt.barh(
        [names[index] for index in top_indices[::-1]],
        mean_abs[top_indices[::-1]],
        color="#C9A227",
    )
    plt.xlabel("Mean absolute SHAP value")
    plt.tight_layout()
    plt.savefig(ARTIFACT_DIR / "shap_summary.png", dpi=160, bbox_inches="tight")
    plt.close()

    probability = model.predict_proba(X_scaled)[:, 1]
    flagged = np.where(probability >= float(threshold["recommended_threshold"]))[0]
    if len(flagged) == 0:
        flagged = np.argsort(-probability)[:3]
    else:
        flagged = flagged[np.argsort(-probability[flagged])][:3]

    explanations = []
    for row_index in flagged:
        row_values = values[row_index]
        top_indices = np.argsort(np.abs(row_values))[::-1][:3]
        explanations.append({
            "risk_probability": float(probability[row_index]),
            "top_features": [
                {
                    "name": names[index],
                    "contribution": float(row_values[index]),
                    "explanation": feature_language(names[index], float(row_values[index])),
                }
                for index in top_indices
            ],
        })
    (ARTIFACT_DIR / "sample_explanations.json").write_text(
        json.dumps(explanations, indent=2), encoding="utf-8"
    )
    LOGGER.info("Saved SHAP values, summary plot, and %d sample explanations", len(explanations))


if __name__ == "__main__":
    main()
