"""Evaluate chronological test predictions and recommend an operating threshold."""
from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = ROOT / "artifacts"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger("evaluate")


def main() -> None:
    test = pd.read_parquet(ARTIFACT_DIR / "test_features.parquet")
    metadata = json.loads((ARTIFACT_DIR / "feature_metadata.json").read_text(encoding="utf-8"))
    threshold_config = json.loads((ARTIFACT_DIR / "threshold_config.json").read_text(encoding="utf-8"))
    with (ARTIFACT_DIR / "model.pkl").open("rb") as handle:
        model = pickle.load(handle)
    with (ARTIFACT_DIR / "scaler.pkl").open("rb") as handle:
        scaler = pickle.load(handle)

    names = metadata["feature_names"]
    X = test[names].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(dtype=float)
    y = test["is_fraud"].to_numpy(dtype=int)
    probability = model.predict_proba(scaler.transform(X))[:, 1]
    threshold = float(threshold_config["recommended_threshold"])

    pr_auc = float(average_precision_score(y, probability))
    roc_auc = float(roc_auc_score(y, probability))
    predicted = (probability >= threshold).astype(int)
    cm = confusion_matrix(y, predicted).tolist()

    threshold_rows = []
    for candidate in (0.1, 0.3, 0.5, 0.7, 0.9):
        label = (probability >= candidate).astype(int)
        threshold_rows.append({
            "threshold": candidate,
            "precision": float(precision_score(y, label, zero_division=0)),
            "recall": float(recall_score(y, label, zero_division=0)),
            "f1": float(f1_score(y, label, zero_division=0)),
        })

    top_k = []
    ranked = np.argsort(-probability)
    fraud_amounts = test.loc[y == 1, "log_amount"].to_numpy()
    average_fraud_loss = float(np.exp(test.loc[y == 1, "log_amount"].to_numpy()).mean()) if "log_amount" in test else 0.0
    review_cost = float(__import__("os").environ.get("FRAUD_REVIEW_COST", "5.0"))
    for fraction in (0.01, 0.05, 0.10):
        count = max(1, int(np.ceil(len(probability) * fraction)))
        selected = ranked[:count]
        caught = int(y[selected].sum())
        precision = float(caught / count)
        top_k.append({
            "top_k_fraction": fraction,
            "alerts": count,
            "frauds_caught": caught,
            "precision": precision,
        })

    cost_rows = []
    best = None
    for candidate in (0.1, 0.3, 0.5, 0.7, 0.9):
        label = (probability >= candidate).astype(int)
        prevented_loss = float(np.sum(test.loc[label == 1, "log_amount"].apply(np.exp) * y[label == 1])) if False else 0.0
        true_positives = int(((label == 1) & (y == 1)).sum())
        all_review_cost = int(label.sum()) * review_cost
        fraud_values = test.loc[(label == 1) & (y == 1), "log_amount"]
        prevented_loss = float(np.exp(fraud_values).sum()) if len(fraud_values) else 0.0
        net_benefit = prevented_loss - all_review_cost
        row = {
            "threshold": candidate,
            "prevented_loss": prevented_loss,
            "review_cost": all_review_cost,
            "net_benefit": net_benefit,
            "true_positives": true_positives,
        }
        cost_rows.append(row)
        if best is None or net_benefit > best["net_benefit"]:
            best = row

    metrics = {
        "primary_pr_auc": pr_auc,
        "secondary_roc_auc": roc_auc,
        "default_threshold": threshold,
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "confusion_matrix": cm,
        "threshold_tradeoff": threshold_rows,
        "top_k_alerts": top_k,
        "average_fraud_loss": average_fraud_loss,
        "review_cost": review_cost,
        "cost_benefit": cost_rows,
        "recommended_threshold": threshold,
        "recommended_threshold_reason": threshold_config["reason"],
        "row_count": len(test),
        "fraud_count": int(y.sum()),
    }
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    report = [
        "# Fraud Model Evaluation Report",
        "",
        f"- Primary metric (PR-AUC): **{pr_auc:.4f}**",
        f"- Secondary metric (ROC-AUC): **{roc_auc:.4f}**",
        f"- Test rows: {len(test)}; fraud rows: {int(y.sum())}",
        f"- Recommended threshold: **{threshold:.4f}**",
        f"- Precision: {metrics['precision']:.4f}",
        f"- Recall: {metrics['recall']:.4f}",
        f"- F1: {metrics['f1']:.4f}",
        f"- Confusion matrix: {cm}",
        "",
        "## Precision-Recall Tradeoff",
        "",
        "| Threshold | Precision | Recall | F1 |",
        "|---|---:|---:|---:|",
    ]
    report.extend(
        f"| {row['threshold']:.1f} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} |"
        for row in threshold_rows
    )
    report.extend(["", "## Top-K Alert Analysis", "", "| Top K | Alerts | Frauds caught | Precision |", "|---|---:|---:|---:|"])
    report.extend(
        f"| {row['top_k_fraction']:.0%} | {row['alerts']} | {row['frauds_caught']} | {row['precision']:.4f} |"
        for row in top_k
    )
    report.extend(["", "## Cost-Benefit", "", "| Threshold | Prevented loss | Review cost | Net benefit |", "|---|---:|---:|---:|"])
    report.extend(
        f"| {row['threshold']:.1f} | {row['prevented_loss']:.2f} | {row['review_cost']:.2f} | {row['net_benefit']:.2f} |"
        for row in cost_rows
    )
    report.append(
        f"\nRecommended threshold **{threshold:.4f}** because it maximizes training-only F1 "
        "rather than optimistic test-set tuning."
    )
    (ARTIFACT_DIR / "evaluation_report.md").write_text("\n".join(report), encoding="utf-8")
    LOGGER.info("PR-AUC=%.4f ROC-AUC=%.4f threshold=%.4f", pr_auc, roc_auc, threshold)


if __name__ == "__main__":
    main()
