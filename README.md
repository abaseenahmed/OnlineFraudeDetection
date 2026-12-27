# Aurum Online Fraud Intelligence

Aurum is an end-to-end, chronological online payment fraud detection system built around a 5,000-row bundled transaction dataset.

## Architecture

```text
raw CSV -> clean_data.py -> clean_transactions.csv -> features.py -> train/test parquet artifacts
 -> train.py -> model/scaler/encoder artifacts -> backend FastAPI -> React/Vite frontend
```

## Problem and data

The goal is to flag rare fraudulent transactions before reviewer action. The bundled source uses `isFraud` as the binary target and synthetic `step` hours instead of real timestamps. Column mapping is logged in `artifacts/cleaning_report.json`.

## Cleaning decisions

- Duplicate `transaction_id` rows are removed.
- Numeric missing values are median-imputed only for the cleaning stage; categorical missing values become `unknown`.
- Negative amounts are removed.
- Unparseable timestamps are removed.
- With real timestamps, future timestamps are removed. Synthetic `step` values are converted to elapsed hours and are not treated as wall-clock future timestamps.
- Balance-rule removal is disabled for the bundled synthetic source because its generated balances commonly violate accounting assumptions. Real-timestamp datasets retain future-time and parse validation.
- The cleaning stage does not derive or save model-facing medians, scaler values, or target encodings.

## Leakage prevention

- Chronological split: first 80% train, final 20% test.
- `is_fraud`, dispute, resolution, and other post-transaction fields are excluded.
- Rolling features shift by one transaction before a 24-hour or 7-day window.
- Customer statistics and target encodings are fit on the training split only.
- The test split is not used for threshold or hyperparameter selection.

## Features

Time features, log amount, within-customer amount z-score, past-only rolling transaction counts and averages, balance deltas, one-hot channel features, and training-only smoothed encodings for customer and merchant identifiers are included when available.

## Models

- Baseline: balanced logistic regression.
- Improved: XGBoost with `scale_pos_weight` tuned through three-fold `TimeSeriesSplit` on training data only.
- PR-AUC is the primary metric; ROC-AUC is reported as a secondary metric.

## Results

Generated artifacts are in `artifacts/`:

- `metrics.json`
- `evaluation_report.md`
- `threshold_config.json`
- `shap_summary.png`
- `sample_explanations.json`
- `shap_values.npz`

## Threshold

The recommended threshold is selected from training-only F1. It is not tuned on the chronological test set. The evaluation report provides precision-recall, Top-K, confusion matrix, and cost-benefit tables.

## Limitations

The bundled dataset is synthetic and is not evidence of production fraud performance. Live API requests have limited rolling history and therefore use conservative zero/default values for rolling fields. Native SHAP can be unavailable on Windows application-control policy; the explanation stage logs and persists a linear contribution fallback instead of failing.

## Run the pipeline

```powershell
cd D:\Machine_Learning_Projects\Project_02_OnlineFraudeDetection
python clean_data.py
python features.py
python train.py
python evaluate.py
python explain.py
```

Equivalent strict run:

```powershell
python clean_data.py && python features.py && python train.py && python evaluate.py && python explain.py
```

## Run the backend

```powershell
python -m pip install -r requirements.txt
python -m pip install -r backend\requirements.txt
python -m uvicorn backend.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000/docs`.

## Run the frontend

```powershell
cd frontend
npm install
npm run dev
```

Set `VITE_API_BASE_URL` to a different API origin when required.
