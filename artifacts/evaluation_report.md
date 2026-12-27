# Fraud Model Evaluation Report

- Primary metric (PR-AUC): **0.0162**
- Secondary metric (ROC-AUC): **0.6152**
- Test rows: 1000; fraud rows: 12
- Recommended threshold: **0.9950**
- Precision: 0.0000
- Recall: 0.0000
- F1: 0.0000
- Confusion matrix: [[988, 0], [12, 0]]

## Precision-Recall Tradeoff

| Threshold | Precision | Recall | F1 |
|---|---:|---:|---:|
| 0.1 | 0.0000 | 0.0000 | 0.0000 |
| 0.3 | 0.0000 | 0.0000 | 0.0000 |
| 0.5 | 0.0000 | 0.0000 | 0.0000 |
| 0.7 | 0.0000 | 0.0000 | 0.0000 |
| 0.9 | 0.0000 | 0.0000 | 0.0000 |

## Top-K Alert Analysis

| Top K | Alerts | Frauds caught | Precision |
|---|---:|---:|---:|
| 1% | 10 | 0 | 0.0000 |
| 5% | 50 | 2 | 0.0400 |
| 10% | 100 | 4 | 0.0400 |

## Cost-Benefit

| Threshold | Prevented loss | Review cost | Net benefit |
|---|---:|---:|---:|
| 0.1 | 0.00 | 0.00 | 0.00 |
| 0.3 | 0.00 | 0.00 | 0.00 |
| 0.5 | 0.00 | 0.00 | 0.00 |
| 0.7 | 0.00 | 0.00 | 0.00 |
| 0.9 | 0.00 | 0.00 | 0.00 |

Recommended threshold **0.9950** because it maximizes training-only F1 rather than optimistic test-set tuning.