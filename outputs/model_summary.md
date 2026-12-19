# Model Summary

- **Input file:** `data/sample_churn_data.csv`
- **Rows scored:** 1,500 (overall churn rate: 24.7%)
- **Selected model (by ROC-AUC):** `Logistic Regression`

## Holdout Test Metrics

| Model | ROC-AUC | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.8546 | 0.7907 | 0.3656 | 0.5000 |
| Random Forest | 0.8382 | 0.8000 | 0.3441 | 0.4812 |

## Holdout Revenue-at-Risk Snapshot (Test Set)

- **Test customers:** 375
- **High-risk customers (`p >= 0.60`):** 23
- **Expected annual Revenue-at-Risk (High tier):** $16,885.25
- **Total expected annual Revenue-at-Risk (all test tiers):** $75,772.13

*Note: Generated outputs use whatever input CSV is supplied. Run with a real business dataset before reporting real-world findings.*
