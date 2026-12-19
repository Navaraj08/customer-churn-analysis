# Data Directory

Raw datasets are ignored by `.gitignore` so large CSV files aren't committed to version control.

## Option 1: Quick Test (Synthetic Data)
Run from the repo root:

```bash
python src/generate_sample_data.py
```

This creates `data/sample_churn_data.csv` with realistic subscription features (tenure, contract type, monthly charges, support tickets, payment method, and churn label) strictly for pipeline testing and demos.

## Option 2: Real Dataset
Place a customer churn CSV (such as the public **IBM Telco Customer Churn** dataset) in this folder and point `src/churn_analysis.py` to it with `--input data/your_file.csv`.

### Expected Columns
| Column | Type | Description |
| :--- | :--- | :--- |
| `customer_id` | string | Unique customer identifier |
| `tenure_months` | int/float | Months as an active customer |
| `monthly_charges` | float | Monthly recurring charge |
| `contract_type` | category | e.g., `Month-to-month`, `One year`, `Two year` |
| `payment_method` | category | e.g., `Electronic check`, `Credit card`, `Bank transfer` |
| `support_tickets_90d` | int | Support tickets filed in the last 90 days |
| `internet_service` | category | e.g., `Fiber optic`, `DSL`, `None` |
| `churn` | int (0/1) | Target label (`1` = churned, `0` = retained) |
