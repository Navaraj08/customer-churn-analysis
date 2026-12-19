# Customer Churn & Revenue-at-Risk Analysis

**End-to-end Business Analytics pipeline combining Python predictive modeling with Power BI–ready retention outputs.**

---

## Business Problem

Acquiring a new customer is typically far more expensive than retaining an existing one. Leadership needs a repeatable way to:

1. Identify **which customers are most likely to churn** and the key drivers behind churn.
2. Quantify **annualized Revenue-at-Risk** by segment and contract type.
3. Export a clean, scored table for an interactive **Power BI Retention Dashboard** so account and marketing teams can prioritize outreach.

---

## Solution Overview

```
Raw / Sample CSV  -->  src/churn_analysis.py  -->  outputs/at_risk_customers.csv  -->  Power BI Dashboard
(Customer features)    (EDA + LogReg / RF)         outputs/model_summary.md            (Executive KPI view)
```

- **Baseline & Tree Models:** Compares `Logistic Regression` (interpretable drivers) and `Random Forest` (non-linear interactions) using a stratified train/test split.
- **Business Metric Focus:** Scores customers with churn probability and computes:
  - `expected_annual_revenue_at_risk = churn_probability × monthly_charges × 12`
  - Risk tiers (`High`, `Medium`, `Low`) for targeted retention campaigns.

---

## Repository Structure

```text
customer-churn-analysis/
├── data/
│   └── README.md                # Dataset setup & expected schema
├── outputs/                     # Generated Power BI inputs & model summary
├── src/
│   ├── generate_sample_data.py  # Reproducible synthetic dataset for testing
│   └── churn_analysis.py        # EDA, modeling, evaluation & scoring pipeline
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate a synthetic sample dataset (or place a real CSV in data/)
python src/generate_sample_data.py

# 3. Run the churn modeling & Revenue-at-Risk scoring pipeline
python src/churn_analysis.py
```

Outputs generated in `outputs/`:
- `at_risk_customers.csv` — Customer-level churn probability, risk tier, and expected annual Revenue-at-Risk (ready to load into **Power BI / Tableau / Excel**).
- `model_summary.md` — Model comparison metrics (`ROC-AUC`, `Precision`, `Recall`, `F1`) and top churn drivers.

---

## Next Steps (Roadmap)

- [ ] Load a real public dataset (e.g., IBM Telco Customer Churn) into `data/`
- [ ] Build & attach screenshots of the **Power BI Retention Dashboard**
- [ ] Add executive **Retention Strategy Recommendations** with estimated ROI
- [ ] Explore threshold tuning based on retention offer cost vs. customer LTV

---

<sub>Author: [Navaraj Sarma](https://github.com/Navaraj08) · MBA Candidate, Business Analytics</sub>
