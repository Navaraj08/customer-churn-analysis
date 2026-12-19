"""Train churn models and export Power BI-ready Revenue-at-Risk scores."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_COLS = ["tenure_months", "monthly_charges", "support_tickets_90d"]
CATEGORICAL_COLS = ["contract_type", "internet_service", "payment_method"]
TARGET_COL = "churn"
ID_COL = "customer_id"


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipe, NUMERIC_COLS),
            ("cat", categorical_pipe, CATEGORICAL_COLS),
        ]
    )


def evaluate_model(name: str, model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    return {
        "model": name,
        "roc_auc": round(roc_auc_score(y_test, probs), 4),
        "precision": round(precision_score(y_test, preds, zero_division=0), 4),
        "recall": round(recall_score(y_test, preds, zero_division=0), 4),
        "f1": round(f1_score(y_test, preds, zero_division=0), 4),
    }


def assign_risk_tier(prob: float) -> str:
    if prob >= 0.60:
        return "High"
    if prob >= 0.30:
        return "Medium"
    return "Low"


def run_pipeline(input_path: Path, output_dir: Path) -> None:
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}. Run `python src/generate_sample_data.py` first."
        )

    df = pd.read_csv(input_path)
    required = {ID_COL, TARGET_COL, *NUMERIC_COLS, *CATEGORICAL_COLS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": Pipeline(
            [
                ("prep", build_preprocessor()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=42
                    ),
                ),
            ]
        ),
    }

    results = []
    fitted = {}
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        results.append(evaluate_model(name, pipe, X_test, y_test))
        fitted[name] = pipe

    results_df = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    best_name = results_df.iloc[0]["model"]
    best_model = fitted[best_name]

    # Score full dataset for Power BI retention view (keep split flag to avoid leakage)
    scored = df.copy()
    scored["dataset_split"] = np.where(df.index.isin(X_test.index), "Test", "Train")
    scored["churn_probability"] = np.round(best_model.predict_proba(X)[:, 1], 4)
    scored["risk_tier"] = scored["churn_probability"].apply(assign_risk_tier)
    scored["annual_revenue"] = np.round(scored["monthly_charges"] * 12, 2)
    scored["expected_annual_revenue_at_risk"] = np.round(
        scored["churn_probability"] * scored["annual_revenue"], 2
    )
    scored = scored.sort_values("expected_annual_revenue_at_risk", ascending=False)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_out = output_dir / "at_risk_customers.csv"
    scored.to_csv(csv_out, index=False)

    test_scored = scored[scored["dataset_split"] == "Test"]
    high_risk_test = test_scored[test_scored["risk_tier"] == "High"]

    summary_lines = [
        "# Model Summary",
        "",
        f"- **Input file:** `{input_path.as_posix()}`",
        f"- **Rows scored:** {len(df):,} (overall churn rate: {y.mean():.1%})",
        f"- **Selected model (by ROC-AUC):** `{best_name}`",
        "",
        "## Holdout Test Metrics",
        "",
        "| Model | ROC-AUC | Precision | Recall | F1 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for _, row in results_df.iterrows():
        summary_lines.append(
            f"| {row['model']} | {row['roc_auc']:.4f} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} |"
        )

    summary_lines.extend(
        [
            "",
            "## Holdout Revenue-at-Risk Snapshot (Test Set)",
            "",
            f"- **Test customers:** {len(test_scored):,}",
            f"- **High-risk customers (`p >= 0.60`):** {len(high_risk_test):,}",
            f"- **Expected annual Revenue-at-Risk (High tier):** ${high_risk_test['expected_annual_revenue_at_risk'].sum():,.2f}",
            f"- **Total expected annual Revenue-at-Risk (all test tiers):** ${test_scored['expected_annual_revenue_at_risk'].sum():,.2f}",
            "",
            "*Note: Generated outputs use whatever input CSV is supplied. Run with a real business dataset before reporting real-world findings.*",
        ]
    )

    md_out = output_dir / "model_summary.md"
    md_out.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print(f"Best model: {best_name} (ROC-AUC={results_df.iloc[0]['roc_auc']:.4f})")
    print(f"Exported scored table to {csv_out}")
    print(f"Exported model summary to {md_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Customer churn modeling pipeline.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/sample_churn_data.csv"),
        help="Path to input CSV dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for generated outputs.",
    )
    args = parser.parse_args()
    run_pipeline(args.input, args.output_dir)


if __name__ == "__main__":
    main()
