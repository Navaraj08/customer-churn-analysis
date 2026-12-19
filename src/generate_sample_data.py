"""Generate a reproducible synthetic subscription churn dataset for pipeline testing."""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_synthetic_churn(n_rows: int = 1500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    customer_id = [f"CUST-{i:05d}" for i in range(1, n_rows + 1)]
    tenure_months = rng.integers(1, 73, size=n_rows)
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_rows,
        p=[0.55, 0.25, 0.20],
    )
    internet_service = rng.choice(
        ["Fiber optic", "DSL", "None"],
        size=n_rows,
        p=[0.45, 0.35, 0.20],
    )
    payment_method = rng.choice(
        ["Electronic check", "Credit card", "Bank transfer", "Mailed check"],
        size=n_rows,
        p=[0.35, 0.25, 0.25, 0.15],
    )
    support_tickets_90d = rng.poisson(lam=1.2, size=n_rows)

    base_charge = np.where(
        internet_service == "Fiber optic",
        88.0,
        np.where(internet_service == "DSL", 55.0, 28.0),
    )
    monthly_charges = np.round(
        np.clip(base_charge + rng.normal(0, 12, size=n_rows), 18.0, 130.0), 2
    )

    # Log-odds model producing realistic business churn drivers
    logit = (
        -1.6
        + np.where(contract_type == "Month-to-month", 1.25, 0.0)
        + np.where(contract_type == "Two year", -1.1, 0.0)
        + np.where(internet_service == "Fiber optic", 0.45, 0.0)
        + np.where(payment_method == "Electronic check", 0.40, 0.0)
        + 0.32 * support_tickets_90d
        + 0.015 * (monthly_charges - 60.0)
        - 0.032 * tenure_months
    )
    churn_prob = 1.0 / (1.0 + np.exp(-logit))
    churn = rng.binomial(1, churn_prob)

    return pd.DataFrame(
        {
            "customer_id": customer_id,
            "tenure_months": tenure_months,
            "contract_type": contract_type,
            "internet_service": internet_service,
            "payment_method": payment_method,
            "support_tickets_90d": support_tickets_90d,
            "monthly_charges": monthly_charges,
            "churn": churn,
        }
    )


def main() -> None:
    output_path = Path("data") / "sample_churn_data.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_churn()
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df):,} synthetic rows to {output_path} (churn rate: {df['churn'].mean():.1%})")


if __name__ == "__main__":
    main()
