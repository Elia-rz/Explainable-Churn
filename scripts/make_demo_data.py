"""Generate fictional customer records without reading or fitting private data."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_customers(rows=600, seed=42):
    if rows < 120:
        raise ValueError("Use at least 120 rows for the demonstration CV workflow.")
    rng = np.random.default_rng(seed)
    engagement = rng.normal(size=rows)
    friction = rng.beta(2, 5, size=rows)
    tenure = rng.integers(30, 731, size=rows)
    frequency = np.maximum(1, rng.poisson(np.exp(3.3 + 0.45 * engagement)))
    recency = np.clip(rng.exponential(18, size=rows) * np.exp(-0.3 * engagement), 1, 120)
    failure_rate = np.clip(0.03 + 0.4 * friction - 0.03 * engagement + rng.normal(0, 0.02, rows), 0, 0.8)
    shares = rng.dirichlet([3, 2, 1, 2, 1], size=rows)
    frame = pd.DataFrame({
        "User_ID": [f"SYN{i+1:05d}" for i in range(rows)],
        "Phone_Operator": rng.choice(["Carrier_A", "Carrier_B", "Carrier_C"], rows),
        "Subscription_Lenght": tenure + rng.integers(0, 91, size=rows),
        "Tenure": tenure,
        "Num_Account": rng.integers(1, 5, size=rows),
        "Num_Transaction_Type": rng.integers(1, 6, size=rows),
        "AVG_Days_F": np.maximum(1, tenure / np.maximum(1, frequency * failure_rate)),
        "AVG_Days_S": np.maximum(1, tenure / frequency),
        "Recency_S": np.round(recency, 2),
        "Frequency_S": frequency,
        "MonetaryValue_S": np.round(frequency * rng.lognormal(4.3, 0.5, size=rows), 2),
        "Failure_rate": np.round(failure_rate, 4),
        "Card_Transfer": shares[:, 0], "BillPay": shares[:, 1],
        "GetInfo": shares[:, 2], "PhoneCharge": shares[:, 3], "Other": shares[:, 4],
    })
    # Fixed illustrative rules, not thresholds estimated from research records.
    frame["RFM_Level"] = np.select(
        [(recency <= 14) & (frequency >= 35), (recency <= 45) & (frequency >= 15)],
        ["Top", "Middle"], default="Low",
    )
    logit = -1.0 + 0.025 * recency + 2.0 * failure_rate - 0.35 * engagement
    probability = 1 / (1 + np.exp(-logit))
    frame["Churn"] = rng.binomial(1, probability).astype(int)
    if set(frame.Churn.unique()) != {0, 1}:
        raise ValueError("This seed produced one class; choose a different seed or more rows.")
    # Include a few missing values to exercise fitted imputers.
    for name in ["AVG_Days_F", "MonetaryValue_S"]:
        frame.loc[rng.random(rows) < 0.015, name] = np.nan
    frame.loc[rng.random(rows) < 0.01, "Phone_Operator"] = np.nan
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="data/demo/synthetic_customers.csv")
    args = parser.parse_args()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    generate_customers(args.rows, args.seed).to_csv(out, index=False)
    print(f"Saved {args.rows} fully synthetic records to {out}")


if __name__ == "__main__":
    main()
