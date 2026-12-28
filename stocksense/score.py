import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .data import keys


def score(models, rows, policy="raw_quantile"):
    result = rows[keys + ["dt"]].copy()
    for name in ("raw", "recovered", "raw_quantile", "quantile"):
        features, model = models[name]
        result[name] = model.predict(rows[features]).clip(min=0)
    if policy == "seasonal":
        result["order_target"] = rows.raw_lag7.fillna(rows.raw_mean28).fillna(rows.category_prior).fillna(0).clip(lower=0)
    else:
        result["order_target"] = result[policy]
    result["selected_policy"] = policy
    return result.rename(columns={"raw": "median_sales", "recovered": "median_demand",
                                  "raw_quantile": "raw_cost_quantile", "quantile": "recovered_cost_quantile"})


def main():
    parser = argparse.ArgumentParser(description="Batch inference from point-in-time features")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--date", required=True)
    parser.add_argument("--metrics", type=Path, default=Path("artifacts/metrics.json"))
    parser.add_argument("--policy", choices=["seasonal", "raw", "recovered", "raw_quantile", "quantile"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = pd.read_parquet(args.features)
    rows = rows[rows.dt == args.date]
    if rows.empty:
        raise ValueError("no point-in-time features for forecast date")
    policy = args.policy or json.loads(args.metrics.read_text())["validation_policy_selection"]["policy"]
    result = score(joblib.load(args.models), rows, policy)
    result.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
