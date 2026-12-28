import argparse
from pathlib import Path

import joblib
import pandas as pd

from .data import keys


def score(models, rows):
    result = rows[keys + ["dt"]].copy()
    for name in ("recovered", "quantile"):
        features, model = models[name]
        result[name] = model.predict(rows[features]).clip(min=0)
    return result.rename(columns={"recovered": "median_demand", "quantile": "order_target"})


def main():
    parser = argparse.ArgumentParser(description="Batch inference from point-in-time features")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--date", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = pd.read_parquet(args.features)
    rows = rows[rows.dt == args.date]
    if rows.empty:
        raise ValueError("no point-in-time features for forecast date")
    result = score(joblib.load(args.models), rows)
    result.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
