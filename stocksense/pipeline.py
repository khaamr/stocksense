import argparse
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn

from .data import download, sample, validate
from .features import build_features
from .forecast import fit, predict, metrics, store_bootstrap, artificial_censoring
from .inventory import compile_simulator, evaluate


def prepare(config, data_dir, artifacts):
    metadata = download(data_dir)
    data = sample(data_dir, config)
    data.to_parquet(artifacts / "sample.parquet", index=False)
    (artifacts / "source.json").write_text(json.dumps(metadata, indent=2))


def feature_stage(artifacts):
    data = pd.read_parquet(artifacts / "sample.parquet")
    validate(data)
    build_features(data).to_parquet(artifacts / "features.parquet", index=False)



def select_policy(folds):
    validation = folds[:-1]
    names = list(validation[0]["inventory_proxy"])
    costs = {name: sum(f["inventory_proxy"][name]["mean_cost"] * f["clean_rows"]
                       for f in validation) / sum(f["clean_rows"] for f in validation)
             for name in names}
    return {"criterion": "row-weighted mean simulated cost on validation folds only",
            "policy": min(costs, key=costs.get), "validation_costs": costs}

def train_stage(config, artifacts):
    f = pd.read_parquet(artifacts / "features.parquet")
    data = pd.read_parquet(artifacts / "sample.parquet")
    exe = compile_simulator()
    q = config["understock_cost"] / (config["understock_cost"] + config["overstock_cost"])
    names = ["seasonal", "raw", "recovered", "raw_quantile", "quantile"]
    folds = []
    for start in config["validation_starts"] + [config["test_start"]]:
        end = (pd.Timestamp(start) + pd.Timedelta(days=config["horizon_days"])).strftime("%Y-%m-%d")
        train, test = f[f.dt < start], f[(f.dt >= start) & (f.dt < end)]
        models = fit(train, config)
        predicted = predict(models, test)
        clean = predicted[predicted.stock_hour6_22_cnt == 0]
        if clean.empty:
            raise ValueError(f"no uncensored evaluation rows for {start}")
        score = {name: metrics(clean.sale_amount, clean[name], q if "quantile" in name else .5)
                 for name in names}
        inventory = {name: evaluate(exe, clean[name], clean.sale_amount,
                                    config["understock_cost"], config["overstock_cost"])
                     for name in names}
        folds.append({"start": start, "end_exclusive": end,
                      "train_rows": len(train), "forecast_rows": len(test),
                      "clean_rows": len(clean), "forecast_metrics": score,
                      "inventory_proxy": inventory})
        if start == config["test_start"]:
            joblib.dump(models, artifacts / "models.joblib")
            predicted.to_csv(artifacts / "predictions.csv", index=False)
            slices = []
            predicted["promo"] = np.where((predicted.discount < 1) | (predicted.activity_flag == 1),
                                          "promo", "regular")
            predicted["history"] = np.where(predicted.history_count < 7, "short", "established")
            clean = predicted[predicted.stock_hour6_22_cnt == 0].copy()
            for dimension in ["promo", "history", "city_id", "third_category_id"]:
                for group, rows in clean.groupby(dimension):
                    slices.append({"dimension": dimension, "group": group,
                                   **metrics(rows.sale_amount, rows.recovered)})
            pd.DataFrame(slices).to_csv(artifacts / "monitoring.csv", index=False)
            clean["abs_error"] = abs(clean.recovered - clean.sale_amount)
            clean.sort_values("abs_error", ascending=False).head(30).to_csv(
                artifacts / "largest_errors.csv", index=False)
            interval = store_bootstrap(clean, config["seed"])
            censoring = artificial_censoring(data, f, start, config["seed"])
    result = {
        "status": "real-data backtest",
        "data": json.loads((artifacts / "source.json").read_text()),
        "config": config,
        "environments": {"python": platform.python_version(), "pandas": pd.__version__,
                         "numpy": np.__version__, "sklearn": sklearn.__version__},
        "sample": {"rows": len(data), "series": data[["city_id", "store_id", "product_id"]].drop_duplicates().shape[0],
                   "start": data.dt.min(), "end": data.dt.max(),
                   "stockout_day_share": float((data.stock_hour6_22_cnt > 0).mean())},
        "folds": folds, "validation_policy_selection": select_policy(folds),
        "test_recovered_minus_raw_mae_store_bootstrap_95": interval,
        "artificial_censoring": censoring,
        "notes": ["Forecasts are next-day forecasts with daily history updates, not a 7-day fixed-origin forecast.",
                  "Metrics and inventory simulation use operating-hours in-stock observations; normalized sales are not actual unit counts.",
                  "Artificial censoring is a controlled sensitivity test; real latent demand remains unknown.",
                  "Promo and activity flags are assumed known by the forecast cutoff."]
    }
    (artifacts / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({"sample": result["sample"], "test": folds[-1],
                      "bootstrap": interval, "recovery_test": censoring}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "features", "train", "all"])
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text())
    if args.stage in ("prepare", "all"):
        prepare(config, args.data, args.artifacts)
    if args.stage in ("features", "all"):
        feature_stage(args.artifacts)
    if args.stage in ("train", "all"):
        train_stage(config, args.artifacts)


if __name__ == "__main__":
    main()
