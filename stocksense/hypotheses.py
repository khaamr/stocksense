import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import raw_features
from .forecast import censoring_pairs, metrics


def cluster_interval(rows, delta, seed, reps=10000, alpha=.05):
    grouped = rows.assign(delta=np.asarray(delta)).groupby(["city_id", "store_id"]).delta.agg(["sum", "count"])
    values = grouped.to_numpy()
    if len(values) < 2:
        raise ValueError("at least two store clusters are required")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(reps, len(values)))
    stats = values[draws].sum(axis=1)
    samples = stats[:, 0] / stats[:, 1]
    return {"estimate": float(values[:, 0].sum() / values[:, 1].sum()),
            "ci95": np.quantile(samples, [.025, .975]).tolist(),
            "ci_familywise": np.quantile(samples, [alpha / 2, 1 - alpha / 2]).tolist(),
            "stores": len(values), "rows": len(rows)}


def cost(actual, prediction, under, over):
    error = np.asarray(prediction) - np.asarray(actual)
    return under * np.maximum(-error, 0) + over * np.maximum(error, 0)


def factorial_ablation(train, test, config):
    base = [name for name in raw_features if name not in ("stockout_mean28", "category_prior")]
    result = test[["city_id", "store_id", "product_id", "dt", "sale_amount"]].copy()
    labels = {"all": train, "clean": train[train.stock_hour6_22_cnt == 0]}
    for label, rows in labels.items():
        for availability in ("without", "with"):
            features = base + (["stockout_mean28"] if availability == "with" else [])
            model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=config["max_iter"],
                                                  max_leaf_nodes=31, learning_rate=.08,
                                                  early_stopping=False, random_state=config["seed"])
            model.fit(rows[features], rows.sale_amount)
            result[f"{label}_{availability}"] = model.predict(test[features]).clip(min=0)
    return result


def compare(rows, delta, baseline, hypothesis, direction, seed):
    result = cluster_interval(rows, delta, seed, alpha=.05 / 5)
    result["hypothesis"] = hypothesis
    result["direction"] = direction
    result["normalization_baseline"] = float(baseline)
    result["relative_to_baseline"] = (result["estimate"] / baseline if baseline > 0 else None)
    low, high = result["ci_familywise"]
    if direction == "negative":
        result["status"] = "supported" if high < 0 else ("opposite" if low > 0 else "inconclusive")
    else:
        result["status"] = "supported" if low > 0 or high < 0 else "inconclusive"
    return result


def run(artifacts, config):
    data = pd.read_parquet(artifacts / "sample.parquet")
    features = pd.read_parquet(artifacts / "features.parquet")
    predicted = pd.read_csv(artifacts / "predictions.csv")
    clean = predicted[predicted.stock_hour6_22_cnt == 0].copy()
    cutoff = config["test_start"]
    seed = config["seed"]
    under, over = config["understock_cost"], config["overstock_cost"]
    if clean.dt.min() != cutoff or clean.dt.max() != data.dt.max():
        raise ValueError("unexpected held-out dates")
    pairs = censoring_pairs(data, features, cutoff, seed)
    pairs["severity"] = pd.cut(pairs.stockout_fraction, [0, .25, .5, 1], labels=["1–4 hours", "5–8 hours", "9–16 hours"])
    recovery_delta = abs(pairs.historical_prior - pairs.truth) - abs(pairs.uncorrected - pairs.truth)
    mae_delta = abs(clean.recovered - clean.sale_amount) - abs(clean.raw - clean.sale_amount)
    raw_cost = cost(clean.sale_amount, clean.raw, under, over)
    recovered_cost = cost(clean.sale_amount, clean.recovered, under, over)
    raw_q_cost = cost(clean.sale_amount, clean.raw_quantile, under, over)
    recovered_q_cost = cost(clean.sale_amount, clean["quantile"], under, over)
    train = features[features.dt < cutoff]
    test = features[(features.dt >= cutoff) & (features.stock_hour6_22_cnt == 0)]
    ablation = factorial_ablation(train, test, config)
    errors = {name: abs(ablation[name] - ablation.sale_amount)
              for name in ("all_without", "all_with", "clean_without", "clean_with")}
    interaction = (errors["clean_with"] - errors["clean_without"]
                   - errors["all_with"] + errors["all_without"])
    tests = {
        "h1": compare(pairs, recovery_delta, abs(pairs.uncorrected - pairs.truth).mean(),
                      "Historical-prior recovery reduces masked reconstruction MAE", "negative", seed),
        "h2": compare(clean, mae_delta, abs(clean.raw - clean.sale_amount).mean(),
                      "Recovered median reduces next-day MAE versus raw median", "negative", seed),
        "h3": compare(clean, recovered_cost - raw_cost, raw_cost.mean(),
                      "Recovered median reduces asymmetric inventory cost versus raw median", "negative", seed),
        "h4": compare(clean, recovered_q_cost - raw_q_cost, raw_q_cost.mean(),
                      "Recovered Q80 reduces inventory cost versus raw Q80", "negative", seed),
        "h5": compare(ablation, interaction, errors["all_without"].mean(),
                      "Stockout history's MAE effect depends on training-label selection", "two-sided", seed),
    }
    recovery = []
    for name, rows in [("All stockout masks", pairs)] + list(pairs.groupby("severity", observed=True)):
        recovery.append({"cohort": str(name), "n": len(rows),
                         **{method: metrics(rows.truth, rows[method])["mae"]
                            for method in ("uncorrected", "availability_ratio", "historical_prior")}})
    sensitivity = []
    for ratio in (1, 2, 4, 8):
        sensitivity.append({"shortage_to_excess": ratio,
                            **{name: float(cost(clean.sale_amount, clean[name], ratio, 1).mean())
                               for name in ("raw", "recovered", "raw_quantile", "quantile")}})
    result = {"scope": "exploratory follow-up analysis of the already-inspected official holdout",
              "method": "paired row-weighted percentile bootstrap, clusters = city/store, 10000 replicates; 99% Bonferroni intervals across five contrasts",
              "tests": tests, "recovery_by_mask": recovery,
              "factorial": {name: {"mae": float(error.mean()), "wape": float(error.sum() / ablation.sale_amount.sum())}
                            for name, error in errors.items()},
              "cost_sensitivity_fixed_orders": sensitivity,
              "limitations": ["Synthetic masks are a controlled reconstruction test, not truth for organic stockouts.",
                              "The hypotheses were formalized after the initial holdout inspection, so inference is exploratory.",
                              "Unobserved cross-store dependence and systematic censoring are not captured by store-cluster bootstrap.",
                              "The factorial holds features fixed except stockout history and label selection; models predict observed sales, not latent demand.",
                              "Cost sensitivity changes assumed costs, not the previously generated order quantities."]}
    (artifacts / "hypotheses.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    args = parser.parse_args()
    print(json.dumps(run(args.artifacts, json.loads(args.config.read_text())), indent=2))


if __name__ == "__main__":
    main()
