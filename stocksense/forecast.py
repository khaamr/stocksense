import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import raw_features, recovered_features


def fit(train, config):
    quantile = config["understock_cost"] / (config["understock_cost"] + config["overstock_cost"])
    specs = {
        "raw": (raw_features, "sale_amount", "absolute_error", None),
        "recovered": (recovered_features, "recovered_demand", "absolute_error", None),
        "quantile": (recovered_features, "recovered_demand", "quantile", quantile),
        "raw_quantile": (raw_features, "sale_amount", "quantile", quantile),
    }
    models = {}
    for name, (features, target, loss, q) in specs.items():
        model = HistGradientBoostingRegressor(loss=loss, quantile=q,
                                              max_iter=config["max_iter"],
                                              max_leaf_nodes=31, learning_rate=0.08,
                                              early_stopping=False,
                                              random_state=config["seed"])
        model.fit(train[features], train[target])
        models[name] = (features, model)
    return models


def predict(models, rows):
    result = rows[["city_id", "store_id", "product_id", "third_category_id", "dt",
                   "sale_amount", "stock_hour6_22_cnt", "discount",
                   "activity_flag", "history_count"]].copy()
    baseline = rows.raw_lag7.fillna(rows.raw_mean28).fillna(rows.category_prior).fillna(0)
    result["seasonal"] = baseline.clip(lower=0)
    for name, (features, model) in models.items():
        result[name] = model.predict(rows[features]).clip(min=0)
    return result


def metrics(actual, forecast, q=0.5):
    actual, forecast = np.asarray(actual), np.asarray(forecast)
    if len(actual) == 0:
        return {"n": 0}
    error = forecast - actual
    scale = actual.sum()
    return {"n": len(actual), "mae": float(abs(error).mean()),
            "wape": float(abs(error).sum() / scale) if scale > 0 else None,
            "bias": float(error.sum() / scale) if scale > 0 else None,
            "pinball": float(np.maximum(-q * error, (1 - q) * error).mean()),
            "coverage": float((actual <= forecast).mean())}


def store_bootstrap(rows, seed, reps=1000):
    rows = rows.copy()
    rows["delta"] = abs(rows.recovered - rows.sale_amount) - abs(rows.raw - rows.sale_amount)
    grouped = rows.groupby(["city_id", "store_id"]).delta.agg(["sum", "count"])
    if len(grouped) < 2:
        return None
    values = grouped.to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(reps, len(values)))
    stats = values[draws].sum(axis=1)
    return np.quantile(stats[:, 0] / stats[:, 1], [0.025, 0.975]).tolist()


def censoring_pairs(data, features, cutoff, seed):
    keys = ["city_id", "store_id", "product_id", "dt"]
    history = data[(data.dt < cutoff) & (data.stock_hour6_22_cnt > 0)]
    holdout = data[(data.dt >= cutoff) & (data.stock_hour6_22_cnt == 0)]
    holdout = holdout.merge(features[keys + ["prior"]], on=keys, validate="one_to_one")
    if len(history) == 0 or len(holdout) == 0:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    masks = np.stack(history.hours_stock_status.to_numpy())[rng.integers(0, len(history), len(holdout))]
    masks[:, :6] = 0
    masks[:, 22:] = 0
    hourly = np.stack(holdout.hours_sale.to_numpy())
    truth = hourly.sum(axis=1)
    observed = (hourly * (1 - masks)).sum(axis=1)
    fraction = masks.sum(axis=1) / 16
    recovered = observed + fraction * holdout.prior.to_numpy()
    ratio = observed / np.maximum(1 - fraction, 0.25)
    return holdout[keys].assign(truth=truth, uncorrected=observed,
                                availability_ratio=ratio, historical_prior=recovered,
                                stockout_fraction=fraction)


def artificial_censoring(data, features, cutoff, seed):
    pairs = censoring_pairs(data, features, cutoff, seed)
    if pairs.empty:
        return {"n": 0}
    return {"n": len(pairs), **{name: metrics(pairs.truth, pairs[name])
            for name in ("uncorrected", "availability_ratio", "historical_prior")}}

