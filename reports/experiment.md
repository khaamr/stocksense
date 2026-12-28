# Experiment report

Run: December 28, 2026; default configuration recorded in metrics.json.

- 64,116 daily observations from 400 sampled store-product series.
- 49.35% of sampled daily rows contain at least one operating-hours stockout.
- Official holdout: July 14–20, 2025; 2,800 forecasts, 1,411 in-stock days.
- Two preceding validation blocks; test forecasts update their history daily.

## Forecast and replenishment evaluation

| Model | WAPE | MAE | Signed bias | Fill rate | Mean simulated cost |
|---|---:|---:|---:|---:|---:|
| Seasonal naive | 32.60% | 0.635 | -5.60% | 80.90% | 1.750 |
| Raw sales GBDT | 24.56% | 0.478 | -5.34% | 85.05% | 1.351 |
| Recovered demand GBDT | 25.75% | 0.501 | +12.79% | 93.52% | 0.880 |
| Recovered Q80 GBDT | 41.82% | 0.814 | +38.46% | 98.32% | 0.912 |

The raw-sales model is the best point-accuracy baseline on this holdout.
Recovered-demand MAE is higher by 0.023; the store-cluster bootstrap 95%
interval for recovered-minus-raw MAE is [-0.0014, 0.0470], so zero is not
excluded. Recovery shifts bias from underprediction to overprediction.
The Q80 model is a decision-oriented forecast, not a median estimate. Its
observed quantile coverage on the in-stock cohort is 90.36%, above the nominal
80%, indicating overcoverage.

Using assumed costs of 4 for shortage and 1 for excess, the recovered median
has 34.9% lower simulated cost than raw-sales GBDT on in-stock days.
Q80 reaches 98.32% fill rate, but has greater excess and slightly higher
cost than the recovered median. No model is universally best.

## Controlled recovery experiment

| Method | MAE | WAPE |
|---|---:|---:|
| Uncorrected masked sales | 0.649 | 33.35% |
| Inverse availability | 0.560 | 28.78% |
| Historical prior | 0.308 | 15.83% |

Empirical masks from the pre-test history were applied to actual in-stock
hourly sales. The recovery heuristic reduced MAE by 52.5% relative to
the uncorrected masked observation. This experiment provides synthetic
counterfactual censoring of real sales; it cannot establish true latent
demand on organically censored observations.

## Limitations

This is an exploratory backtest, not a live forecasting system. The unit
scale is normalized, order quantities are continuous and costs are assumed.
There is no true inventory state, lead time or multiday carryover in the
single-period simulator. Same-day promotion flags are treated as planned,
known values. In-stock-day selection may not represent high-demand stockout
days. The sampling frame contains series present in the official evaluation
week; thus it does not establish cold-start performance. Spark and Airflow
integration scripts are included but not run locally; Chronos-3 is proposed,
not benchmarked. Four automated local tests passed.
