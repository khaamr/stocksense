# Technical specification

## Problem

A retail replenishment team observes sales, not unconstrained demand. On stockout
days, sales are a lower bound on demand. Produce daily estimates of latent demand,
next-day forecasts and a replenishment target at city-store-product granularity.

## Scope

- Dataset: Dingdong FreshRetailNet-LT v1.0, released 2026-02-02, CC BY 4.0.
- Input: daily normalized sales, 24-hour sales and stock flags, product/store
  hierarchy, promotions, holidays and past weather.
- Output: next-day median and cost-sensitive quantile forecasts; monitoring
  by category, city, promotions and history length; simulated replenishment cost.
- Default experiment: 400 deterministic sampled series from the official eval
  cohort; January–July 2025 observations; two rolling validation weeks and the
  official July 14–20 evaluation week. Sampling the eval cohort biases toward
  existing products; it does not demonstrate true cold-start generalization.

## Method

1. Download public parquet files; calculate SHA-256 checksums; validate uniqueness,
   nonnegative sales, date separation, hourly array length and stockout counts.
2. Build SQLite feature mart with constraints and two supporting indexes. The
   composite primary key covers SKU-location history; the category/date index
   supports category aggregation and the date index supports temporal scans.
3. For each day with stockout fraction a, estimate demand as observed sales +
   a × mean uncensored sales over the preceding 28 days. Back off to category
   history if local history is absent. This is a simple, testable heuristic,
   not identification of true latent demand. Assume expected demand is uniform
   across operating hours for the missing amount.
4. Predict one day ahead with calendar variables, planned promo, historical
   availability, historical sales and demand-recovery features. Actual data
   arrives daily; no target-day sales, stock flags or weather enter features.
   Code treats encoded IDs as numeric splits, a compact baseline rather than
   optimal categorical encoding.
5. Compare seasonal naive (lag 7), raw-sales histogram gradient boosting,
   recovered-demand histogram gradient boosting, and matched raw/recovered quantile regression.
6. Estimate recovery error by masking hours of in-stock holdout daily records
   with empirical pre-holdout stockout masks. Compare no correction, inverse
   availability and historical-prior recovery to the original hourly sales sum.
7. For asymmetric penalty c_u = 4, c_o = 1, use quantile
   q = c_u/(c_u+c_o) = 0.8. Evaluate one-period newsvendor decisions in C++17;
   normalized quantities and hypothetical costs are proxies, not actual profit.

## Evaluation and quality criteria

- Train only before each weekly test block. Forecast each day with actual
  previous-day history available; no future observation. Freeze model parameters
  within each block. This is not a fixed-origin 7-day forecast.
- On days without observed operating-hours stockouts: WAPE, MAE, signed bias,
  pinball loss and empirical quantile coverage. Compare point forecasts separately
  from cost-oriented quantile predictions.
- Report five paired store-cluster bootstrap contrasts, 10,000 replicates, with 95% marginal and 99% Bonferroni intervals. See reports/hypotheses.md.
- For decisions: fill rate, excess, shortage and mean asymmetric cost. Avoid
  claiming stockout-day latent truth or real business savings.
- Segment errors for planned promo vs regular, location, category and short
  history; inspect largest errors. Never select a model by held-out test results.
- Acceptance: executable download-to-report command, data checks, deterministic
  sampling, meaningful baselines, test isolation, C++/Python numerical parity,
  reproducible artifacts; improvement over baseline is a hypothesis, not a gate
  that can be guaranteed.

## Production-shaped architecture

Public parquet → validation → SQL features → global ML → daily forecast →
C++ policy evaluation → monitoring report.

Five-stage Airflow DAG orchestrates preparation, SQL/PySpark features, training, hypotheses and report figures. PySpark uses the same point-in-time SQL query translated to Spark SQL; parity is checked against SQLite on the local panel. Hadoop-compatible parquet ingestion and HDFS URIs are supported on a configured cluster.
Neither Spark nor Airflow is needed for the local small experiment. Notebook is
compatible with JupyterHub. Local batch artifacts stand in for deployment, not
a live service. No cluster or real warehouse data is required.

## Out of scope

Substitution/cannibalization identification requires choice/assortment or
counterfactual data unavailable here. True lead times, on-hand inventory,
supplier constraints and multi-echelon routing are absent. Production rollout,
actual A/B testing, real inventory levels and realized profit are not claimed.
A cold-start stress test and zero-shot Chronos-3 challenger are follow-up work.
