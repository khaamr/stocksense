# StockSense

A stockout-aware demand forecasting and replenishment prototype for retail
and marketplace operations. Independent portfolio project; no affiliation
with Ozon or access to its data.

**Research question:** can a causal-in-time stockout recovery heuristic improve
forecasting and downstream replenishment under asymmetric inventory costs?

## Results

A real-data backtest on the 2026 FreshRetailNet-LT release, 400 series,
64,116 rows, official July 14–20, 2025 test window:

| Model | WAPE | Fill rate | Simulated cost |
|---|---:|---:|---:|
| Seasonal naive | 32.60% | 80.90% | 1.750 |
| Raw-sales GBDT | 24.56% | 85.05% | 1.351 |
| Recovered-demand GBDT | 25.75% | 93.52% | 0.880 |
| Recovered Q80 GBDT | 41.82% | 98.32% | 0.912 |

Point accuracy and inventory decisions are different objectives. Recovery
reduced artificial-censoring MAE by 52.5%, but did not outperform the
raw-sales point model on the official evaluation window. Recovered median
forecasts have lower simulated shortage/excess cost under the assumed
4:1 cost ratio; true business savings are not established.

Read [experiment report](reports/experiment.md), [metrics](reports/metrics.json),
[technical specification](docs/specification.md), [research review](docs/research.md).

## Run locally

Python 3.12 and a C++17 compiler (g++) are required. First execution downloads
approximately 317 MB of public parquet data. No authentication is needed.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
OMP_NUM_THREADS=4 python -m stocksense.pipeline all
```

Intermediate datasets and model files are ignored by Git. Run individual
stages using `prepare`, `features` or `train`. Set sample size and
forecast dates in `config.json`.

```bash
python -m stocksense.score --features artifacts/features.parquet \
  --models artifacts/models.joblib --date 2025-07-14 \
  --output artifacts/order_targets.csv
```

The batch scorer consumes point-in-time features only. For a live deployment,
construct features from history available at the cutoff and a forecast-date
row with known planned covariates; never populate target-day outcomes. The
included experiment uses historical replay rather than a connected live feed.
Only load trusted model artifacts.

## Architecture

```mermaid
flowchart LR
  A[FreshRetailNet-LT parquet] --> B[Validation and deterministic sampling]
  B --> C[SQL feature mart]
  C --> D[Raw and recovered GBDT]
  D --> E[Median and quantile forecasts]
  E --> F[C++17 newsvendor simulation]
  F --> G[Metrics and monitoring]
```

- Python, pandas, NumPy, scikit-learn: data preparation, models and statistics.
- SQL (SQLite): point-in-time windows, constraints, category aggregates, indexes.
- C++17: numerical inventory-cost evaluator, verified against NumPy.
- PySpark/Hadoop: optional full-panel ingestion and partitioned parquet output.
- Airflow: optional three-stage backtest DAG.
- Jupyter: exploratory notebook compatible with JupyterHub.
- GitHub Actions: CI definition for automated tests.

Optional Spark execution, on a machine with Java and Spark installed:

```bash
pip install -r requirements-optional.txt
spark-submit spark/prepare_panel.py --train data/train.parquet \
  --eval data/eval.parquet --output data/partitioned_panel
```

HDFS URIs can replace local paths on a properly configured Hadoop cluster.
For Airflow, place the DAG in the configured DAG folder, set STOCKSENSE_ROOT
to the project directory and trigger stocksense_backtest manually.
Spark and Airflow are integration examples, not locally validated deployments.

## Data attribution

Dingdong Inc., [FreshRetailNet-LT v1.0](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT),
released February 2, 2026, CC BY 4.0. Observations are historical and
quantities normalized. Original parquet files are not redistributed.
Dataset checksum and package versions are in reports/metrics.json.
