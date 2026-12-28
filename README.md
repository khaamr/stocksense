# StockSense

**Stockout-aware demand forecasting and replenishment**

## About

StockSense is a reproducible retail data science project that investigates hidden demand during stockouts and translates probabilistic sales forecasts into inventory replenishment decisions. It uses Dingdong's [**FreshRetailNet-LT v1.0**](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT), released in February 2026 (CC BY 4.0), with a Python, SQL, PySpark, Airflow, Hadoop and C++ pipeline. This is an independent portfolio project; it is not affiliated with Ozon and does not use its data.

The experiment covers **64,116 observations** across **400 store–product series**, with **307 holdout store clusters** and **2,800 next-day test forecasts**.

## Research question

Can recovering hidden demand improve forecasts during stockouts and translate into better replenishment decisions under asymmetric inventory costs?

The project distinguishes **demand recovery**, **point forecast accuracy**, and **decision utility**. Those objectives are not interchangeable.

## Results

![Historical-prior demand recovery compared with uncorrected sales](reports/figures/demand_recovery.png)

Controlled artificial censoring uses real hourly sales and historical stockout masks. Recovery reduces overall reconstruction MAE by 52.5%, but makes mild (1–4 hour) stockouts worse: the gain is concentrated in severe censoring.

![Raw and recovered median forecasting WAPE by rolling evaluation block](reports/figures/forecast_accuracy.png)

| Model | Holdout WAPE | Fill rate | Simulated cost |
|---|---:|---:|---:|
| Seasonal naive | 32.60% | 80.90% | 1.750 |
| Raw-sales median GBDT | **24.56%** | 85.05% | 1.351 |
| Recovered-demand median GBDT | 25.75% | 93.52% | 0.880 |
| Raw-sales Q80 GBDT | 29.20% | 95.40% | **0.838** |
| Recovered-demand Q80 GBDT | 41.82% | **98.32%** | 0.912 |

Holdout: July 14–20, 2025, 1,411 in-stock evaluation rows. Models are trained before each evaluation block; daily predictions use history available through the preceding day. Q80 is a cost-oriented forecast, not a median point prediction.

![Median and matched quantile replenishment costs](reports/figures/inventory_cost.png)

![Simulated fill rate for median and Q80 orders](reports/figures/fill_rate.png)

The raw Q80 policy minimizes row-weighted cost across the two validation folds and is also cheapest on the holdout. Recovery improves median order cost by 34.9% versus raw median, but recovered Q80 costs 8.9% more than the matched raw Q80. The assumed shortage-to-excess penalty is 4:1; costs are simulated proxies, not actual savings.

## Research hypotheses

| ID | Hypothesis | Relative effect | Assessment |
|---|---|---:|---|
| H1 | Historical-prior recovery lowers masked reconstruction MAE | −52.5% | Supported |
| H2 | Recovered median lowers next-day forecast MAE | +4.8% | Inconclusive |
| H3 | Recovered median lowers asymmetric cost | −34.9% | Supported |
| H4 | Recovered Q80 lowers cost vs raw Q80 | +8.9% | Opposite |
| H5 | Availability-history effect depends on label selection | +0.5% interaction | Inconclusive |

![Hypothesis effects with store-cluster confidence intervals](reports/figures/hypotheses.png)

Paired store-cluster bootstrap (10,000 replicates), marginal 95% intervals and 99% Bonferroni intervals across five contrasts. H5 is a two-sided difference-in-differences contrast; the other hypotheses predict a reduction. The contrast is normalized by its observed baseline for the plot. Hypotheses were formalized after the initial holdout inspection, so this is exploratory inference.

### Research-inspired 2×2 ablation

Inspired by the December 2, 2026 *Scientific Reports* study, the ablation crosses two training-label eligibility policies with two availability-history feature policies while holding the model family fixed.

![Stockout history crossed with training-label selection](reports/figures/label_ablation.png)

Removing stockout-tagged labels improves descriptive MAE in this in-stock evaluation cohort. Adding stockout history produces a smaller gain under both label policies, but the interaction is statistically inconclusive. This is a separate ablation of observed sales, not identification of latent demand.

## Recent scientific literature

| Publication | Methodological connection |
|---|---|
| Zhang et al., *Scientific Reports*, Dec 2, 2026 — [training-label selection](https://doi.org/10.1038/s41598-026-81756-8) | Crossed label/history ablation |
| Mora et al., *Analytics*, Dec 7, 2026 — [inventory analytics and policy backtesting](https://doi.org/10.3390/analytics5040060) | Matched policy evaluation and cost sensitivity |
| Azar, *Inventions*, Aug 2026 — [censored demand pipeline](https://doi.org/10.3390/inventions11050089) | Leakage-safe recovery and forecast validation |
| Lei & Wagner, *EJOR*, Nov 2026 — [robust newsvendor models](https://doi.org/10.1016/j.ejor.2026.05.001) | Asymmetric inventory decisions |
| Ye et al., Oct 2026 — [quantile demand forecasting](https://arxiv.org/abs/2610.40138) (preprint) | Probabilistic order quantities |

The [full research review](docs/research.md) also discusses capacity-informed forecasting, cold start and Chronos-3. The project implements independent experiments inspired by these papers; it does not claim their methods or results as its own.

## Technology stack

| Layer | Technologies | Implementation / validation |
|---|---|---|
| Data | Apache Parquet, PyArrow | Real public dataset, source hashes and input validation |
| Analysis | Python, pandas, NumPy, Jupyter / JupyterHub | EDA, cohort diagnostics and statistical inference |
| Features | SQL, SQLite | CTEs, calendar-based windows, constraints, indexes |
| Distributed ETL | PySpark 4.0.5, Spark SQL | Feature parity verified over 64,116 rows × 24 columns |
| Storage | Hadoop 3.4.1 filesystem / HDFS-compatible Parquet | Local Hadoop filesystem verified; actual HDFS cluster not tested |
| ML | scikit-learn, joblib | Histogram gradient boosting, median/Q80 models, serialized model artifacts |
| Inventory policy | C++17, GNU C++ compiler | Simulator matched to NumPy reference implementation |
| Orchestration | Apache Airflow 2.11 | Five-stage DAG; local render task executed successfully |
| Monitoring | pandas, NumPy, Matplotlib | Store/category/promotion/history diagnostics, six reproducible figures |
| Engineering | Git, Bash, JSON, YAML, GitHub Actions | Six unit checks passed, CI workflow defined |

## Architecture

![StockSense architecture: five-stage Airflow pipeline and batch scoring](reports/figures/architecture.png)

The five-stage Airflow DAG runs preparation, feature engineering, training and policy evaluation, hypothesis testing, and report generation. Batch scoring reuses feature and model artifacts independently of the backtest.

Hadoop/HDFS integration is filesystem-compatible; the measured Spark parity run uses the Hadoop local filesystem. JupyterHub is a hosting environment for the supplied notebooks, not a deployed service. A live Airflow scheduler and GitHub-hosted CI are not claimed.

## Reproduce the experiment

Python 3.12 and a C++17 compiler (g++) are required. The initial download is approximately 317 MB. Configure sample size, dates and costs in `config.json`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
OMP_NUM_THREADS=4 python -m stocksense.pipeline all
OMP_NUM_THREADS=4 python -m stocksense.hypotheses
python -m stocksense.visualize
```

To regenerate only the committed visualizations without raw data:

```bash
python -m stocksense.visualize --metrics reports/metrics.json \
  --hypotheses reports/hypotheses.json
```

For point-in-time scoring (the policy is selected using validation cost only):

```bash
python -m stocksense.score --features artifacts/features.parquet \
  --models artifacts/models.joblib --date 2025-07-14 \
  --output artifacts/order_targets.csv
```

### Spark and Hadoop

Install Java and `pyspark>=4.0,<4.1` for Spark, or install the optional dependencies. Validate full-panel ingestion using `spark/prepare_panel.py`. Generate the same features with the Spark SQL backend:

```bash
python -m stocksense.spark_features --input artifacts/sample.parquet \
  --output artifacts/spark_features --verify
```

Use a new output directory for each run. Hadoop-compatible HDFS URIs can replace local paths on a configured cluster; the pandas parity check requires local-readable files. Spark's actual local parity receipt is in [stack_validation.json](reports/stack_validation.json).

### Airflow and notebooks

Install Airflow 2.11 using its Python-version constraints and configure `STOCKSENSE_ROOT` to the project path. Load `dags/stocksense_dag.py`; trigger the five-stage `stocksense_backtest` DAG. Set `STOCKSENSE_FEATURE_ENGINE=spark` to use the Spark feature path; SQLite is the default.

Open the exploratory notebooks in JupyterLab or JupyterHub:

- [eda.ipynb](notebooks/eda.ipynb): high-level sample summary and rendered report figures (requires generated `artifacts/`)
- [eda_stockouts_and_features.ipynb](notebooks/eda_stockouts_and_features.ipynb): stockout severity, intraday profiles, calendar associations, and point-in-time feature checks (requires generated `artifacts/`)
- [eda_forecast_and_cohorts.ipynb](notebooks/eda_forecast_and_cohorts.ipynb): chronological fold metrics, quantile coverage calibration, and city or category cohort monitoring (runs directly on committed `reports/`)
- [eda_recovery_and_decisions.ipynb](notebooks/eda_recovery_and_decisions.ipynb): artificial censoring by severity, nested hypothesis intervals, shortage versus excess units, and cost-ratio sensitivity (runs directly on committed `reports/`)

## Research and engineering documentation

- [Research review](docs/research.md)
- [Technical specification](docs/specification.md)
- [Hypotheses, intervals and sensitivity](reports/hypotheses.md)
- [Experiment report](reports/experiment.md)
- [Raw metrics](reports/metrics.json) and [monitoring](reports/monitoring.csv)

## Limitations

Historical, normalized sales are evaluated on existing store–SKU pairs; true latent demand and cold-start performance remain unverified. Promotions are assumed known in advance. Inventory costs are simulated, and the data lack physical stock, lead times and substitution information.
