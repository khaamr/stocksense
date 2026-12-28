from datetime import datetime
import os

from airflow import DAG
from airflow.operators.bash import BashOperator

project = os.environ.get("STOCKSENSE_ROOT", "/opt/stocksense")
engine = os.environ.get("STOCKSENSE_FEATURE_ENGINE", "sqlite")
if engine not in ("sqlite", "spark"):
    raise ValueError("STOCKSENSE_FEATURE_ENGINE must be sqlite or spark")
feature_command = (
    "python -m stocksense.pipeline features" if engine == "sqlite" else
    "python -m stocksense.spark_features --input artifacts/sample.parquet "
    "--output artifacts/spark_features_{{ ts_nodash }} --verify "
    "--export-local artifacts/features.parquet --receipt artifacts/spark_receipt.json"
)

with DAG(
    dag_id="stocksense_backtest",
    start_date=datetime(2026, 12, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["retail", "forecasting"],
) as dag:
    prepare = BashOperator(task_id="download_and_sample", cwd=project,
                           bash_command="python -m stocksense.pipeline prepare")
    features = BashOperator(task_id="build_features", cwd=project, bash_command=feature_command)
    train = BashOperator(task_id="train_evaluate_monitor", cwd=project,
                         bash_command="OMP_NUM_THREADS=4 python -m stocksense.pipeline train")
    hypotheses = BashOperator(task_id="test_hypotheses", cwd=project,
                              bash_command="OMP_NUM_THREADS=4 python -m stocksense.hypotheses")
    render = BashOperator(task_id="render_figures", cwd=project,
                          bash_command="python -m stocksense.visualize")
    prepare >> features >> train >> hypotheses >> render
