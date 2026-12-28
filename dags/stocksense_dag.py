from datetime import datetime
import os

from airflow import DAG
from airflow.operators.bash import BashOperator

project = os.environ.get("STOCKSENSE_ROOT", "/opt/stocksense")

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
    features = BashOperator(task_id="build_features", cwd=project,
                            bash_command="python -m stocksense.pipeline features")
    train = BashOperator(task_id="train_evaluate_monitor", cwd=project,
                         bash_command="python -m stocksense.pipeline train")
    prepare >> features >> train
