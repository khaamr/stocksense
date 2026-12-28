from pathlib import Path
import sqlite3

import pandas as pd

root = Path(__file__).resolve().parents[1]
table_columns = ["city_id", "store_id", "product_id", "third_category_id",
                 "dt", "sale_amount", "stock_hour6_22_cnt", "discount",
                 "activity_flag", "holiday_flag", "avg_temperature", "split"]


def build_features(data):
    with sqlite3.connect(":memory:") as connection:
        connection.executescript((root / "sql/schema.sql").read_text())
        data[table_columns].to_sql("sales", connection, if_exists="append", index=False)
        return pd.read_sql_query((root / "sql/features.sql").read_text(), connection)


common = ["city_id", "store_id", "product_id", "third_category_id",
          "weekday", "discount", "activity_flag", "holiday_flag",
          "category_prior", "history_count", "stockout_mean28", "temperature_mean28"]
raw_features = common + ["raw_lag7", "raw_mean28"]
recovered_features = common + ["recovered_lag7", "recovered_mean28"]
