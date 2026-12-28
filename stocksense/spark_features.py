import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession

from .features import build_features, table_columns

root = Path(__file__).resolve().parents[1]
keys = ["city_id", "store_id", "product_id", "dt"]


def spark_query():
    query = (root / "sql/features.sql").read_text()
    query = query.replace("julianday(s.dt)", "datediff(to_date(s.dt), date'1970-01-01')")
    query = query.replace("julianday(dt)", "datediff(to_date(dt), date'1970-01-01')")
    return query.replace("cast(strftime('%w', dt) as integer)", "dayofweek(to_date(dt)) - 1")


def build_spark_features(spark, input_path, output_path):
    spark.read.parquet(input_path).select(*table_columns).createOrReplaceTempView("sales")
    features = spark.sql(spark_query())
    features.write.mode("errorifexists").parquet(output_path)


def verify(input_path, output_path):
    actual = pd.read_parquet(output_path).sort_values(keys).reset_index(drop=True)
    expected = build_features(pd.read_parquet(input_path)).sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual[expected.columns], expected, check_dtype=False,
                                  check_exact=False, rtol=1e-8, atol=1e-10)
    return {"rows": len(actual), "columns": len(expected.columns), "parity": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--export-local", type=Path)
    args = parser.parse_args()
    spark = SparkSession.builder.appName("stocksense-features").getOrCreate()
    try:
        build_spark_features(spark, args.input, args.output)
        jvm = spark.sparkContext._jvm
        filesystem = jvm.org.apache.hadoop.fs.Path(args.output).getFileSystem(
            spark.sparkContext._jsc.hadoopConfiguration())
        result = {"spark_version": spark.version,
                  "hadoop_version": jvm.org.apache.hadoop.util.VersionInfo.getVersion(),
                  "filesystem": str(filesystem.getUri())}
        if args.verify:
            result.update(verify(args.input, args.output))
        if args.export_local:
            pd.read_parquet(args.output).to_parquet(args.export_local, index=False)
        if args.receipt:
            args.receipt.write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
