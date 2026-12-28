import argparse

from pyspark.sql import SparkSession, functions as f

parser = argparse.ArgumentParser()
parser.add_argument("--train", required=True)
parser.add_argument("--eval", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()

spark = SparkSession.builder.appName("stocksense-panel").getOrCreate()
keys = ["city_id", "store_id", "product_id", "dt"]
train = spark.read.parquet(args.train).withColumn("split", f.lit("train"))
evaluation = spark.read.parquet(args.eval).withColumn("split", f.lit("eval"))
panel = train.unionByName(evaluation)
invalid = panel.filter(
    f.col("sale_amount").isNull() | (f.col("sale_amount") < 0)
    | ~f.col("stock_hour6_22_cnt").between(0, 16)
    | (f.size("hours_sale") != 24) | (f.size("hours_stock_status") != 24)
)
if invalid.limit(1).count():
    raise ValueError("invalid input rows")
if panel.groupBy(*keys).count().filter(f.col("count") > 1).limit(1).count():
    raise ValueError("duplicate panel keys")

panel = panel.withColumn("year", f.year("dt")).withColumn("month", f.month("dt"))
panel.write.mode("errorifexists").partitionBy("year", "month").parquet(args.output)
spark.stop()
