"""One pass through November, with a stable physical row order for simultaneous events."""

import os, sys, pathlib

os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
os.environ.setdefault("PYSPARK_SUBMIT_ARGS", "--driver-memory 1550m pyspark-shell")
from pyspark.sql import SparkSession, functions as f

path = pathlib.Path(sys.argv[1]).resolve()
assert path.name == "2019-Nov.csv"
spark = (
    SparkSession.builder.appName("November journeys")
    .master("local[3]")
    .config("spark.ui.enabled", "false")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.sql.adaptive.enabled", "false")
    .config("spark.sql.files.maxPartitionBytes", "67108864")
    .config("spark.sql.parquet.compression.codec", "zstd")
    .config("spark.hadoop.parquet.block.size", "16777216")
    .config("spark.driver.extraJavaOptions", "-XX:ActiveProcessorCount=4")
    .getOrCreate()
)
schema = "event_time STRING,event_type STRING,product_id LONG,category_id LONG,category_code STRING,brand STRING,price DOUBLE,user_id LONG,user_session STRING,_corrupt_record STRING"
df = (
    spark.read.schema(schema)
    .option("header", True)
    .option("mode", "PERMISSIVE")
    .csv(str(path))
)
print(df.schema, flush=True)
df = df.withColumn("seq", f.monotonically_increasing_id()).withColumn(
    "t",
    f.expr(
        "unix_seconds(try_to_timestamp(left(event_time,19),'yyyy-MM-dd HH:mm:ss'))"
    ).cast("int"),
)
df = df.withColumn(
    "corrupt",
    f.col("_corrupt_record").isNotNull() | ~f.col("event_time").endswith(" UTC"),
).drop("event_time", "_corrupt_record")
df = df.withColumn("bucket", f.pmod("user_id", f.lit(64)).cast("int"))
(
    df.repartition(96, "bucket")
    .sortWithinPartitions("bucket", "user_id", "t", "seq")
    .write.partitionBy("bucket")
    .mode("errorifexists")
    .parquet("data/processed/nov")
)
spark.stop()
