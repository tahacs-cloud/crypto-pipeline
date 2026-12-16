"""Reads candles from Kafka, drops bad and duplicate rows, stores them."""
import os

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import StringType, StructField, StructType

FIELDS = ["symbol", "open_time", "open", "high", "low", "close", "volume", "trades"]
# Everything is read as text first, then cast, so "1.5" and 1.5 both work.
SCHEMA = StructType([StructField(name, StringType()) for name in FIELDS])


def clean(raw):
    """raw has a column `value` holding one JSON candle."""
    rows = raw.select(F.from_json(F.col("value").cast("string"), SCHEMA).alias("c")).select("c.*")
    rows = rows.select(
        "symbol",
        F.col("open_time").try_cast("long").alias("open_time"),
        *[F.col(n).try_cast("double").alias(n) for n in ["open", "high", "low", "close", "volume"]],
        F.col("trades").try_cast("long").alias("trades"),
    )
    return rows.dropna().filter(
        (F.col("close") > 0) & (F.col("low") > 0) & (F.col("high") >= F.col("low")) & (F.col("volume") >= 0)
    )


def save(batch, batch_id):
    batch = batch.dropDuplicates(["symbol", "open_time"]).persist()
    batch.write.jdbc(
        "jdbc:postgresql://db:5432/crypto",
        "candles_raw",
        mode="append",
        properties={"user": "crypto", "password": os.environ["DB_PASSWORD"], "driver": "org.postgresql.Driver"},
    )
    batch.write.mode("append").parquet("/data/lake/candles")
    batch.unpersist()


def main():
    spark = SparkSession.builder.appName("candles").config("spark.sql.shuffle.partitions", "2").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", "kafka:9092")
        .option("subscribe", "candles")
        .option("startingOffsets", "earliest")
        .option("failOnDataLoss", "false")
        .load()
    )
    query = (
        clean(raw)
        .writeStream.foreachBatch(save)
        .option("checkpointLocation", "/data/checkpoints/candles")
        .trigger(processingTime="2 seconds")
        .start()
    )
    query.awaitTermination()


if __name__ == "__main__":
    main()
