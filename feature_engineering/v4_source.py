"""Rebucket original events by the frozen December/January customer partitions."""

from pathlib import Path
import numpy as np
import polars as pl
import pyarrow.parquet as pq
from common import DAY, H, save

DATA = Path("data/v4_hybrid")
RUN = Path("experiments/v4_hybrid")
NOV = 1572566400
DEC = 1575158400
JAN = 1577836800
RANGES = {
    "train": (NOV + 23 * DAY, DEC + 14 * DAY),
    "valid": (DEC + 21 * DAY, DEC + 23 * DAY),
    "test": (JAN + 7 * DAY, JAN + 14 * DAY),
}
assert (
    RANGES["train"][1] + H <= RANGES["valid"][0]
    and RANGES["valid"][1] + H <= RANGES["test"][0]
)


def read_events(m, k):
    f = (
        f"data/processed/nov/bucket={k}/*.parquet"
        if m == "nov"
        else f"data/{m}/replay/data/processed/{m}/raw{k}.parquet"
    )
    d = pl.read_parquet(
        f,
        columns=[
            "user_id",
            "t",
            "seq",
            "event_type",
            "product_id",
            "category_id",
            "brand",
            "price",
            "user_session",
        ],
        hive_partitioning=False,
    )
    if m != "nov":
        assert (d["user_id"].hash(seed=341) % 64 == k).all()
    return d.select(
        pl.col("user_id").alias("u"),
        "t",
        pl.col("seq").cast(pl.Int64),
        pl.col("event_type")
        .replace_strict({"view": 0, "cart": 1, "purchase": 2}, return_dtype=pl.Int8)
        .alias("a"),
        pl.col("product_id").cast(pl.Int32).alias("p"),
        pl.col("category_id").alias("c"),
        pl.when(pl.col("brand").is_null())
        .then(0)
        .otherwise(pl.col("brand").hash(seed=71))
        .cast(pl.UInt64)
        .alias("b"),
        pl.col("price").cast(pl.Float32).alias("price"),
        pl.col("user_session").hash(seed=91).alias("sid"),
    )


def full(k, test=False):
    if test and not (RUN / "locked.json").is_file():
        raise RuntimeError("January is sealed")
    first = read_events("dec", k) if test else pl.read_parquet(DATA / f"nov{k}.parquet")
    second = read_events("jan" if test else "dec", k)
    return (
        pl.concat([first, second])
        .filter(pl.col("t") < (JAN + 21 * DAY if test else DEC + 30 * DAY))
        .sort("u", "t", "seq")
    )


def prepare():
    writers = {}
    total = 0
    DATA.mkdir(exist_ok=True, parents=True)
    for k in range(64):
        d = read_events("nov", k)
        total += len(d)
        for (j,), part in (
            d.with_columns((pl.col("u").hash(seed=341) % 64).alias("bucket"))
            .partition_by("bucket", as_dict=True, include_key=False)
            .items()
        ):
            tab = part.to_arrow()
            if j not in writers:
                writers[j] = pq.ParquetWriter(
                    DATA / f"nov{j}.parquet",
                    tab.schema,
                    compression="zstd",
                    use_dictionary=["p", "c", "b", "a"],
                )
            writers[j].write_table(tab)
        if k % 8 == 7:
            print(k, total, flush=True)
    for w in writers.values():
        w.close()
    assert total == 67501979
    save(DATA / "source.json", {"events": total, "shards": len(writers)})


if __name__ == "__main__":
    prepare()
