"""Repartition only the columns needed for one completed month of shopper history."""

from common import DAY, START, Path, save
import os, sys

os.environ.setdefault("POLARS_MAX_THREADS", "3")
import polars as pl
import pyarrow.csv as csv
import pyarrow as pa
import pyarrow.parquet as pq

BASE = Path("data/history")
SOURCES = {
    "nov": (START - 31 * DAY, START),
    "dec": (START, START + 30 * DAY),
    "jan": (START + 30 * DAY, START + 61 * DAY),
}
COLUMNS = ["user_id", "product_id", "category_id", "event_type", "t", "seq"]


def chunks(month):
    if month == "nov":
        source = Path.home() / "Downloads/archive 2/2019-Oct.csv"
        stream = csv.open_csv(
            str(source),
            read_options=csv.ReadOptions(block_size=32 * 1024**2),
            convert_options=csv.ConvertOptions(
                column_types={"event_time": pa.string(), "price": pa.float64()},
                include_columns=COLUMNS[:4] + ["event_time", "price"],
            ),
        )
        n = 0
        for batch in stream:
            d = (
                pl.from_arrow(batch)
                .with_row_index("seq", offset=n)
                .with_columns(
                    pl.col("event_time")
                    .str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S UTC")
                    .dt.epoch("s")
                    .cast(pl.Int32)
                    .alias("t")
                )
            )
            n += len(d)
            assert d["price"].is_finite().all() and d["price"].min() >= 0
            yield d.select(COLUMNS)
    else:
        for k in range(64):
            f = (
                f"data/processed/nov/bucket={k}/*.parquet"
                if month == "dec"
                else f"data/dec/replay/data/processed/dec/raw{k}.parquet"
            )
            yield pl.read_parquet(f, columns=COLUMNS)


def build(month):
    root = BASE / month
    root.mkdir(exist_ok=True, parents=True)
    if (root / "prior.json").exists():
        return
    first, last = SOURCES[month]
    writers = {}
    n = 0
    for d in chunks(month):
        assert d["t"].min() >= first and d["t"].max() < last
        assert d["user_id"].min() > 0 and d["product_id"].min() > 0
        assert sum(d.null_count().row(0)) == 0
        n += len(d)
        user = pl.col("user_id")
        bucket = (user if month == "nov" else user.hash(seed=341)) % 64
        d = d.select(
            user.alias("u"),
            pl.col("product_id").alias("p"),
            pl.col("category_id").alias("c"),
            pl.col("event_type")
            .replace_strict({"view": 0, "cart": 1, "purchase": 2}, return_dtype=pl.Int8)
            .alias("a"),
            (pl.col("t") - last).cast(pl.Int32).alias("t"),
            pl.col("seq").cast(pl.Int64),
            bucket.alias("bucket"),
        )
        for (i,), part in d.partition_by(
            "bucket", as_dict=True, include_key=False
        ).items():
            tab = part.to_arrow()
            if i not in writers:
                writers[i] = pq.ParquetWriter(
                    root / f"prior{i}.parquet",
                    tab.schema,
                    compression="zstd",
                    use_dictionary=["a", "p", "c", "u"],
                )
            writers[i].write_table(tab)
    for w in writers.values():
        w.close()
    assert len(writers) == 64
    save(root / "prior.json", dict(rows=n, start=first, exclusive_end=last))
    print(month, n)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        build(m)
