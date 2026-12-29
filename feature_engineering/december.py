"""Isolated December replay. Stream the source once, then run the same prefix builders."""

import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")
from common import *
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq
from feature_engineering import build, enrich, profiles, recency
from collections import Counter

SOURCE = "https://data.rees46.com/datasets/marketplace/2019-Dec.csv.gz"
FILE = Path("data/dec/2019-Dec.csv.gz").resolve()
ROOT = FILE.parent / "replay"
DIR = Path("data/processed/dec")
DEC = 1575158400


def partition():
    if (DIR / "source.json").exists():
        return
    DIR.mkdir(parents=True, exist_ok=True)
    stream = csv.open_csv(
        str(FILE),
        read_options=csv.ReadOptions(block_size=32 * 1024**2),
        convert_options=csv.ConvertOptions(
            strings_can_be_null=True,
            column_types={
                "event_time": pa.string(),
                "event_type": pa.string(),
                "product_id": pa.int64(),
                "category_id": pa.int64(),
                "category_code": pa.string(),
                "brand": pa.string(),
                "price": pa.float64(),
                "user_id": pa.int64(),
                "user_session": pa.string(),
            },
        ),
    )
    writers = {}
    events = Counter()
    n = kept = 0
    days = np.zeros(31, dtype=np.int64)
    for batch in stream:
        d = pl.from_arrow(batch).with_row_index("seq", offset=n)
        n += len(d)
        events.update(dict(d["event_type"].value_counts().iter_rows()))
        d = d.with_columns(
            pl.col("event_time")
            .str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S UTC")
            .dt.epoch("s")
            .cast(pl.Int32)
            .alias("t")
        ).drop("event_time", "category_code")
        assert (
            d["t"].min() >= DEC
            and d["t"].max() < DEC + 31 * DAY
            and not d["t"].null_count()
        )
        d = d.filter(
            pl.col("event_type").is_in(["cart", "purchase", "view"]),
            pl.col("price").is_finite(),
            pl.col("price") >= 0,
            pl.col("product_id") > 0,
            pl.col("user_id") > 0,
            pl.col("category_id") > 0,
        )
        days += np.bincount((d["t"].to_numpy() - DEC) // DAY, minlength=31)
        kept += len(d)
        # Keep real dates until sorting. No labels or simulated features in raw shards.
        for (k,), part in (
            d.with_columns((pl.col("user_id").hash(seed=341) % 64).alias("bucket"))
            .partition_by("bucket", as_dict=True, include_key=False)
            .items()
        ):
            table = part.to_arrow()
            if k not in writers:
                writers[k] = pq.ParquetWriter(
                    DIR / f"raw{k}.parquet", table.schema, compression="zstd"
                )
            writers[k].write_table(table)
        if n % 5000000 < len(batch):
            print(n, events)
    for writer in writers.values():
        writer.close()
    assert min(days) > 0 and len(writers) == 64
    save(
        DIR / "source.json",
        dict(url=SOURCE, raw=n, valid=kept, events=dict(events), daily=days.tolist()),
    )


def prefixes(first_weekday=6):
    # Represent time in seconds from the first of the month, just as in November.
    total = users = ties = 0
    for k in range(64):
        out = Path(f"data/features/{k:02}")
        out.mkdir(exist_ok=True, parents=True)
        folder = DIR / f"bucket={k}"
        folder.mkdir(exist_ok=True)
        d = pl.read_parquet(DIR / f"raw{k}.parquet").sort(["user_id", "t", "seq"])
        total += len(d)
        u, t, p, c, price = [
            d[col].to_numpy()
            for col in ["user_id", "t", "product_id", "category_id", "price"]
        ]
        t = t - DEC
        a = (
            d["event_type"]
            .replace_strict(
                {"view": 0, "cart": 1, "purchase": 2}, return_dtype=pl.Int32
            )
            .to_numpy()
        )
        b = np.where(
            d["brand"].is_null().to_numpy(),
            0,
            (d["brand"].hash(seed=71) % 2147483647).to_numpy(),
        )
        sess = d["user_session"].hash(seed=91).to_numpy()
        users += 1 + int((u[1:] != u[:-1]).sum())
        ties += int(((u[1:] == u[:-1]) & (t[1:] == t[:-1])).sum())
        # Existing builder reserves eight B columns. Remove them before saving A.
        x, y, _ = build.construct(
            u, t, a, p, c, b, price, sess, np.zeros((len(u), 11), "f"), first_weekday
        )
        x[:, :, build.SIM] = 0
        for j, split in enumerate(SPLITS):
            mask = y[:, 3] == j
            assert np.all(y[mask, 5] + H < 30 * DAY)
            np.save(out / split, x[mask].astype("f2"))
            np.save(out / (split + "-labels"), y[mask][:, [0, 5, 6]])
        save(out / "gallery.json", [])
        # Legacy rolling functions subtract November's START, so translate by
        # the month offset on their private input. No weekday is taken from it.
        d.filter(pl.col("t") < DEC + 23 * DAY).with_columns(
            (pl.col("t") - DEC + START).alias("t")
        ).write_parquet(folder / "history.parquet")
        if k % 8 == 0:
            print("Prefixes", k)
    audit = read(DIR / "source.json")
    assert total == audit["valid"]
    save(DIR / "prefix.json", dict(**audit, users=users, ties=ties))


def main(first_weekday=6):
    ROOT.mkdir(exist_ok=True, parents=True)
    os.chdir(ROOT)
    enrich.SOURCE = DIR.name
    partition()
    if not (DIR / "prefix.json").exists():
        prefixes(first_weekday)
    if not Path("data/v2/done.json").exists():
        enrich.ROOT.mkdir(exist_ok=True)
        keys, totals = enrich.prior_counts()
        for k in range(64):
            enrich.process(k, keys, totals)
        save("data/v2/done.json", dict(buckets=64))
        del keys, totals
    if not Path("data/v4/manifest.json").exists():
        profiles.main(0)
    if not Path("data/v6/manifest.json").exists():
        recency.main(0)
    print("Completed features", read(DIR / "prefix.json"))


if __name__ == "__main__":
    main()
