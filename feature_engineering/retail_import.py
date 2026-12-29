"""Stream only whitelisted columns, converting to pseudonymous time-ordered shards."""

import hashlib
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import polars as pl
import pyarrow as pa
import pyarrow.csv as pc
import pyarrow.parquet as pq

from common import save

ROOT = Path("data/retail")
TYPES = [
    "view_item",
    "add_to_cart",
    "purchase",
    "page_view",
    "user_engagement",
    "scroll",
    "session_start",
    "first_visit",
    "view_promotion",
    "select_item",
    "begin_checkout",
    "view_search_results",
    "select_promotion",
    "add_shipping_info",
    "add_payment_info",
    "click",
    "remove_from_cart",
    "other",
]
CODES = {key: j for j, key in enumerate(TYPES)} | {"view": 0, "cart": 1}


def process(key):
    source = Path("data") / key / "events.zip"
    out = ROOT / key
    out.mkdir(exist_ok=True, parents=True)
    if (out / "audit.json").exists():
        return
    with source.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    ga = key == "ga4"
    cols = (
        "event_date event_timestamp event_name user_pseudo_id ga_session_id device_category traffic_medium traffic_source engagement_time_msec ecommerce_total_item_quantity event_id"
        if ga
        else "event_time event_type product_id category_id price user_id user_session"
    ).split()
    types = {k: pa.string() for k in cols}
    writers = {}
    n = 0
    counts = Counter()
    dates = Counter()
    matched = Counter()
    with ZipFile(source) as z:
        files = [name for name in z.namelist() if name.endswith(".csv")]
        if not ga:
            files = sorted(
                files,
                key=lambda s: __import__("datetime").datetime.strptime(
                    Path(s).stem, "%Y-%b"
                ),
            )
        print(key, files, flush=True)
        for name in files:
            with z.open(name) as f:
                it = pc.open_csv(
                    f,
                    read_options=pc.ReadOptions(block_size=16 * 1024**2),
                    convert_options=pc.ConvertOptions(
                        include_columns=cols,
                        column_types=types,
                        strings_can_be_null=True,
                    ),
                )
                for batch in it:
                    d = pl.from_arrow(batch).with_row_index("seq", offset=n)
                    n += len(d)
                    col = pl.col
                    user = "user_pseudo_id" if ga else "user_id"
                    sid = "ga_session_id" if ga else "user_session"
                    action = "event_name" if ga else "event_type"
                    assert d[user].null_count() == 0 and d[action].null_count() == 0
                    assert not d[user].is_in(["", "<Other>", "(not set)"]).any()
                    counts.update(dict(d[action].value_counts().iter_rows()))
                    t = (
                        col("event_timestamp").cast(pl.Int64)
                        if ga
                        else col("event_time")
                        .str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S UTC")
                        .dt.epoch("us")
                    )
                    if ga:
                        for c in [
                            "device_category",
                            "traffic_source",
                            "traffic_medium",
                            "engagement_time_msec",
                            "ecommerce_total_item_quantity",
                        ]:
                            matched[c] += d.filter(
                                ~col(c).is_in(["<Other>", "(not set)", ""])
                            ).height
                    result = d.select(
                        col(user).hash(seed=120).alias("u"),
                        t.alias("t"),
                        "seq",
                        col(action)
                        .replace_strict(CODES, default=17, return_dtype=pl.Int8)
                        .alias("a"),
                        col(sid).hash(seed=12).alias("sid"),
                        (
                            col("product_id").cast(pl.Int64)
                            if not ga
                            else pl.lit(0, dtype=pl.Int64)
                        ).alias("item"),
                        (
                            col("category_id").cast(pl.Int64)
                            if not ga
                            else pl.lit(0, dtype=pl.Int64)
                        ).alias("cat"),
                        (
                            col("price").cast(pl.Float32)
                            if not ga
                            else pl.lit(0, dtype=pl.Float32)
                        ).alias("price"),
                        (
                            col("device_category").replace_strict(
                                {"desktop": 1, "mobile": 2, "tablet": 3},
                                default=0,
                                return_dtype=pl.Int8,
                            )
                            if ga
                            else pl.lit(0, dtype=pl.Int8)
                        ).alias("device"),
                        (
                            col("traffic_medium").replace_strict(
                                {"organic": 1, "referral": 2, "cpc": 3, "(none)": 4},
                                default=0,
                                return_dtype=pl.Int8,
                            )
                            if ga
                            else pl.lit(0, dtype=pl.Int8)
                        ).alias("medium"),
                        (
                            col("traffic_source").replace_strict(
                                {"google": 1, "(direct)": 2, "youtube.com": 3},
                                default=0,
                                return_dtype=pl.Int8,
                            )
                            if ga
                            else pl.lit(0, dtype=pl.Int8)
                        ).alias("source"),
                        (
                            col("engagement_time_msec").cast(pl.Float64).fill_null(0)
                            if ga
                            else pl.lit(0, dtype=pl.Float64)
                        ).alias("ms"),
                        (
                            col("ecommerce_total_item_quantity")
                            .cast(pl.Float64)
                            .fill_null(0)
                            if ga
                            else pl.lit(0, dtype=pl.Float64)
                        ).alias("qty"),
                        (
                            col("event_id").hash(seed=9)
                            if ga
                            else col("seq").cast(pl.UInt64)
                        ).alias("eid"),
                    )
                    assert sum(result.null_count().row(0)) == 0
                    dates.update(
                        dict((result["t"] // 86400000000).value_counts().iter_rows())
                    )
                    for (k,), part in (
                        result.with_columns((col("u") % 32).alias("k"))
                        .partition_by("k", as_dict=True, include_key=False)
                        .items()
                    ):
                        table = part.to_arrow()
                        if k not in writers:
                            writers[k] = pq.ParquetWriter(
                                out / f"raw{k}.parquet",
                                table.schema,
                                compression="zstd",
                            )
                        writers[k].write_table(table)
    for w in writers.values():
        w.close()
    assert sum(dates.values()) == n and len(dates) == max(dates) - min(dates) + 1
    info = dict(
        source=key,
        sha256=digest,
        n=n,
        events=counts,
        first=min(dates),
        last=max(dates),
        days=len(dates),
        coverage=matched,
    )
    print(info, flush=True)
    save(out / "audit.json", info)


if __name__ == "__main__":
    process(sys.argv[1])
