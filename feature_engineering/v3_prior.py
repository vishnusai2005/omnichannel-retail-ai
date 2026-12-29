"""Compute completed-month product and category follow-ups available before day one."""

from pathlib import Path
import sys
import polars as pl
from common import read, save

OUT = Path("data/v3_study")
START = {"nov": 1572566400, "dec": 1575158400, "jan": 1577836800}


def prior(m):
    root = Path("data/history") / m
    assert read(root / "prior.json")["exclusive_end"] == START[m]
    group = []
    count = 0
    for k in range(64):
        df = pl.read_parquet(root / f"prior{k}.parquet").sort(["u", "t", "seq"])
        assert df["t"].max() < 0
        # Only one decision per type per shopper-day. Keep the hour of follow-up in the past.
        a = (
            df.unique(["u", "t"], keep="first", maintain_order=True)
            .with_columns(
                pl.col("a").shift(-1).over("u").alias("next"),
                pl.col("t").shift(-1).over("u").alias("stop"),
                (pl.col("t") // 86400).alias("day"),
            )
            .filter(pl.col("t") < -3600)
            .unique(["u", "day", "a"], keep="first", maintain_order=True)
            .with_columns(
                pl.when(pl.col("stop") - pl.col("t") <= 3600)
                .then("next")
                .otherwise(3)
                .alias("response")
            )
        )
        count += len(a)
        for j in ("p", "c"):
            group.append(
                a.group_by([j, "a"])
                .agg(
                    pl.len().alias("n"),
                    *[
                        (pl.col("response") == i).sum().alias(f"n{i}")
                        for i in (1, 2, 3)
                    ],
                )
                .rename({j: "key"})
                .with_columns(pl.lit(j).alias("level"))
            )
        if k % 8 == 7:
            group = [pl.concat(group, how="diagonal").group_by(["level", "key", "a"]).sum()]
    assert group[0]["n"].sum() == count * 2
    group[0].write_parquet(OUT / f"{m}-past.parquet")
    save(OUT / f"{m}-past.json", {"source": read(root / "prior.json"), "events": count})
    print(m, count, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    for month in sys.argv[1:]:
        prior(month)
