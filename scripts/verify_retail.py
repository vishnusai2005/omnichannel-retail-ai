"""Independently reconstruct labels. Replay truncated histories and mask non-core events."""

import sys

import numpy as np
import polars as pl

from common import read, save
from feature_engineering.retail import (
    COLUMNS,
    DATES,
    DAY,
    ROOT,
    SPLIT,
    H,
    acquire,
    encode,
    utc,
)


def audit(store):
    root = ROOT / store
    totals = dict.fromkeys(SPLIT, 0)
    samples = 0
    for k in range(32):
        df = acquire(store, k)
        arrays = [df[c].to_numpy() for c in COLUMNS]
        user, t, a = arrays[:3]
        core = (
            df.with_row_index("idx")
            .filter(pl.col("a") < 3)
            .select("idx", "u", "t", "a")
        )
        unique = (
            core.unique(["u", "t"], keep="first", maintain_order=True)
            .with_columns(
                pl.col("t").shift(-1).over("u").alias("later"),
                pl.col("a").shift(-1).over("u").alias("next"),
            )
            .select("u", "t", "later", "next")
        )
        ordered = core.with_columns(
            (pl.col("t") // DAY).alias("day"),
            pl.col("t").shift(-1).over("u").alias("seq_t"),
            pl.col("a").shift(-1).over("u").alias("seq_a"),
        ).unique(["u", "day", "a"], keep="first", maintain_order=True)
        full = ordered.join(
            unique, on=["u", "t"], how="left", maintain_order="left"
        ).with_columns(
            pl.when(pl.col("later") <= pl.col("t") + H)
            .then("next")
            .otherwise(3)
            .alias("truth"),
            pl.min_horizontal(pl.col("t") + H, pl.col("later")).alias("finish"),
            pl.when(pl.col("seq_t") <= pl.col("t") + H)
            .then("seq_a")
            .otherwise(3)
            .alias("orig"),
        )
        for split, (lo, hi) in zip(SPLIT, DATES[store]):
            g = full.filter(pl.col("t").is_between(utc(lo), utc(hi), closed="left"))
            with np.load(root / f"{split}-{k}.npz") as data:
                for col, target in [
                    ("t", "t"),
                    ("u", "u"),
                    ("truth", "y"),
                    ("finish", "end"),
                    ("orig", "original"),
                ]:
                    assert np.array_equal(g[col].to_numpy(), data[target]), (
                        store,
                        k,
                        col,
                        split,
                    )
                x, z = data["x"], data["z"]
                assert np.array_equal(g["a"].to_numpy() + 1, x[:, -1, 0])
                totals[split] += len(g)
                ids = g["idx"].to_numpy()
                for j in np.random.default_rng(37 + k).choice(
                    len(g), 12, replace=False
                ):
                    index = int(ids[j])
                    start = np.searchsorted(user, user[index])
                    # Drop all later records and timestamp peers, preserving the anchor alone.
                    prefix = np.arange(start, index)
                    before = prefix[t[prefix] < t[index]]
                    for retain in [True, False]:
                        rows = np.r_[before if retain else before[a[before] < 3], index]
                        xp, zp = encode(
                            *(col[rows] for col in arrays),
                            np.array([len(rows) - 1]),
                            store == "ga4",
                        )
                        assert np.array_equal(xp[0].astype("f2"), x[j])
                        width = 64 if retain else 24
                        assert np.array_equal(zp[0, :width].astype("f2"), z[j, :width])
                    samples += 1
        if k % 8 == 0:
            print(store, k, totals, samples, flush=True)
    assert totals == read(root / "features.json")["counts"]
    save(
        "experiments/retail/" + store + "-verified.json",
        dict(labels=totals, replayed=samples),
    )
    print(store, totals, samples)


if __name__ == "__main__":
    for store in sys.argv[1:]:
        audit(store)
