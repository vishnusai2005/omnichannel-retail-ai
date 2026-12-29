"""Independent full-label recount, existing V3 input parity and strict prefix replay."""

import sys
import numpy as np
import polars as pl

from common import DAY, H, save
from feature_engineering.v3_study import (
    BLOCKS,
    COLUMNS,
    MONTHS,
    OUT,
    START,
    STUDY,
    inputs,
    source,
)


def check(month):
    if month == "jan":
        assert (STUDY / "locked.json").is_file()
    n = replayed = peers = matches = aligned = 0
    seed = np.random.default_rng(378)
    for k in range(64):
        d = source(month, k)
        values = [d[c].to_numpy() for c in COLUMNS]
        u, t = values[:2]
        events = d.select("user_id", "t", "a").with_row_index("idx")
        stamp = (
            events.unique(["user_id", "t"], keep="first", maintain_order=True)
            .with_columns(
                pl.col("t").shift(-1).over("user_id").alias("until"),
                pl.col("a").shift(-1).over("user_id").alias("later"),
            )
            .select("user_id", "t", "until", "later")
        )
        for role, lo, hi in BLOCKS[month]:
            anchors = (
                events.with_columns(
                    (pl.col("t") // DAY).alias("day"),
                    pl.col("t").shift(-1).over("user_id").alias("tt"),
                    pl.col("a").shift(-1).over("user_id").alias("aa"),
                    (pl.col("t") == pl.col("t").shift(1).over("user_id"))
                    .fill_null(False)
                    .alias("peer"),
                )
                .filter(pl.col("day").is_between(lo, hi, closed="left"))
                .unique(["user_id", "day", "a"], keep="first", maintain_order=True)
                .join(stamp, on=["user_id", "t"], how="left", maintain_order="left")
                .with_columns(
                    pl.when(pl.col("until") <= pl.col("t") + H)
                    .then("later")
                    .otherwise(3)
                    .alias("y"),
                    pl.when(pl.col("tt") <= pl.col("t") + H)
                    .then("aa")
                    .otherwise(3)
                    .alias("original"),
                    (pl.min_horizontal("until", pl.col("t") + H) + START[month]).alias(
                        "end"
                    ),
                    (pl.col("t") + START[month]).alias("t"),
                )
            )
            with np.load(OUT / f"{month}-{lo}-{k:02}.npz") as z:
                for c in ["t", "end", "y", "original"]:
                    assert np.array_equal(anchors[c].to_numpy(), z[c])
                x = z["x"]
                legacy = z["legacy"]
                product = z["product"]
                keep = ~anchors["peer"].to_numpy()
                n += len(x)
                peers += int((~keep).sum())
                assert np.all(anchors["a"].to_numpy() + 1 == x[:, -1, 0])
                assert (x[:, :, [4, 12, 13, 14, 15, 16, 17, 34]] == 0).all()
                if month != "jan":
                    root = MONTHS[month]
                    key = "val" if lo == 12 else "test"
                    old = np.load(root / f"features/{k:02}/{key}.npy")
                    old[:, :, [9, 10, 32, 33]] = 0
                    assert np.array_equal(old[keep], x[keep])
                    prior = np.load(root / f"v2/{k:02}-{key}.npy")
                    assert np.allclose(prior[keep], legacy[keep], atol=0.001)
                    aligned += int(keep.sum())
                pos = np.unique(
                    np.r_[
                        seed.choice(len(x), 12, replace=False),
                        np.flatnonzero(~keep)[:4],
                    ]
                )
                for i in pos:
                    j = int(anchors["idx"][int(i)])
                    early = np.searchsorted(u, u[j], side="left")
                    prev = np.arange(early, j)
                    subset = np.r_[prev[t[prev] < t[j]], j]
                    r, b = inputs(
                        *(a[subset] for a in values), np.array([len(subset) - 1])
                    )
                    assert np.array_equal(r[0].astype("f2"), x[i])
                    assert np.array_equal(r[0, :, 1], product[i])
                    assert np.array_equal(b[0].astype("f2"), legacy[i, :12])
                    replayed += 1
                    matches += int(not keep[i])
        if k % 16 == 15:
            print(month, k, n, replayed, flush=True)
    save(
        STUDY / f"audit-{month}.json",
        {
            "forecasts": n,
            "replayed": replayed,
            "replayed_peers": matches,
            "anchors_with_excluded_peers": peers,
            "checked_against_original": aligned,
        },
    )


if __name__ == "__main__":
    for month in sys.argv[1:]:
        check(month)
