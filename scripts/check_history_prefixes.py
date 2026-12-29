"""Recompute the expanded inputs after physically removing all subsequent events."""

import sys

import numpy as np
import polars as pl

from common import DAY, START, save
from feature_engineering.history import BASE, ROOTS, derive


def check(month):
    root = ROOTS[month]
    counts = {}
    for k in [0, 11, 24, 33, 48, 63]:
        p = pl.read_parquet(BASE / month / f"prior{k}.parquet").sort("u", "t", "seq")
        d = pl.read_parquet(
            root / f"processed/{month}/bucket={k}/*.parquet",
            columns=[
                "user_id",
                "t",
                "seq",
                "product_id",
                "category_id",
                "event_type",
                "price",
                "user_session",
            ],
        ).sort("user_id", "t", "seq")
        p_arrays = [p[c].to_numpy() for c in ("u", "t", "a", "p", "c")]
        pu = p_arrays[0]
        assert p_arrays[1].max() < 0
        u = d["user_id"].to_numpy()
        t = d["t"].to_numpy() - START
        a = (
            d["event_type"]
            .replace_strict(
                {"view": 0, "cart": 1, "purchase": 2}, return_dtype=pl.Int32
            )
            .to_numpy()
        )
        arrays = [
            u,
            t,
            a,
            d["product_id"].to_numpy(),
            d["category_id"].to_numpy(),
            d["price"].to_numpy(),
            d["user_session"].hash(seed=91).to_numpy(),
        ]
        for split, start in [("val", 12), ("test", 21)]:
            if month == "jan" and split == "val":
                continue
            idx = np.flatnonzero((t >= start * DAY) & (t < (start + 2) * DAY))
            keys = 6 * u[idx] + 3 * (t[idx] // DAY - start) + a[idx]
            idx = idx[np.sort(np.unique(keys, return_index=True)[1])]
            saved = np.load(BASE / month / f"{k:02}-{split}.npy")
            assert len(idx) == len(saved)
            selected = np.random.default_rng(39 + k).choice(
                len(idx), 100, replace=False
            )
            for j in selected:
                i = idx[j]
                lo = np.searchsorted(u, u[i])
                left, right = np.searchsorted(pu, [u[i], u[i] + 1])
                prior = [x[left:right] for x in p_arrays]
                cur = [x[lo : i + 1] for x in arrays]
                live = derive(*prior, *cur, np.array([i - lo]))[0].astype("f2")
                assert np.array_equal(live, saved[j])
                assert bool(live[0]) == (right > left)
                assert np.isclose(
                    live[19],
                    np.log1p(np.sum(t[lo:i] >= t[i] - 7 * DAY)) / 3,
                    atol=0.001,
                )
            counts[split] = counts.get(split, 0) + len(selected)
    print(month, counts)
    save(f"experiments/history/{month}-prefix-check.json", counts)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        check(m)
