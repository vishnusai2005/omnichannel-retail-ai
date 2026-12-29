"""Additional prefix statistics. No fitted vocabulary or labels are read for features."""

from common import *
import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")
import polars as pl, numpy as np, numba as nb, hashlib

ROOT = Path("data/v2")
EXTRA = [
    "Visit events",
    "Visit carts",
    "Visit purchases",
    "Prior item views",
    "Prior item carts",
    "Prior item buys",
    "Same item as previous",
    "Visit start",
    "Previous action was cart",
    "Item gap",
    "Visit item views",
    "Time since cart",
    "Past 24h item traffic",
    "Past 24h item cart rate",
    "Past 24h item buy rate",
    "Recent price ratio",
]


SOURCE = "nov"


def raw(k):
    return pl.scan_parquet(
        f"data/processed/{SOURCE}/bucket={k}/*.parquet", hive_partitioning=False
    ).filter(pl.col("t") < START + 23 * DAY)


def prior_counts():
    # One key per item and completed 6-hour block. A prefix subtraction excludes the current block entirely.
    parts = []
    for k in range(64):
        block = (pl.col("t") - START) // 21600
        d = (
            raw(k)
            .group_by((pl.col("product_id") * 128 + block).alias("key"))
            .agg(
                pl.len().cast(pl.Int32).alias("n"),
                (pl.col("event_type") == "cart").sum().cast(pl.Int32).alias("cart"),
                (pl.col("event_type") == "purchase").sum().cast(pl.Int32).alias("buy"),
                pl.col("price").sum().alias("amount"),
            )
            .collect()
        )
        parts.append(d)
        if len(parts) == 8:
            pl.concat(parts).group_by("key").sum().write_parquet(
                ROOT / f"part-{k}.parquet"
            )
            parts = []
    a = (
        pl.scan_parquet(str(ROOT / "part-*.parquet"))
        .group_by("key")
        .sum()
        .sort("key")
        .collect()
    )
    keys = a["key"].to_numpy()
    assert keys.max() < 2**60
    totals = np.vstack(
        [np.zeros((1, 4)), np.cumsum(a.drop("key").to_numpy(), axis=0, dtype="f8")]
    )
    return keys, totals


def history(keys, totals, prod, t):
    start = prod * 128
    boundary = start + t // 21600
    left = np.maximum(start, boundary - 4)
    n, c, b, cost = (
        totals[np.searchsorted(keys, boundary)] - totals[np.searchsorted(keys, left)]
    ).T
    return n, c, b, cost


@nb.njit(cache=True)
def customer(u, t, a, p, sess):
    seen = np.full(3, -1)
    rows = np.empty(len(u), np.int32)
    out = np.zeros((len(u), 12), np.float32)
    m = 0
    for i in range(len(u)):
        first = i == 0 or u[i] != u[i - 1]
        if first:
            seen[:] = -1
            prev_cart = -1
            items = {np.int64(-1): (0, 0, 0, -1, -1, 0)}
        if first or sess[i] != sess[i - 1] or t[i] - t[i - 1] > 1800:
            start = i
            carts = 0
            buys = 0
        v, c, b, lt, vs, vv = items.get(p[i], (0, 0, 0, -1, -1, 0))
        if vs != start:
            vv = 0
        d = t[i] // DAY
        if (d < 5 or 12 <= d < 14 or 21 <= d < 23) and seen[a[i]] != d:
            seen[a[i]] = d
            rows[m] = i
            h = out[m]
            h[0] = np.log1p(i - start) / 4
            h[1] = np.log1p(carts) / 3
            h[2] = np.log1p(buys) / 3
            h[3] = np.log1p(v) / 3
            h[4] = np.log1p(c) / 2
            h[5] = np.log1p(b) / 2
            h[6] = not first and p[i] == p[i - 1]
            h[7] = start == i
            h[8] = not first and a[i - 1] == 1
            h[9] = np.log1p(t[i] - lt) / 15 if lt >= 0 else -1.0
            h[10] = np.log1p(vv) / 3
            h[11] = np.log1p(t[i] - prev_cart) / 15 if prev_cart >= 0 else -1.0
            m += 1
        items[p[i]] = (
            v + int(a[i] == 0),
            c + int(a[i] == 1),
            b + int(a[i] == 2),
            int(t[i]),
            start,
            vv + int(a[i] == 0),
        )
        carts += int(a[i] == 1)
        buys += int(a[i] == 2)
        if a[i] == 1:
            prev_cart = t[i]
    return rows[:m], out[:m]


def process(k, keys, totals):
    d = (
        raw(k)
        .select("user_id", "t", "event_type", "product_id", "user_session", "price")
        .collect()
    )
    u = d["user_id"].to_numpy()
    t = d["t"].to_numpy() - START
    p = d["product_id"].to_numpy()
    a = (
        d["event_type"]
        .replace_strict({"view": 0, "cart": 1, "purchase": 2}, return_dtype=pl.Int32)
        .to_numpy()
    )
    rows, x = customer(u, t, a, p, d["user_session"].hash(seed=91).to_numpy())
    n, c, b, cost = history(keys, totals, p[rows], t[rows])
    price = d["price"].to_numpy()[rows]
    z = np.column_stack(
        [
            x,
            np.log1p(n) / 8,
            (c + 1) / (n + 20) * 6,
            (b + 0.25) / (n + 20) * 20,
            np.clip(np.log((price + 1) * (n + 1) / (cost + price + n + 1)), -2, 2),
        ]
    ).astype("f2")
    assert np.isfinite(z).all()
    for split, min_day, max_day in zip(SPLITS, [0, 12, 21], [5, 14, 23]):
        mask = (t[rows] >= min_day * DAY) & (t[rows] < max_day * DAY)
        anchor = rows[mask]
        stem = f"data/features/{k:02}/{split}"
        old = np.load(stem + ".npy", mmap_mode="r")
        assert np.array_equal(
            np.load(stem + "-labels.npy", mmap_mode="r")[:, 1], t[anchor]
        )
        assert np.array_equal(old[:, -1, 0], a[anchor] + 1)
        assert np.array_equal(old[:, -1, 1], (1 + p[anchor] % 4096).astype("f2"))
        np.save(ROOT / f"{k:02}-{split}", z[mask])
    gallery = {v["id"]: v for v in read(f"data/features/{k:02}/gallery.json")}
    extra = {}
    for j in np.flatnonzero(old[:, 0, 0] > 0):
        key = hashlib.blake2b(
            str(u[anchor[j]]).encode(), digest_size=6, person=b"Nov19"
        ).hexdigest()
        if key in gallery and key not in extra:
            assert gallery[key]["events"][-1]["time"] == int(t[anchor[j]]) + START
            extra[key] = z[mask][j].tolist()
        if len(extra) == len(gallery):
            break
    assert len(extra) == len(gallery)
    return extra


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    keys, totals = prior_counts()
    print("Completed block stats", len(keys), flush=True)
    extra = {}
    for k in range(64):
        extra.update(process(k, keys, totals))
        print("verified shard", k, flush=True)
    save("data/features/gallery-v2.json", extra)
    save(ROOT / "manifest.json", dict(gallery=len(extra), fields=EXTRA, partitions=64))
