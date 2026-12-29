"""V3-only marketplace replay. No future or same-second peer is an input."""

import sys
from pathlib import Path

import numba as nb
import numpy as np
import polars as pl

from common import DAY, H, read, save
from feature_engineering.v3_prior import START, OUT

STUDY = Path("experiments/v3_study")
MONTHS = {
    "nov": Path("data"),
    "dec": Path("data/dec/replay/data"),
    "jan": Path("data/jan/replay/data"),
}
BLOCKS = {
    "nov": [("train", 12, 14), ("train", 21, 23)],
    "dec": [("train", 12, 14), ("valid", 21, 23)],
    "jan": [("test", 7, 14)],
}
FIELDS = [
    "Visit events",
    "Prior item views",
    "Prior item carts",
    "Prior item purchases",
    "Item gap",
    "Visit item views",
    "Time since cart",
    "Same item as previous",
    "Past month activity",
    "Prior month gap",
    "Prior month cart rate",
    "Prior month purchase rate",
    "Item cart rate",
    "Item buy rate",
    "Item quick exit rate",
    "Category quick exit rate",
]
COLUMNS = ["user_id", "t", "a", "product_id", "category_id", "b", "price", "session"]


def source(month, k):
    name = (
        MONTHS[month]
        / "processed"
        / month
        / (f"bucket={k}/*.parquet" if month == "nov" else f"raw{k}.parquet")
    )
    df = pl.read_parquet(
        name,
        hive_partitioning=False,
        columns=[
            "seq",
            "event_type",
            "user_id",
            "t",
            "product_id",
            "category_id",
            "brand",
            "price",
            "user_session",
        ],
    ).sort("user_id", "t", "seq")
    assert df["t"].min() >= START[month] and df["t"].max() < START[month] + 31 * DAY
    return df.with_columns(
        (pl.col("t") - START[month]).alias("t"),
        pl.col("event_type")
        .replace_strict({"view": 0, "cart": 1, "purchase": 2}, return_dtype=pl.Int32)
        .alias("a"),
        pl.when(pl.col("brand").is_null())
        .then(0)
        .otherwise(pl.col("brand").hash(seed=71) % 2147483647)
        .cast(pl.Int64)
        .alias("b"),
        pl.col("user_session").hash(seed=91).alias("session"),
    ).select(COLUMNS + ["seq"])


@nb.njit(cache=True)
def inputs(u, t, a, p, c, b, price, sess, idx):
    # Replay only the observed prefix, plus the anchor. For a tie, drop every peer.
    x = np.zeros((len(idx), 8, 35), np.float32)
    z = np.zeros((len(idx), 12), np.float32)
    for j, k in enumerate(idx):
        lo = k
        while lo > 0 and u[lo - 1] == u[k]:
            lo -= 1
        cut = k
        while cut > lo and t[cut - 1] == t[k]:
            cut -= 1
        begin = lo
        visits = 1
        total = spend = 0.0
        aband = 0
        cart = bought = False
        freq = np.zeros(3, np.int64)
        item = np.zeros(3, np.int64)
        last = lastcart = -1
        vi = 0
        for r in range(lo, cut + 1):
            i = r if r < cut else k
            gap = 0
            if r > lo:
                gap = t[i] - t[r - 1]
                if gap > 1800 or sess[i] != sess[r - 1]:
                    visits += 1
                    begin = r
                    if cart and not bought:
                        aband += 1
                    cart = bought = False
                    vi = 0
            if r == cut:
                f = z[j]
                f[0] = np.log1p(r - begin) / 4
                # Visit counters exclude the current event.
                for s in range(begin, r):
                    if a[s] == 1:
                        f[1] += 1
                    if a[s] == 2:
                        f[2] += 1
                f[1] = np.log1p(f[1]) / 3
                f[2] = np.log1p(f[2]) / 3
                f[3] = np.log1p(item[0]) / 3
                f[4] = np.log1p(item[1]) / 2
                f[5] = np.log1p(item[2]) / 2
                f[6] = r > lo and p[r - 1] == p[i]
                f[7] = r == begin
                f[8] = r > lo and a[r - 1] == 1
                f[9] = np.log1p(t[i] - last) / 15 if last >= 0 else -1.0
                f[10] = np.log1p(vi) / 3
                f[11] = np.log1p(t[i] - lastcart) / 15 if lastcart >= 0 else -1.0
            if p[i] == p[k]:
                item[a[i]] += 1
                if a[i] == 0:
                    vi += 1
                last = t[i]
            total += price[i]
            freq[a[i]] += 1
            if a[i] == 1:
                cart = True
                lastcart = t[i]
            if a[i] == 2:
                bought = True
                spend += price[i]
            if cut - r > 7:
                continue
            v = x[j, 7 - (cut - r)]
            size = r - lo + 1
            v[0] = a[i] + 1
            v[1] = 1 + p[i] % 4096
            v[2] = 1 + c[i] % 512
            v[3] = 1 + b[i] % 1024
            v[5] = np.log1p(price[i]) / 8
            v[6] = np.log1p(gap) / 13
            v[7] = np.sin(t[i] * 2 * np.pi / DAY)
            v[8] = np.cos(t[i] * 2 * np.pi / DAY)
            v[11] = np.log1p(t[i] - t[begin]) / 10 if r > begin else 0.0
            v[18] = np.log1p(size) / 6
            for label in range(3):
                v[19 + label] = np.log1p(freq[label]) / 5
            v[22] = np.log1p(visits) / 4
            v[23] = np.log1p(spend) / 9
            v[24] = np.log1p(spend / max(1, freq[2])) / 8
            v[25] = freq[2] / size
            v[26] = aband / visits
            for h in range(max(lo, r - 7), r):
                v[27] += int(p[h] == p[i]) / 7
                v[28] += int(c[h] == c[i]) / 7
                v[29] += int(b[h] == b[i] and b[i] != 0) / 7
                v[31] += int(a[h] == 1) / 7
            v[30] = min(4.0, price[i] * size / max(1.0, total)) / 4
    return x, z


def decisions(d, lo, hi):
    t = d["t"].to_numpy()
    a = d["a"].to_numpy()
    u = d["user_id"].to_numpy()
    chosen = (
        d.select("user_id", "t", "a")
        .with_row_index("i")
        .filter(pl.col("t").is_between(lo * DAY, hi * DAY, closed="left"))
        .with_columns((pl.col("t") // DAY).alias("day"))
        .unique(["user_id", "day", "a"], keep="first", maintain_order=True)
    )
    idx = chosen["i"].to_numpy().astype("i8")
    pos = idx + 1
    while True:
        safe = np.minimum(pos, len(u) - 1)
        tied = (pos < len(u)) & (u[safe] == u[idx]) & (t[safe] == t[idx])
        if not tied.any():
            break
        pos[tied] += 1

    def future(place):
        safe = np.minimum(place, len(u) - 1)
        ok = (place < len(u)) & (u[safe] == u[idx]) & (t[safe] <= t[idx] + H)
        return np.where(ok, a[safe], 3).astype("i1"), np.where(ok, t[safe], t[idx] + H)

    y, end = future(pos)
    old, _ = future(idx + 1)
    assert np.all((end > t[idx]) & (end <= t[idx] + H))
    return idx, y, end, old


def past_table(month):
    p = pl.read_parquet(OUT / f"{month}-past.parquet")
    assert read(OUT / f"{month}-past.json")["source"]["exclusive_end"] == START[month]
    return [
        p.filter(pl.col("level") == level).drop("level").rename({"key": col})
        for level, col in [("p", "product_id"), ("c", "category_id")]
    ]


def past_user(month, k):
    df = pl.read_parquet(
        f"data/history/{month}/prior{k}.parquet", columns=["u", "t", "a"]
    )
    assert df["t"].max() < 0
    return (
        df.group_by("u")
        .agg(
            pl.len().alias("n"),
            pl.col("t").max().alias("latest"),
            (pl.col("a") == 1).mean().alias("cart"),
            (pl.col("a") == 2).mean().alias("buy"),
        )
        .rename({"u": "user_id"})
    )


def aux(d, z, people, tables):
    usr = (
        d.select("user_id")
        .join(people, on="user_id", how="left", maintain_order="left")
        .drop("user_id")
        .fill_null(0)
    )
    n, t, cart, buy = usr.to_numpy().T
    freq = np.log1p(n) / 5
    gap = np.where(n > 0, np.log1p(d["t"].to_numpy() - t) / 16, -1.0)
    rates = None
    for col, table in zip(["category_id", "product_id"], tables[::-1]):
        q = (
            d.select(col, "a")
            .join(table, on=[col, "a"], how="left", maintain_order="left")
            .select("n", "n1", "n2", "n3")
            .fill_null(0)
            .to_numpy()
            .astype("f")
        )
        if rates is None:
            rates = (q[:, 1:] + np.array([1.0, 0.5, 7.0])) / (q[:, :1] + 20)
            cat = rates[:, 2].copy()
        else:
            rates = (q[:, 1:] + 25 * rates) / (q[:, :1] + 25)
    return np.column_stack(
        (
            z[:, [0, 3, 4, 5, 9, 10, 11, 6]],
            freq,
            gap,
            cart,
            buy,
            rates[:, 0] * 5,
            rates[:, 1] * 5,
            rates[:, 2],
            cat,
        )
    )


def item_history(month):
    # Exact block lookup avoids subtracting floating-point sums across unrelated items.
    d = (
        pl.scan_parquet(MONTHS[month] / "v2/part-*.parquet")
        .group_by("key")
        .sum()
        .sort("key")
        .collect()
    )
    return d["key"].to_numpy(), d.drop("key").to_numpy()


def original(d, z, items):
    key, counts = items
    p = d["product_id"].to_numpy() * 128
    now = d["t"].to_numpy() // 21600
    total = np.zeros((len(d), 4))
    for step in range(1, 5):
        q = p + now - step
        j = np.minimum(np.searchsorted(key, q), len(key) - 1)
        total += counts[j] * ((key[j] == q) & (now >= step))[:, None]
    n, c, b, cost = total.T
    price = d["price"].to_numpy()
    return np.column_stack(
        (
            z,
            np.log1p(n) / 8,
            (c + 1) / (n + 20) * 6,
            (b + 0.25) / (n + 20) * 20,
            np.clip(np.log((price + 1) * (n + 1) / (cost + price + n + 1)), -2, 2),
        )
    )


def make(month):
    if month == "jan" and not (STUDY / "locked.json").is_file():
        raise RuntimeError("First freeze the V3 training run")
    tables = past_table(month)
    items = item_history(month)
    summary = {}
    for k in range(64):
        full = source(month, k)
        people = past_user(month, k)
        values = [full[q].to_numpy() for q in COLUMNS]
        for split, lo, hi in BLOCKS[month]:
            idx, y, end, old = decisions(full, lo, hi)
            anchors = full[idx]
            x, z = inputs(*values, idx)
            new = aux(anchors, z, people, tables)
            legacy = original(anchors, z, items)
            assert (
                np.isfinite(x).all()
                and np.isfinite(legacy).all()
                and np.isfinite(new).all()
            )
            assert np.all(x[:, -1, 0] == anchors["a"].to_numpy() + 1)
            prod = x[:, :, 1].astype("u2")
            assert np.all(prod[:, -1] == anchors["product_id"].to_numpy() % 4096 + 1)
            filename = OUT / f"{month}-{lo}-{k:02}.npz"
            np.savez(
                filename,
                x=x.astype("f2"),
                product=prod,
                z=new.astype("f2"),
                legacy=legacy.astype("f2"),
                y=y,
                original=old,
                t=anchors["t"].to_numpy() + START[month],
                end=end + START[month],
            )
            row = summary.setdefault(
                f"{month}-{lo}", dict(split=split, n=0, rounded=0, changed=0)
            )
            row["n"] += len(y)
            row["rounded"] += int(
                (prod[:, -1] != prod[:, -1].astype("f2").astype("u2")).sum()
            )
            row["changed"] += int((old != y).sum())
        if k % 8 == 7:
            print(month, k, summary, flush=True)
    save(OUT / f"{month}.json", summary)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        make(m)
