"""Online history profiles. All delayed updates become visible only after a complete hour."""

from common import *
from feature_engineering.enrich import raw
import numpy as np, numba as nb, polars as pl, hashlib

root = Path("data/v4")
NAMES = [
    "Earlier active days",
    "Typical visit gap",
    "Recent daily activity",
    "Earlier quick exits",
    "Earlier cart follow-ups",
    "Earlier quick buys",
    "Time since purchase",
    "Earlier visit size",
    "Same category",
    "Recent item repetition",
    "Category views today",
    "Prior items today",
]
for attr in ["Item", "Category", "Brand"]:
    NAMES.extend(
        [
            attr + " history",
            attr + " cart tendency",
            attr + " purchase tendency",
            attr + " quick exit rate",
        ]
    )


@nb.njit(cache=True)
def visit(u, t, a, p, c, sess):
    n = len(u)
    rows = np.empty(n, np.int32)
    features = np.zeros((n, 12), np.float32)
    m = 0
    daymarks = np.full(3, -1)
    for i in range(n):
        d = t[i] // DAY
        first = i == 0 or u[i] != u[i - 1]
        if first:
            start = i
            daymarks[:] = -1
            days = 0
            last_buy = -1
            prev_size = 0
            gap_sum = 0.0
            hist = np.zeros((3, 4), np.int32)
            prev_visit = i
        else:
            prev = a[i - 1]
            lag = t[i] - t[i - 1]
            hist[prev, a[i] if lag <= 3600 else 3] += 1
            if sess[i] != sess[i - 1] or lag > 1800:
                prev_size = i - prev_visit
                prev_visit = i
        if first or t[i - 1] // DAY != d:
            if not first:
                gap_sum += np.log1p(t[i] - t[i - 1])
            days += 1
            today = i
        if daymarks[a[i]] != d:
            daymarks[a[i]] = d
            rows[m] = i
            h = features[m]
            stats = hist[a[i]]
            h[0] = np.log(days) / 3
            h[1] = gap_sum / max(1, days - 1) / 13
            h[2] = np.log1p((i - start) / days) / 4
            h[3] = stats[3] / (stats.sum() + 1)
            h[4] = stats[1] / (stats.sum() + 1)
            h[5] = stats[2] / (stats.sum() + 1)
            h[6] = np.log1p(t[i] - last_buy) / 15 if last_buy >= 0 else -1
            h[7] = np.log1p(prev_size) / 4
            h[8] = not first and c[i] == c[i - 1]
            for j in range(max(start, i - 40), i):
                h[9] += int(p[i] == p[j]) / 10
                if j >= today:
                    h[10] += int(c[i] == c[j]) / 10
            h[11] = np.log1p(i - today) / 4
            m += 1
        if a[i] == 2:
            last_buy = t[i]
    return rows[:m], features[:m]


def extract(k):
    d = (
        raw(k)
        .select(
            "user_id",
            "t",
            "event_type",
            "product_id",
            "category_id",
            "brand",
            "user_session",
        )
        .collect()
    )
    u = d["user_id"].to_numpy()
    t = d["t"].to_numpy() - START
    a = (
        d["event_type"]
        .replace_strict({"view": 0, "cart": 1, "purchase": 2}, return_dtype=pl.Int32)
        .to_numpy()
    )
    p = d["product_id"].to_numpy()
    c = d["category_id"].to_numpy()
    i, z = visit(u, t, a, p, c, d["user_session"].hash(seed=91).to_numpy())
    j = np.minimum(i + 1, len(u) - 1)
    follow = np.where((i != j) & (u[i] == u[j]) & (t[j] - t[i] <= 3600), a[j], 3)
    # Use only observations whose one-hour window closes before the next UTC date.
    ok = t[i] % DAY < DAY - 3600
    out = pl.DataFrame(
        dict(
            u=u[i],
            day=t[i] // DAY,
            t=t[i],
            a=a[i],
            p=p[i],
            c=c[i],
            b=d["brand"].hash(seed=9).to_numpy()[i],
            y=follow,
            ok=ok,
        )
    )
    out.write_parquet(root / f"base{k}.parquet")
    np.save(root / f"user{k}", z.astype("f2"))


def aggregate(col):
    df = (
        pl.scan_parquet(str(root / "base*.parquet"))
        .filter(pl.col("ok"))
        .group_by([col, "day", "a"])
        .agg(
            pl.len().alias("n"),
            *[(pl.col("y") == v).sum().alias("s" + str(v)) for v in (1, 2, 3)],
        )
        .collect()
    )
    stats = []
    for day in [0, 1, 2, 3, 4, 12, 13, 21, 22]:
        part = (
            df.filter((pl.col("day") < day) & (pl.col("day") >= day - 3))
            .drop("day")
            .group_by(col, "a")
            .sum()
            .with_columns(pl.lit(day, dtype=pl.Int32).alias("day"))
        )
        stats.append(part)
    return pl.concat(stats)


def main(expected_gallery=768):
    root.mkdir(exist_ok=True)
    for k in range(64):
        extract(k)
    print("Pass one complete")
    priors = {c: aggregate(c) for c in "pcb"}
    print("Profiles ready")
    gallery = {}
    for k in range(64):
        d = (
            pl.read_parquet(root / f"base{k}.parquet")
            .with_row_index("j")
            .filter(pl.col("day").is_in([0, 1, 2, 3, 4, 12, 13, 21, 22]))
        )
        z = [np.load(root / f"user{k}.npy")[d["j"].to_numpy()]]
        for c, table in priors.items():
            v = (
                d.select(c, "a", "day")
                .join(table, on=[c, "a", "day"], how="left", maintain_order="left")
                .select("n", "s1", "s2", "s3")
                .fill_null(0)
                .to_numpy()
                .astype("f")
            )
            n, cart, buy, exit = v.T
            z.append(
                np.column_stack(
                    [
                        np.log1p(n) / 10,
                        (cart + 0.5) / (n + 10) * 4,
                        (buy + 0.2) / (n + 10) * 4,
                        (exit + 2) / (n + 10),
                    ]
                )
            )
        z = np.column_stack(z).astype("f2")
        assert np.isfinite(z).all()
        for split, lo, hi in zip(SPLITS, [0, 12, 21], [5, 14, 23]):
            mask = (d["day"].to_numpy() >= lo) & (d["day"].to_numpy() < hi)
            dt = d.filter(mask)
            v = z[mask]
            stem = f"data/features/{k:02}/{split}"
            assert np.array_equal(
                dt["t"].to_numpy(), np.load(stem + "-labels.npy", mmap_mode="r")[:, 1]
            )
            x = np.load(stem + ".npy", mmap_mode="r")
            assert np.array_equal(dt["a"].to_numpy() + 1, x[:, -1, 0])
            np.save(root / f"{k:02}-{split}", v)
        expected = {s["id"]: s for s in read(f"data/features/{k:02}/gallery.json")}
        for j in np.flatnonzero(x[:, 0, 0] > 0):
            key = hashlib.blake2b(
                str(dt["u"][int(j)]).encode(), digest_size=6, person=b"Nov19"
            ).hexdigest()
            if key in expected:
                assert (
                    expected.pop(key)["events"][-1]["time"]
                    == int(dt["t"][int(j)]) + START
                )
                gallery[key] = v[j].tolist()
            if not expected:
                break
        assert not expected
    assert len(gallery) == expected_gallery
    save("data/features/gallery-v4.json", gallery)
    save(root / "manifest.json", dict(fields=NAMES, rows=len(gallery)))
    print("Verified all 64 partitions and", len(gallery), "gallery examples")


if __name__ == "__main__":
    main()
