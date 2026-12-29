"""Features available at an anchor. Use a strict earlier-second boundary for the ID proxy
and only fully observed one-hour responses for recent shopper cohorts."""

from common import *
from feature_engineering.profiles import root as base
import numpy as np, polars as pl, hashlib

ROOT = Path("data/v6")
NAMES = [
    "ID gap band",
    "ID near recent maximum",
    "ID within 10k",
    "ID within 1m",
    "First event in file",
    "Earlier activity today",
    "Same-second event",
    "Gap under 10s",
    "Gap under 60s",
    "Gap under 5m",
    "Prior cart in last minute",
    "Prior cart in last hour",
]
for key in ["Item", "Category", "Brand"]:
    NAMES.extend(
        [
            key + " cohort volume",
            key + " cohort cart rate",
            key + " cohort purchase rate",
            key + " cohort exit rate",
        ]
    )


def frontier(t, u):
    # The first occurrence of a customer is always a decision. Never use a
    # same-second observation from a different shopper.
    m = np.zeros(23 * DAY + 1, np.int64)
    np.maximum.at(m, t + 1, u)
    return np.maximum.accumulate(m)


def cohort(t, u, hi):
    delta = np.maximum(0, hi[t] - u)
    return np.column_stack(
        [
            np.minimum(np.floor(np.log2(delta + 1)), 28) / 28,
            delta < 100,
            delta < 10000,
            delta < 1000000,
        ]
    )


def main(expected_gallery=768):
    ROOT.mkdir(exist_ok=True)
    h = np.zeros(23 * DAY + 1, np.int64)
    for i in range(64):
        d = pl.read_parquet(base / f"base{i}.parquet", columns=["u", "t"])
        h = np.maximum(h, frontier(d["t"].to_numpy(), d["u"].to_numpy()))
    print("Earlier-second maxima ready")
    for i in range(64):
        d = pl.read_parquet(base / f"base{i}.parquet")
        t = d["t"].to_numpy()
        u = d["u"].to_numpy()
        first = np.r_[True, u[1:] != u[:-1]]
        group = first.astype("i1") * (1 + (h[t] - u < 10000).astype("i1"))
        d.with_columns(
            pl.Series("g", group), pl.Series("block", t // 14400)
        ).write_parquet(ROOT / f"cohort{i}.parquet")
    # Only use past blocks whose last response is already observable.
    # A block index b uses b-7 .. b-2 (24 h) so the newest anchor
    # precedes the decision by at least four hours.
    for key in "pcb":
        data = (
            pl.scan_parquet(str(ROOT / "cohort*.parquet"))
            .filter(pl.col("block") < 23 * 6 - 2)
            .group_by(key, "a", "g", "block")
            .agg(
                pl.len().alias("count"),
                *[(pl.col("y") == j).sum().alias("s" + str(j)) for j in (1, 2, 3)],
            )
            .collect()
        )
        # Comparable profiles for each item, category or brand, stage and audience.
        groups = [key, "a", "g"]
        data = data.sort(groups + ["block"]).with_columns(
            [
                pl.col(j).cum_sum().over(groups).alias(j)
                for j in ("count", "s1", "s2", "s3")
            ]
        )
        data.write_parquet(ROOT / f"counts-{key}.parquet")
        print("Aggregate", key, len(data))
    tables = {key: pl.read_parquet(ROOT / f"counts-{key}.parquet") for key in "pcb"}
    gallery = {}
    for i in range(64):
        d = (
            pl.read_parquet(ROOT / f"cohort{i}.parquet")
            .filter(pl.col("day").is_in([0, 1, 2, 3, 4, 12, 13, 21, 22]))
            .with_row_index("j")
        )
        t = d["t"].to_numpy()
        u = d["u"].to_numpy()
        x = []
        v = []
        day = d["day"].to_numpy()
        masks = []
        for split, lo, end in zip(SPLITS, [0, 12, 21], [5, 14, 23]):
            mask = (day >= lo) & (day < end)
            masks.append(mask)
            stem = f"data/features/{i:02}/{split}"
            assert np.array_equal(
                t[mask], np.load(stem + "-labels.npy", mmap_mode="r")[:, 1]
            )
            a = np.load(stem + ".npy", mmap_mode="r")
            assert np.array_equal(d["a"].to_numpy()[mask] + 1, a[:, -1, 0])
            x.append(a[:, -2:, :].astype("f"))
            v.append(np.load(f"data/v4/{i:02}-{split}.npy"))
        # d is sorted by customer so place each split into the original positions.
        q = np.zeros((len(d), 2, 35), "f")
        today = np.zeros(len(d))
        for mask, a, b in zip(masks, x, v):
            q[mask] = a
            today[mask] = b[:, 11]
        prev = q[:, -2, 0]
        gap = np.expm1(q[:, -1, 6] * 13)
        assert np.array_equal(prev == 0, d["g"].to_numpy() > 0)
        z = [
            cohort(t, u, h),
            np.column_stack(
                [
                    prev == 0,
                    today > 0,
                    (gap == 0) & (prev > 0),
                    gap < 9.5,
                    gap < 59.5,
                    gap < 299.5,
                    (prev == 2) & (gap < 59.5),
                    (prev == 2) & (gap < 3599.5),
                ]
            ),
        ]
        for key, tab in tables.items():
            by = [key, "a", "g"]

            def totals(offset):
                queries = d.select(
                    *by, "j", (pl.col("block") - offset).alias("block")
                ).sort("block")
                return (
                    queries.join_asof(
                        tab,
                        on="block",
                        by=by,
                        strategy="backward",
                        check_sortedness=False,
                    )
                    .sort("j")
                    .select("count", "s1", "s2", "s3")
                    .fill_null(0)
                    .to_numpy()
                    .astype("f")
                )

            n, c, b, e = (totals(2) - totals(8)).T
            assert np.all(n >= 0) and np.all(n >= c + b + e)
            z.append(
                np.column_stack(
                    [
                        np.log1p(n) / 10,
                        4 * (c + 0.5) / (n + 10),
                        4 * (b + 0.2) / (n + 10),
                        (e + 2) / (n + 10),
                    ]
                )
            )
        z = np.column_stack(z).astype("f2")
        assert np.isfinite(z).all()
        for mask, split in zip(masks, SPLITS):
            target = ROOT / f"{i:02}-{split}.npy"
            if split != "test" and target.exists():
                assert np.array_equal(np.load(target), z[mask])
            else:
                np.save(target, z[mask])
        target = {
            r["id"]: r["events"][-1]["time"] - START
            for r in read(f"data/features/{i:02}/gallery.json")
        }
        for j in np.flatnonzero(masks[-1] & np.isin(t, list(target.values()))):
            key = hashlib.blake2b(
                str(u[j]).encode(), digest_size=6, person=b"Nov19"
            ).hexdigest()
            if target.get(key) == t[j]:
                gallery[key] = z[j].tolist()
        assert all(k in gallery for k in target)
        if i % 8 == 0:
            print("Aligned", i)
    assert len(gallery) == expected_gallery
    save("data/features/gallery-v6.json", gallery)
    save(ROOT / "manifest.json", dict(fields=NAMES, rows=len(gallery)))


if __name__ == "__main__":
    main()
