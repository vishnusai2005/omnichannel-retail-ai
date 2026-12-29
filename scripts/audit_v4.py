"""Independent label calculation and deletion test, including simultaneous peers."""

import sys
import numpy as np
import polars as pl
from common import H, DAY, read, save
from feature_engineering.v4_source import RANGES, full, DATA, RUN
from feature_engineering.v4_prior import lookup, rates
from feature_engineering.v4_study import add_keys, encode, FEATURES, NAMES


def verify(test=False):
    roles = ["test"] if test else ["train", "valid"]
    rng = np.random.default_rng(2387)
    stats = {
        role: dict(
            n=0,
            history_checks=0,
            simultaneous=0,
            last_end=0,
            first=2**31,
            days=set(),
            products=set(),
        )
        for role in roles
    }
    prior = {role: lookup("train" if role == "train" else "refresh") for role in roles}
    for k in range(64):
        d = add_keys(full(k, test))
        events = d.select("u", "t", "a", "seq").with_row_index("i")
        first = (
            events.unique(["u", "t"], keep="first", maintain_order=True)
            .with_columns(
                pl.col("a").shift(-1).over("u").alias("future"),
                pl.col("t").shift(-1).over("u").alias("next_time"),
            )
            .select("u", "t", "future", "next_time")
        )
        arrays = [d[c].to_numpy() for c in FEATURES]
        u, t = arrays[:2]
        for role in roles:
            lo, hi = RANGES[role]
            s = stats[role]
            check = (
                events.filter(pl.col("t").is_between(lo, hi, closed="left"))
                .with_columns(
                    (pl.col("t") // DAY).alias("day"),
                    (pl.col("t") == pl.col("t").shift(1).over("u"))
                    .fill_null(False)
                    .alias("peer"),
                )
                .unique(["u", "day", "a"], keep="first", maintain_order=True)
                .join(first, on=["u", "t"], how="left", maintain_order="left")
                .with_columns(
                    pl.when(pl.col("next_time") <= pl.col("t") + H)
                    .then("future")
                    .otherwise(3)
                    .alias("y"),
                    pl.min_horizontal("next_time", pl.col("t") + H).alias("end"),
                )
            )
            prefix = DATA / f"{role}-{k:02}"
            with np.load(str(prefix) + ".npz") as bundle:
                for col in ["seq", "t", "y", "end"]:
                    assert np.array_equal(check[col].to_numpy(), bundle[col]), (
                        role,
                        k,
                        col,
                    )
                prod = bundle["p"]
                lengths = bundle["length"]
                ends = lengths.cumsum(dtype="i8")
            z = np.load(str(prefix) + "-z.npy", mmap_mode="r")
            tokens = np.load(str(prefix) + "-tokens.npy", mmap_mode="r")
            assert len(tokens) == ends[-1]
            last = tokens[ends - 1].astype("i8")
            recovered = last[:, 1] + 65536 * (
                last[:, 2] ^ ((last[:, 1] * 40503) % 65536)
            )
            assert np.array_equal(prod, recovered)
            assert np.array_equal(z[:, 0], check["a"].to_numpy())
            assert np.all(last[:, 0] == z[:, 0] + 1)
            assert np.array_equal(lengths == 1, z[:, 25] == 1)
            assert np.all(last[:, -1] == 0)
            s["products"].update(np.unique(prod).tolist())
            s["first"] = min(s["first"], check["t"].min())
            s["last_end"] = max(s["last_end"], check["end"].max())
            s["days"].update(check["day"].unique().to_list())
            s["n"] += len(z)
            problem = check["peer"].to_numpy()
            s["simultaneous"] += int(problem.sum())
            inds = np.unique(
                np.r_[
                    rng.choice(len(z), 16, replace=False), np.flatnonzero(problem)[:6]
                ]
            )
            anchor = check["i"].to_numpy()[inds].astype("i8")
            hist = d[anchor]
            # Rebuild each shopper with only events strictly earlier than the anchor.
            for i, j in zip(inds, anchor):
                start = np.searchsorted(u, u[j], side="left")
                earlier = np.arange(start, j)
                ids = np.r_[earlier[t[earlier] < t[j]], j]
                a, b, c = encode(*(a[ids] for a in arrays), np.array([len(ids) - 1]))
                assert np.array_equal(a[0], z[i, :62])
                assert np.array_equal(b, tokens[ends[i] - int(lengths[i]) : ends[i]])
                assert c[0] == min(len(ids), 32)
                assert (b[:-1, -1] > 0).all()
            expected = rates(hist, prior[role])
            med = expected[:, -3]
            expected[:, -2] = np.divide(
                hist["price"].to_numpy(),
                med,
                out=np.full(len(med), -1.0, dtype="f"),
                where=med > 0,
            ).clip(-1, 100)
            assert np.allclose(z[inds, 62:], expected)
            s["history_checks"] += len(inds)
        if k % 8 == 7:
            print(k, {name: s["n"] for name, s in stats.items()}, flush=True)
    for role, s in stats.items():
        prods = np.array(sorted(s.pop("products")), dtype="i8")
        slots, counts = np.unique(prods % 4096, return_counts=True)
        s["distinct_products"] = len(prods)
        s["v3_slots"] = len(slots)
        s["v3_products_sharing_slot"] = int(counts[counts > 1].sum())
        s["v4_unique_pairs"] = len(
            set(zip(prods % 65536, (prods // 65536) ^ ((prods * 40503) % 65536)))
        )
        assert s["distinct_products"] == s["v4_unique_pairs"]
        s["days"] = sorted(s["days"])
        lo, hi = RANGES[role]
        assert s["days"] == list(range(lo // DAY, hi // DAY)) and s["last_end"] < hi + H
    save(RUN / ("audit-test.json" if test else "audit-development.json"), stats)


if __name__ == "__main__":
    verify("test" in sys.argv)
