"""Describe event timing on validation only. Future counts never enter a predictor."""

import numpy as np
import polars as pl

from common import save
from feature_engineering.retail_import import ROOT


def count(store):
    ga = store == "ga4"
    codes = [10, 13, 14] if ga else [16]
    result = {
        g: {"n": 0, "earlier": 0, "recent": 0, "later_only": 0}
        for g in ["all", "cart", "purchase"]
    }
    for k in range(32):
        root = ROOT / store
        with np.load(root / f"validation-{k}.npz") as a:
            y = a["y"]
            recent = a["z"][:, [36 + c for c in codes]].sum(1) > 0
            earlier = a["z"][:, [21 + c for c in codes]].sum(1) > 0
            df = pl.DataFrame(
                {name: a[name] for name in ["u", "t", "end"]}
            ).with_row_index("id")
        events = (
            pl.read_parquet(root / f"raw{k}.parquet", columns=["u", "a", "t"])
            .filter(pl.col("a").is_in(codes))
            .select("u", pl.col("t").alias("stamp"))
            .sort("stamp")
        )

        def match(direction, df=df, events=events):
            return (
                df.sort("t")
                .join_asof(
                    events,
                    by="u",
                    left_on="t",
                    right_on="stamp",
                    strategy=direction,
                    allow_exact_matches=False,
                    check_sortedness=False,
                )
                .sort("id")["stamp"]
                .fill_null(-1)
                .to_numpy()
            )

        before = match("backward")
        after = match("forward")
        assert np.array_equal(before >= 0, earlier)
        assert np.array_equal(
            (before >= 0) & (df["t"].to_numpy() - before <= 1_800_000_000), recent
        )
        later_only = (
            ~earlier & (after > df["t"].to_numpy()) & (after < df["end"].to_numpy())
        )
        for group, mask in [("all", y >= 0), ("cart", y == 1), ("purchase", y == 2)]:
            r = result[group]
            r["n"] += int(mask.sum())
            for name, flag in [
                ("earlier", earlier),
                ("recent", recent),
                ("later_only", later_only),
            ]:
                r[name] += int((mask & flag).sum())
    return result


if __name__ == "__main__":
    data = {s: count(s) for s in ["ga4", "cosmetics"]}
    save("reports/retail_availability.json", data)
    print(data)
