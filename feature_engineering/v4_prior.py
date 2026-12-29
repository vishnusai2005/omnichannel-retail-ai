"""Seven-day target summaries: only completely mature decisions, with explicit as-of dates."""

import numpy as np
import polars as pl
from common import DAY, H, save, read
from feature_engineering.v4_source import DATA, RUN, NOV, RANGES, full

CUTOFF = {"train": RANGES["train"][0], "refresh": RANGES["valid"][0]}


def anchors(d, start, stop):
    u, t, a = [d[k].to_numpy() for k in ("u", "t", "a")]
    ix = (
        d.select("u", "t", "a")
        .with_row_index("i")
        .filter(pl.col("t").is_between(start, stop, closed="left"))
        .with_columns((pl.col("t") // DAY).alias("day"))
        .unique(["u", "day", "a"], keep="first", maintain_order=True)["i"]
        .to_numpy()
        .astype("i8")
    )
    pos = ix + 1
    while True:
        safe = np.minimum(pos, len(t) - 1)
        same = (pos < len(t)) & (u[ix] == u[safe]) & (t[ix] == t[safe])
        if not same.any():
            break
        pos[same] += 1
    ok = (pos < len(t)) & (u[ix] == u[safe]) & (t[safe] <= t[ix] + H)
    y = np.where(ok, a[safe], 3).astype("i1")
    end = np.where(ok, t[safe], t[ix] + H)
    assert (end > t[ix]).all() and (end <= t[ix] + H).all()
    return ix, y, end


def count_table(rows, col):
    return rows.group_by(col).agg(
        pl.len().alias("n"),
        (pl.col("a") == 0).sum().alias("views"),
        (pl.col("a") == 1).sum().alias("carts"),
        ((pl.col("a") == 0) & (pl.col("y") == 1)).sum().alias("vc"),
        ((pl.col("a") == 1) & (pl.col("y") == 2)).sum().alias("cp"),
        (pl.col("y") == 3).sum().alias("inactive"),
        ((pl.col("a") == 0) & (pl.col("y") == 3)).sum().alias("exit"),
    )


def median(hist):
    q = (
        hist.sort("c", "price")
        .with_columns(
            pl.col("n").cum_sum().over("c").alias("hi"),
            pl.col("n").sum().over("c").alias("count"),
        )
        .filter(
            (2 * pl.col("hi") >= pl.col("count"))
            & (2 * (pl.col("hi") - pl.col("n")) <= pl.col("count"))
        )
        .group_by("c")
        .agg(pl.col("price").mean().alias("median"))
    )
    return q


def run():
    blocks = {name: {c: [] for c in ["p", "b", "c", "prices"]} for name in CUTOFF}
    meta = {
        name: {"asof": stop, "rows": 0, "last_end": 0, "max_feature_time": 0}
        for name, stop in CUTOFF.items()
    }
    for k in range(64):
        d = full(k).filter(pl.col("t") < CUTOFF["refresh"])
        ix, y, end = anchors(d, NOV, CUTOFF["refresh"] - H)
        r = (
            d[ix]
            .select("p", "c", "b", "t", "a")
            .with_columns(pl.Series("y", y), pl.Series("end", end))
        )
        for name, stop in CUTOFF.items():
            q = r.filter(pl.col("t") < stop - H)
            assert q["end"].max() < stop
            s = meta[name]
            s["rows"] += len(q)
            s["last_end"] = max(s["last_end"], q["end"].max())
            for col in "pbc":
                blocks[name][col].append(count_table(q, col))
            prices = d.filter((pl.col("a") == 0) & (pl.col("t") < stop - H))
            s["max_feature_time"] = max(s["max_feature_time"], prices["t"].max())
            blocks[name]["prices"].append(prices.group_by("c", "price").len("n"))
            if k % 8 == 7:
                for col, ls in blocks[name].items():
                    blocks[name][col] = [
                        pl.concat(ls, how="vertical_relaxed")
                        .group_by(["c", "price"] if col == "prices" else [col])
                        .sum()
                    ]
        if k % 8 == 7:
            print(k, meta, flush=True)
    for name, b in blocks.items():
        totals = b["p"][0].drop("p").sum().row(0, named=True)
        assert totals["n"] == meta[name]["rows"]
        meta[name]["totals"] = totals
        for col in "pbc":
            df = b[col][0]
            assert df["n"].sum() == totals["n"]
            if col == "c":
                df = df.join(median(b["prices"][0]), on="c", how="full", coalesce=True)
            df.sort(col).write_parquet(DATA / f"{name}-{col}.parquet")
    save(RUN / "priors.json", meta)


def lookup(name):
    info = read(RUN / "priors.json")[name]
    assert (
        info["asof"] == CUTOFF[name]
        and max(info["last_end"], info["max_feature_time"]) < info["asof"]
    )
    return info["totals"], {
        c: pl.read_parquet(DATA / f"{name}-{c}.parquet") for c in "pbc"
    }


def rates(anchor, prior):
    totals, tables = prior
    out = []
    for col in "pbc":
        data = (
            anchor.select(col)
            .join(tables[col], on=col, how="left", maintain_order="left")
            .fill_null(0)
        )
        for numerator, denominator, m in [
            ("vc", "views", 32),
            ("cp", "carts", 16),
            ("inactive", "n", 48),
            ("exit", "views", 48),
        ]:
            mean = totals[numerator] / totals[denominator]
            out.append(
                (data[numerator].to_numpy() + m * mean)
                / (data[denominator].to_numpy() + m)
            )
        out.append(np.log1p(data["n"].to_numpy()))
    med = data["median"].to_numpy()
    return np.column_stack(
        out
        + [
            med,
            np.log((1 + anchor["price"].to_numpy()) / (1 + med)),
            (med > 0).astype("f"),
        ]
    ).astype("f")


if __name__ == "__main__":
    run()
