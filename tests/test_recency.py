import numpy as np, torch, polars as pl
from feature_engineering.recency import frontier, cohort, ROOT
from common import *
from models.horizon import factory


def test_excludes_later_and_same_second():
    t = np.array([0, 14, 14, 15])
    u = np.array([42, 100, 200, 110])
    h = frontier(t, u)
    assert h[t].tolist() == [0, 42, 42, 200]
    old = cohort(t, u, h)
    u[2:] = [999990, 30000]
    assert np.array_equal(old[:2], cohort(t, u, frontier(t, u))[:2])


def test_response_windows():
    # Direct recount for each audience on full validation histories.
    base = pl.read_parquet(ROOT / "cohort0.parquet").filter(
        pl.col("day").is_in([12, 13])
    )
    z = np.load(ROOT / "00-val.npy")
    prior = pl.scan_parquet(str(ROOT / "cohort*.parquet"))
    for g in range(3):
        j = np.flatnonzero(base["g"].to_numpy() == g)[0]
        r = base.row(int(j), named=True)
        end = (r["block"] - 1) * 14400
        assert end + 3600 < r["t"]
        d = prior.filter(
            (pl.col("t") >= end - DAY)
            & (pl.col("t") < end)
            & (pl.col("g") == g)
            & (pl.col("a") == r["a"])
            & (pl.col("p") == r["p"])
        ).collect()
        n = len(d)
        assert np.isclose(z[j, 12], np.log1p(n) / 10, atol=0.001)
        assert np.isclose(z[j, 15], ((d["y"] == 3).sum() + 2) / (n + 10), atol=0.001)


def test_action_and_channel_separation():
    m = factory("B-v6").eval()
    x = torch.ones(4, 8, 35)
    extra = torch.ones(4, 64)
    altered = x.clone()
    altered[:, :, [4, 12, 13, 14, 15, 16, 17, 34]] = 0
    assert torch.equal(m(x, extra)[:, :4], m(altered, extra)[:, :4])
    assert torch.equal(m(x, extra)[:, 4:], m(x, extra * 0)[:, 4:])
