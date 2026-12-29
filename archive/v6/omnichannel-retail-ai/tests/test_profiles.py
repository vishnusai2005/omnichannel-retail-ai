from common import *
from feature_engineering.profiles import visit
from models.horizon import Horizon
import numpy as np, torch


def test_prior_behavior():
    a = np.array([0, 1, 0, 2, 0])
    p = np.array([1, 1, 2, 2, 3])
    u = np.array([5, 5, 5, 5, 6])
    t = np.array([0, 3500, 86400, 86401, 86402])

    def run():
        return visit(u, t, a, p, p, u)

    rows, x = run()
    assert x[2, 4] > 0 and not x[-1, :6].any()
    a[3] = 1
    assert np.array_equal(x[:3], run()[1][:3])


def test_profile_cutoffs():
    import polars as pl
    from feature_engineering.profiles import aggregate

    for k in ["p", "c", "b"]:
        stats = aggregate(k)
        assert not stats.filter(pl.col("day") == 0).height
        subset = (
            pl.scan_parquet("data/v4/base*.parquet")
            .filter((pl.col("day") < 3) & pl.col("ok"))
            .select(pl.len())
            .collect()
            .item()
        )
        assert stats.filter(pl.col("day") == 3)["n"].sum() == subset


def test_extra_rows():
    from training.revised import batches

    for split in SPLITS:
        n = 0
        for x, z, y in batches(split, True, extended=True):
            assert z.shape == (len(y), 40) and torch.isfinite(z).all()
            assert torch.equal(x[:, -1, 4].long() - 1, y[:, 2])
            n += len(y)
        assert n == sum(read("reports/audit.json")["splits"][split])


def test_head_isolation():
    x = torch.ones(6, 8, 35)
    z = torch.ones(6, 40)
    m = Horizon(True).eval()
    for i in [4, 12, 13, 14, 15, 16, 17, 34]:
        other = x.clone()
        other[:, :, i] = 2
        assert torch.equal(m(x, z)[:, :4], m(other, z)[:, :4])
