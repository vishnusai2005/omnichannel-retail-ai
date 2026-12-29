from common import *
from training.data import stream
import numpy as np, torch


def test_every_anchor():
    audit = read("reports/audit.json")
    for split, lo, hi, end in zip(SPLITS, [0, 12, 21], [5, 14, 23], [12, 21, 30]):
        n = 0
        for k in range(64):
            f = f"data/features/{k:02}/{split}"
            y, t, h = np.load(f + "-labels.npy").T
            sim = np.load(f"data/simulated/{k:02}-{split}-labels.npy")
            assert np.all(
                (t >= lo * DAY)
                & (t < hi * DAY)
                & (h >= t)
                & (h <= t + H)
                & (h < end * DAY)
            )
            assert (h[y == 3] == t[y == 3] + H).all()
            assert np.array_equal(y == 3, sim[:, 0] == -1)
            z = np.load(f + ".npy", mmap_mode="r")
            assert z.shape == (len(y), 8, 35) and (z[:, -1, 0] > 0).all()
            assert not z[:, :, [4, 12, 13, 14, 15, 16, 17, 34]].any()
            n += len(y)
        assert n == sum(audit["splits"][split])


def test_ablation():
    from models.network import build

    z = torch.ones(3, 8, 35)
    for name, idx in [
        ("A-full", 4),
        ("B-no_inventory", 12),
        ("B-no_promo", 16),
        ("B-no_time", 6),
        ("B-no_behavior", 19),
        ("B-no_channel", 4),
        ("B-order", 5),
    ]:
        m = build(name).eval()
        x = z.clone()
        x[:, :, idx] = 2
        with torch.no_grad():
            assert torch.equal(m(x), m(z))
