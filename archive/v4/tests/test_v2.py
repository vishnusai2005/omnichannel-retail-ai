from common import *
from feature_engineering.enrich import customer, history
import numpy as np, torch
from models.revised import Revised


def test_block_prefix():
    # Neither later blocks nor events in the same block are available to a decision.
    keys = np.array([129, 130, 131, 132, 135, 136, 257])
    counts = np.column_stack([np.arange(1, 8)] * 4)
    for replacement in [0, 900]:
        counts[4:] = replacement
        totals = np.vstack([np.zeros(4), counts.cumsum(0)])
        assert (
            history(keys, totals, np.array([1]), np.array([7 * 21600 + 213]))[0][0] == 7
        )
        assert history(keys, totals, np.array([2]), np.array([16]))[0][0] == 0


def test_person_prefix():
    u = np.array([1, 1, 1, 2])
    t = np.array([0, 1, 2, 3], np.int32)
    actions = np.array([0, 1, 2, 0], np.int32)
    p = np.array([100, 100, 200, 100])
    sess = u.astype("uint64")
    r, f = customer(u, t, actions, p, sess)
    assert r.tolist() == [0, 1, 2, 3] and f[-1, 3] == 0 and f[1, 3] > 0
    actions[2] = 1
    p[2] = 100
    _, changed = customer(u, t, actions, p, sess)
    assert np.array_equal(f[:2], changed[:2])


def test_mask_and_target():
    from training.revised import objective

    x = torch.ones(2, 8, 35)
    z = torch.zeros(2, 16)
    with torch.no_grad():
        for name, idx in [
            ("inventory", 12),
            ("promo", 16),
            ("time", 6),
            ("behavior", 22),
            ("channel", 4),
        ]:
            m = Revised(True, name).eval()
            a = x.clone()
            a[:, :, idx] = 2
            assert torch.equal(m(a, z), m(x, z))
        m = Revised(False).eval()
        a = x.clone()
        a[:, :, [4, 12, 13, 14, 15, 16, 17, 34]] = 2
        assert torch.equal(m(x, z), m(a, z))
        y = torch.tensor([[3, -1, 1], [2, 0, 1]])
        scores = torch.randn(2, 7)
        w = torch.ones(4)
        ref = objective(scores, y, w)
        scores[0, 4:] = torch.randn(3) * 100
        assert torch.equal(ref, objective(scores, y, w))


def test_shard_alignment():
    from training.revised import batches

    for name in SPLITS:
        n = 0
        for x, z, y in batches(name, True):
            assert len(x) == len(z) == len(y)
            assert torch.isfinite(z).all()
            assert torch.equal(x[:, -1, 4].long() - 1, y[:, 2])
            n += len(x)
        assert n == sum(read("reports/audit.json")["splits"][name])
