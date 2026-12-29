"""Post-process only. No modification to trained weights or non-cart ranking."""

import hashlib
import numpy as np
from scipy.special import logsumexp, expit
from common import Path, read, save

LOCK = Path("experiments/transfer/frozen.json")


def evidence(z):
    z = z.astype("f8")
    return z[:, 1] - logsumexp(z[:, [0, 2, 3]], axis=1)


def risk(z, stage, rule):
    w, b = np.asarray(rule["calibration"])[stage].T
    return expit(evidence(z) * w + b)


def decide(z, stage, rule):
    p = risk(z, stage, rule)
    other = np.array([0, 2, 3])[z[:, [0, 2, 3]].argmax(1)]
    return np.where(p >= rule["cutoff"], 1, other), p


def matrix(y, d):
    return np.bincount(4 * y + d, minlength=16).reshape(4, 4)


def metrics(m):
    tp = np.diagonal(m, axis1=-2, axis2=-1)
    f = 2 * tp / np.maximum(1, m.sum(-1) + m.sum(-2))
    return np.stack((tp.sum(-1) / m.sum((-1, -2)), f.mean(-1), f[..., 1]), axis=-1)


def fit():
    from sklearn.linear_model import LogisticRegression
    from evaluation.repeat import digest

    checks = read("experiments/v6/locked.json")
    names = [n for n in read("reports/selection.json")["models"] if n.startswith("A-")]
    hashes = {n: digest(n) for n in names}
    for n, h in hashes.items():
        assert h == read(f"experiments/v6/{n}.policy.json")["sha256"] and h in str(
            checks
        )
    z = np.load("experiments/v6/A-v6.4.npy")
    y = np.concatenate(
        [np.load(f"data/features/{k:02}/val-labels.npy")[:, 0] for k in range(64)]
    )
    s = (
        np.concatenate(
            [
                np.load(f"data/features/{k:02}/val.npy", mmap_mode="r")[:, -1, 0]
                for k in range(64)
            ]
        ).astype(int)
        - 1
    )
    base = matrix(y, z.argmax(1))
    assert (
        abs(
            metrics(base)[1]
            - read("experiments/v6/A-v6.policy.json")["policy"]["validation_argmax"]
        )
        < 1.0e-9
    )
    x = evidence(z)
    c = []
    for j in range(3):
        ok = s == j
        model = LogisticRegression(tol=1e-10).fit(x[ok, None], y[ok] == 1)
        c.append([model.coef_.item(), model.intercept_.item()])
    rule = dict(
        calibration=c,
        sha256=hashes,
        n=len(y),
        raw=base.tolist(),
        plan_sha256=hashlib.sha256(LOCK.with_name("plan.md").read_bytes()).hexdigest(),
    )
    p = risk(z, s, rule)
    other = np.array([0, 2, 3])[z[:, [0, 2, 3]].argmax(1)]
    choices = []
    for k in range(1, 200):
        m = matrix(y, np.where(p >= k / 200, 1, other))
        acc, f, cart = metrics(m)
        if np.all(metrics(m)[:2] >= metrics(base)[:2]):
            choices.append((cart, m[1, 1] - m[:, 1].sum(), k / 200, m.tolist()))
    _, _, rule["cutoff"], rule["selected"] = max(choices)
    for a in [base, np.array(rule["selected"])]:
        print(a, metrics(a))
    print(c, rule["cutoff"])
    if LOCK.exists():
        assert rule == read(LOCK)
    else:
        save(LOCK, rule)


if __name__ == "__main__":
    fit()
