"""Fit action-conditional probabilities and cost rules only on even December shards."""

import sys
import numpy as np
from scipy.special import softmax, logsumexp
from scipy.optimize import minimize_scalar
from common import save
from training.v4_common import RUN, labels

CART_FLOOR = 0.31


def confusion(y, p):
    return np.bincount(y.astype("i8") * 4 + p, minlength=16).reshape(4, 4)


def metrics(c):
    tp = c.diagonal(axis1=-1, axis2=-2)
    actual = c.sum(-1)
    called = c.sum(-2)
    return np.stack(
        [
            tp.sum(-1) / c.sum((-1, -2)).clip(1),
            (2 * tp / (actual + called).clip(1)).mean(-1),
            tp[..., 1] / actual[..., 1].clip(1),
        ],
        -1,
    )


def quality(c):
    s = metrics(c)
    return s[..., 0] + s[..., 1] - 2 * np.maximum(0, CART_FLOOR - s[..., 2])


def temperature(p, y, s):
    values = []
    for i in range(3):
        z = np.log(p[s == i].astype("f8").clip(1.0e-12))
        target = y[s == i]
        truth = z[np.arange(len(z)), target]

        def nll(inv):
            return np.mean(logsumexp(z * inv, axis=1) - truth * inv)

        values.append(
            float(1 / minimize_scalar(nll, bounds=(0.2, 4.0), method="bounded").x)
        )
    return values


def scale(p, s, T):
    return softmax(np.log(p.clip(1.0e-12)) / np.asarray(T)[s, None], axis=1)


def improve(z, y, start, fixed, steps=(0.25, 0.06, 0.015)):
    b = start.copy()
    for step in steps:
        for j in [1, 2, 3]:
            other = z + b
            other[:, j] = -np.inf
            best_other = other.argmax(1)
            margin = other.max(1) - z[:, j]
            choices = b[j] + np.arange(-10, 11) * step
            ix = np.searchsorted(choices, margin, side="right")
            counts = np.bincount(
                ix * 16 + 4 * y + best_other, minlength=22 * 16
            ).reshape(22, 4, 4)
            transfer = counts.cumsum(0)[:-1]
            cms = fixed + counts.sum(0) - transfer
            cms[:, :, j] += transfer.sum(2)
            winner = int(np.argmax(quality(cms) - 1.0e-10 * abs(choices)))
            b[j] = choices[winner]
    return b, confusion(y, (z + b).argmax(1))


def fit_rule(y, s, a, b=None):
    mix = np.ones(3)
    if b is not None:
        mix[:] = 0.5
    shifts = np.zeros((3, 4))
    groups = []
    for i in range(3):
        mask = s == i
        groups.append(
            (y[mask].astype("i8"), a[mask], b[mask] if b is not None else None)
        )
    cms = [
        confusion(y0, (pa if pb is None else pa + pb).argmax(1))
        for y0, pa, pb in groups
    ]
    for pass_id in range(2):
        for i, (yy, pa, pb) in enumerate(groups):
            fixed = sum(cms) - cms[i]
            best = -np.inf
            candidates = (
                [1.0] if b is None else sorted(set([mix[i], *np.linspace(0, 1, 11)]))
            )
            for w in candidates:
                p = pa if pb is None else w * pa + (1 - w) * pb
                delta, c = improve(
                    np.log(p.clip(1.0e-12)),
                    yy,
                    shifts[i],
                    fixed,
                    (0.25, 0.06, 0.015) if pass_id == 0 else (0.06, 0.015),
                )
                score = float(quality(c + fixed)) - 1e-10 * abs(w - 0.5)
                if score > best:
                    best = score
                    chosen = (w, delta, c)
            mix[i], shifts[i], cms[i] = chosen
    if metrics(sum(cms))[2] < CART_FLOOR:
        # A final monotone global shift ensures the floor on calibration only.
        p = a if b is None else a * mix[s, None] + b * (1 - mix[s, None])
        z = np.log(p.clip(1.0e-12)) + shifts[s]
        margin = z[:, [0, 2, 3]].max(1) - z[:, 1]
        shifts[:, 1] += max(0, float(np.quantile(margin[y == 1], CART_FLOOR)) + 0.00001)
    return {
        "multipliers": np.exp(shifts).tolist(),
        "mix": mix.tolist() if b is not None else None,
    }


def apply(rule, s, a, b=None):
    if b is not None:
        alpha = np.array(rule["mix"])[s, None]
        a = alpha * a + (1 - alpha) * b
    assert np.allclose(a.sum(1), 1.0, atol=2.0e-5)
    p = (a * np.array(rule["multipliers"])[s]).argmax(1)
    return p, a[np.arange(len(p)), p]


def fit(y, s, k, p, other=None):
    cal = k % 2 == 0
    T = temperature(p[cal], y[cal], s[cal])
    a = scale(p, s, T)
    b = None
    if other is not None:
        T2 = temperature(other[cal], y[cal], s[cal])
        b = scale(other, s, T2)
    params = fit_rule(y[cal], s[cal], a[cal], None if b is None else b[cal])
    selected, _ = apply(params, s, a, b)
    stats = {}
    for name, m in [("calibration", cal), ("selection", ~cal)]:
        c = confusion(y[m], selected[m])
        stats[name] = dict(
            zip(["accuracy", "macro_f1", "cart_recall"], metrics(c).tolist())
        )
        stats[name]["objective"] = float(quality(c))
    assert stats["calibration"]["cart_recall"] >= CART_FLOOR - 1.0e-6
    return dict(
        **params,
        temperature=T,
        second_temperature=T2 if other is not None else None,
        **stats,
    )


def pilots():
    y, s, k = labels("valid", range(4))
    candidates = {}
    for name in ("multi", "focal"):
        p = np.load(RUN / f"pilot-{name}-valid.npy")
        rule = fit(y, s, k, p)
        candidates[name] = rule
        print(name, rule["selection"], flush=True)
    pick = max(candidates, key=lambda name: candidates[name]["selection"]["objective"])
    save(RUN / "pilots.json", {"selected": pick, "candidates": candidates})
    print("Selected", pick, flush=True)


if __name__ == "__main__":
    pilots()
