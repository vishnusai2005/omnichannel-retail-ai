"""Measure development losses after freeze. Diagnostic only, no changes to any fitted object."""

import functools
import operator
import sys

import numpy as np

from common import read, save
from evaluation.v4_freeze import check
from evaluation.v4_policy import apply, scale
from evaluation.v4_study import detail
from feature_engineering.v4_study import NAMES
from training.v4_common import RUN, features, labels


def losses():
    from training.v4_neural import predict, restore

    spec = check()
    mode = spec["loss"]
    run = read(RUN / f"main-{mode}.json")
    history = run["history"]
    n = np.diff([0] + [entry["examples"] for entry in history])
    stats = {
        "loss": mode,
        "average_during_updates": float(
            np.average([q["loss"] for q in history], weights=n)
        ),
    }
    policy = spec["policies"]["V4"]
    m = restore(mode)
    for name in ["valid", "train"]:
        y, s, _ = labels(name)
        p = (
            np.load(RUN / f"main-{mode}-valid.npy")
            if name == "valid"
            else predict(m, "train")
        )
        assert p.shape == (len(y), 4) and np.allclose(p.sum(1), 1.0, atol=2e-5)
        true = p[np.arange(len(p)), y].astype("f8")
        assert (true > 0).all()
        ce = -np.log(true)
        objective = (
            float(
                np.mean(np.asarray(run["class_weights"])[y] * (1.0 - true) ** 1.75 * ce)
            )
            if mode == "focal"
            else float(
                -np.mean(np.log(np.where(y == 3, p[:, 3], p[:, :3].sum(1))))
                - np.mean(np.log(true[y != 3] / p[y != 3, :3].sum(1)))
            )
        )
        a = scale(p, s, policy["temperature"])
        pred, _ = apply(policy, s, a)
        cm = np.bincount(4 * y + pred, minlength=16).reshape(4, 4)
        r = detail(cm)
        stats[name] = {
            "n": len(y),
            "raw_cross_entropy": float(ce.mean()),
            "objective": objective,
            "adjusted_accuracy": r["accuracy"],
            "adjusted_macro_f1": r["f1"],
            "calibrated_cross_entropy": float(-np.log(a[np.arange(len(y)), y]).mean()),
        }
        print(name, stats[name], flush=True)
        del ce, p, a, pred
    check()
    save(RUN / "development-loss.json", stats)


def shuffle(matched=False):
    """Same-stage shuffle on a fixed selection subset. Use no January events or outcomes."""
    import lightgbm as lgb

    model = lgb.Booster(model_file=str(RUN / "gbdt.txt"))
    shards = [1, 3, 5, 7]
    y, s, k = labels("valid", shards)
    assert (k % 2 == 1).all()
    X = np.vstack([features("valid", i) for i in shards])
    assert NAMES == model.feature_name()

    def evaluate(mat):
        prob = model.predict(mat, num_threads=2)
        ce = -np.log(prob[np.arange(len(y)), y])
        return np.array([ce.mean(), ce[X[:, 25] > 0].mean(), ce[y == 1].mean()])

    groups = {
        "Session pace and timing": [*range(4, 15), 46, 47, 48, 57, 58, 59],
        "Visit and action history": [
            15,
            16,
            17,
            18,
            23,
            24,
            *range(25, 37),
            *range(49, 55),
            56,
        ],
        "Repeat interest and comparisons": [19, 20, 21, *range(37, 46), 60, 61],
        "Price context": [1, 22, 55, 77, 78, 79],
        "Product, category and brand rates": list(range(62, 77)),
        "Category and brand codes": [2, 3],
    }
    assert sorted(functools.reduce(operator.iadd, groups.values(), [])) == list(
        range(1, 80)
    )
    rng = np.random.default_rng(4721)
    base = evaluate(X)
    strata = s * 2 + (X[:, 25] > 0) if matched else s
    doc = {
        "n": len(y),
        "selection_shards": shards,
        "columns": ["all", "cold", "actual_cart"],
        "baseline_nll": base.tolist(),
        "groups": {},
    }
    for name, cols in groups.items():
        diffs = []
        for _ in range(3):
            idx = np.arange(len(y))
            for group in np.unique(strata):
                at = np.flatnonzero(strata == group)
                idx[at] = rng.permutation(at)
            q = X.copy()
            q[:, cols] = X[np.ix_(idx, cols)]
            diffs.append(evaluate(q) - base)
        doc["groups"][name] = {
            "delta_nll": np.mean(diffs, axis=0).tolist(),
            "repeats": np.array(diffs).tolist(),
            "fields": [NAMES[i] for i in cols],
        }
        print(name, doc["groups"][name]["delta_nll"], flush=True)
    doc["matched_history"] = matched
    save(RUN / ("matched-shuffle.json" if matched else "december-shuffle.json"), doc)


if __name__ == "__main__":
    {"loss": losses, "shuffle": shuffle, "matched": lambda: shuffle(True)}[
        sys.argv[1]
    ]()
