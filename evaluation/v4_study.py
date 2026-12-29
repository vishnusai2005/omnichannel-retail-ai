"""Identical frozen decisions, fixed grids, probabilities kept distinct from cost adjustments."""

import csv
import sys
from pathlib import Path
import numpy as np
from scipy.special import softmax
from common import read, save, ACTIONS
from training.v4_common import RUN, labels, features
from evaluation.v4_freeze import check
from evaluation.v4_policy import scale, apply, confusion

THRESHOLDS = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90]
ORDER = ["V3", "LightGBM", "V4", "Hybrid"]


def detail(c):
    n = int(c.sum())
    if not n:
        return {
            "n": 0,
            "accuracy": None,
            "f1": None,
            "precision": None,
            "recall": None,
            "support": [0] * 4,
            "class_f1": [None] * 4,
            "cart_recall": None,
        }
    count = c.sum(1)
    pred = c.sum(0)
    tp = c.diagonal()
    prec = tp / pred.clip(1)
    rec = tp / count.clip(1)
    f1 = 2 * tp / (pred + count).clip(1)
    return dict(
        n=n,
        accuracy=float(tp.sum() / n),
        precision=float(prec.mean()),
        recall=float(rec.mean()),
        f1=float(f1.mean()),
        support=count.tolist(),
        class_f1=f1.tolist(),
        class_precision=prec.tolist(),
        class_recall=rec.tolist(),
        cart_recall=float(rec[1]),
        confusion=c.tolist(),
    )


def test_model():
    import torch
    from training.v4_neural import restore, predict, DEV

    lock = check()
    m = restore(lock["loss"])
    p = predict(m, "test")
    np.save(RUN / "v4-test.npy", p)
    del m
    if DEV == "mps":
        torch.mps.empty_cache()


def test_tree():
    import lightgbm as lgb

    check()
    tree = lgb.Booster(model_file=str(RUN / "gbdt.txt"))
    scores = []
    for k in range(64):
        scores.append(tree.predict(features("test", k), num_threads=4).astype("f"))
        if k % 16 == 15:
            print("test trees", k, flush=True)
    np.save(RUN / "gbdt-test.npy", np.vstack(scores))


def select_table(y, p, conf):
    points = []
    for threshold in THRESHOLDS:
        good = conf >= threshold
        m = detail(confusion(y[good], p[good]))
        points.append({"threshold": threshold, "coverage": m["n"] / len(y), **m})
    return points


def intervals(y, p, base, k):
    resample = np.random.default_rng(1046).multinomial(64, np.ones(64) / 64, 2000)

    def group(pred):
        counts = np.bincount(
            k.astype("i8") * 16 + y * 4 + pred, minlength=64 * 16
        ).reshape(64, 16)
        c = (resample @ counts).reshape(-1, 4, 4)
        n = c.sum(2)
        tp = c.diagonal(axis1=1, axis2=2)
        return np.column_stack(
            (
                tp.sum(1) / n.sum(1),
                (2 * tp / (n + c.sum(1)).clip(1)).mean(1),
                tp[:, 1] / n[:, 1],
            )
        )

    diff = group(p) - group(base)
    return dict(
        zip(
            ["accuracy", "f1", "cart_recall"],
            np.percentile(diff, [2.5, 97.5], axis=0).T.tolist(),
        )
    )


def report():
    spec = check()
    y, s, k = labels("test")
    cold = np.concatenate([features("test", i)[:, 25] > 0 for i in range(64)])
    with np.load("experiments/v3_study/predictions.npz") as frozen:
        assert len(y) == 2308236 and np.array_equal(y, frozen["y"])
        assert np.array_equal(s, frozen["stage"]) and np.array_equal(
            k, frozen["bucket"]
        )
        assert np.array_equal(cold, frozen["no_prior"]) and int(cold.sum()) == 581144
        base = frozen["prediction"]
        v3_conf = softmax(frozen["logits"].astype("f8"), axis=1)[
            np.arange(len(y)), base
        ]
        day = frozen["day"]
    A = np.load(RUN / "v4-test.npy")
    B = np.load(RUN / "gbdt-test.npy")
    outputs = {}
    curves = {}
    export = {}
    for name in ORDER:
        if name == "V3":
            p, conf = base, v3_conf
        else:
            rule = spec["policies"][name]
            q = scale(B if name == "LightGBM" else A, s, rule["temperature"])
            other = (
                scale(B, s, rule["second_temperature"]) if name == "Hybrid" else None
            )
            p, conf = apply(rule, s, q, other)
        assert (
            len(conf) == len(y)
            and np.isfinite(conf).all()
            and conf.min() >= 0
            and conf.max() <= 1.0
        )
        m = detail(confusion(y, p))
        groups = {
            "cold": cold,
            "history": ~cold,
            "after_view": s == 0,
            "after_cart": s == 1,
            "after_purchase": s == 2,
        }
        m["groups"] = {
            g: detail(confusion(y[mask], p[mask])) for g, mask in groups.items()
        }
        m["days"] = {
            str(i): detail(confusion(y[day == i], p[day == i])) for i in range(8, 15)
        }
        m["intervals_vs_v3"] = intervals(y, p, base, k)
        m["passed"] = m["accuracy"] >= 0.85 and m["f1"] >= 0.80
        outputs[name] = m
        curves[name] = select_table(y, p, conf)
        export[name] = p.astype("i1")
        export[name + "_confidence"] = conf
        print(name, m["accuracy"], m["f1"], m["cart_recall"], flush=True)
    assert (
        outputs["V3"]["confusion"]
        == read("reports/transformer_v3.json")["test"]["counts"]
    )
    np.savez_compressed(
        RUN / "predictions.npz", truth=y, stage=s, day=day, shard=k, cold=cold, **export
    )
    save(
        "reports/hybrid.json",
        {"selected": spec["selected"], "models": outputs, "curves": curves},
    )
    with open("reports/hybrid.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Model",
                "N",
                "Accuracy",
                "Macro F1",
                "Macro precision",
                "Macro recall",
                *[v + " F1" for v in ACTIONS],
                "Cart recall",
                "Cold accuracy",
                "Cold macro F1",
                "After cart macro F1",
                "After purchase macro F1",
            ]
        )
        for name, m in outputs.items():
            g = m["groups"]
            w.writerow(
                [
                    name,
                    m["n"],
                    m["accuracy"],
                    m["f1"],
                    m["precision"],
                    m["recall"],
                    *m["class_f1"],
                    m["cart_recall"],
                    g["cold"]["accuracy"],
                    g["cold"]["f1"],
                    g["after_cart"]["f1"],
                    g["after_purchase"]["f1"],
                ]
            )
    with open("reports/hybrid_coverage.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Model",
                "Threshold",
                "Coverage",
                "Count",
                "Accuracy",
                "Macro F1",
                "Macro precision",
                "Macro recall",
                "Cart recall",
                *[v + " F1" for v in ACTIONS],
                *[v + " support" for v in ACTIONS],
            ]
        )
        for name, rows in curves.items():
            for m in rows:
                w.writerow(
                    [
                        name,
                        *[
                            m[k]
                            for k in [
                                "threshold",
                                "coverage",
                                "n",
                                "accuracy",
                                "f1",
                                "precision",
                                "recall",
                                "cart_recall",
                            ]
                        ],
                        *m["class_f1"],
                        *m["support"],
                    ]
                )


if __name__ == "__main__":
    {"tree": test_tree, "net": test_model, "report": report}[sys.argv[1]]()
