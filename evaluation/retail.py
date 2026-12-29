"""Read both training locks, score chronologically and export auditable comparisons."""

import csv

import numpy as np
import torch

from common import ACTIONS, read, save
from evaluation.cart import matrix, metrics
from evaluation.transfer import intervals, report
from feature_engineering.retail import H
from training.retail import (
    DEV,
    NETS,
    OUT,
    ROOT,
    STORES,
    baseline_scores,
    load_data,
    net,
    predict,
    sha,
    stage,
)


def restore(store, key, spec):
    file = OUT / store / (key + ".pt")
    assert sha(file) == spec["sha256"]
    m = net(key)
    m.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return m.eval().to(DEV)


def adjusted(z, s, spec):
    return (z.astype("f8") + np.array(spec["offsets"])[s]).argmax(1)


def check(store, info):
    # Held-out perturbations use validation only. This step changes no choices.
    spec = info["models"]["Context"]
    m = restore(store, "Context", spec)
    d = load_data(store, "validation")
    f = read(ROOT / store / "features.json")["fields"]
    assert len(f) == 64
    s = stage(d)

    def measure(a):
        z = predict(m, d["x"], a)
        return metrics(matrix(d["y"].astype(int), adjusted(z, s, spec)))

    ref = measure(d["z"])
    assert np.allclose(ref, spec["adjusted"])
    if store == "ga4":
        groups = {
            "Checkout and shipping or payment steps": [31, 34, 35, 46, 49, 50],
            "Selections, search and promotions": [29, 30, 32, 33, 44, 45, 47, 48],
            "Device and acquisition": list(range(54, 62)),
            "Engagement and page activity": [
                24,
                25,
                26,
                27,
                28,
                36,
                37,
                38,
                39,
                40,
                41,
                42,
                43,
                51,
                52,
                53,
                62,
            ],
            "Added units": [63],
        }
    else:
        groups = {
            "Removal counts": [37, 52, 57, 62, 63],
            "Timing and session": [54, 55, 56, 60],
            "Removed item and category": [58, 59],
            "Net additions since purchase": [61],
        }
    groups["All additional inputs"] = list(range(24, 64))
    results = {}
    for name, cols in groups.items():
        delta = []
        for seed in [119, 120, 121]:
            rng = np.random.default_rng(seed)
            p = np.arange(len(s))
            for j in range(3):
                pos = np.flatnonzero(s == j)
                p[pos] = rng.permutation(pos)
            a = d["z"].copy()
            a[:, cols] = a[p][:, cols]
            delta.append(ref - measure(a))
        results[name] = dict(
            fields=[f[c] for c in cols],
            mean=np.mean(delta, axis=0).tolist(),
            runs=np.array(delta).tolist(),
        )
        print(store, name, results[name]["mean"], flush=True)
    return results


def score(store, info):
    path = ROOT / store
    src = read(path / "audit.json")
    verify = read(OUT / f"{store}-verified.json")
    features = read(path / "features.json")
    assert src["sha256"] == info["archive"] and verify["labels"] == features["counts"]
    d = load_data(store, "test")
    s = stage(d)
    y = d["y"].astype("i8")
    b = (d["u"] % 64).astype("i8")
    assert len(y) == verify["labels"]["test"]
    assert (d["end"] > d["t"]).all() and (d["end"] <= d["t"] + H).all()
    predictions = {}
    for name, spec in info["models"].items():
        if name in NETS:
            z = predict(restore(store, name, spec), d["x"], d["z"])
        else:
            z = baseline_scores(name, d, spec)
        raw = z.argmax(1)
        if "offsets" in spec:
            predictions[name] = adjusted(z, s, spec)
            predictions[name + " raw"] = raw
        else:
            predictions[name] = raw
    summary = {}
    for name, p in predictions.items():
        r = report(y, p)
        summary[name] = dict(**r, passes=bool(min(r["accuracy"], r["macro"]) > 0.9))
        print(store, name, len(y), r["accuracy"], r["macro"], r["cart"], flush=True)
    full = predictions["Context"]
    ci = {k: intervals(y, predictions[k], full, b) for k in ["Core", "GRU", "Logistic"]}
    same = d["same"]
    untied = ~d["ambiguous"]
    extra = d["z"][:, 24:39].sum(1) > 0
    other = {
        "old_order": report(d["original"].astype("i8"), full),
        "no_same_next": report(y[~same], full[~same]),
        "no_ties": report(y[untied], full[untied]),
    }
    subsets = {
        k: {m: report(y[mask], predictions[m][mask]) for m in ["Context", "Core"]}
        for k, mask in [("extra", extra), ("none", ~extra)]
        if mask.any()
    }
    np.savez_compressed(
        OUT / store / "scores.npz",
        truth=y,
        original=d["original"],
        bucket=b,
        untied=untied,
        same=same,
        **predictions,
    )
    return dict(
        source=src,
        features=features,
        verified=verify,
        models=summary,
        intervals=ci,
        timing=other,
        groups=subsets,
        changed=int((d["original"] != y).sum()),
        simultaneous=int(same.sum()),
        unambiguous=int(untied.sum()),
        n=len(y),
        users=len(np.unique(d["u"])),
        exposed=int(extra.sum()),
    )


def main():
    lock = read(OUT / "locked.json")
    assert all(sha(f) == h for f, h in lock["files"].items())
    summary = {s: score(s, lock["stores"][s]) for s in STORES}
    save("reports/retail.json", summary)
    with open("reports/retail.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Study",
                "Model",
                "N",
                "Accuracy",
                "Macro F1",
                "Both above 90%",
                "Class",
                "Precision",
                "Recall",
                "F1",
                "Support",
                "TP",
                "FP",
                "FN",
                *["Predicted " + k for k in ACTIONS],
            ]
        )
        for s, d in summary.items():
            for name, m in d["models"].items():
                for c, row in zip(m["classes"], m["matrix"]):
                    w.writerow(
                        [
                            s,
                            name,
                            d["n"],
                            m["accuracy"],
                            m["macro"],
                            m["passes"],
                            *c.values(),
                            *row,
                        ]
                    )
    save(
        "reports/retail_diagnostics.json",
        {s: check(s, lock["stores"][s]) for s in STORES},
    )


if __name__ == "__main__":
    main()
