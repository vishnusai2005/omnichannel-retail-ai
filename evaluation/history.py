"""Apply sealed decisions to the January replay. No fitting or thresholds here."""

import csv

import numpy as np
import torch

from common import ACTIONS, Path, read, save
from evaluation.cart import decide
from evaluation.repeat import digest
from evaluation.transfer import infer, intervals, report
from models.horizon import factory
from training.history import DEV, ROOT, model, part, predict, sha
from training.refit import NAMES


def load(m, file, stamp):
    assert sha(file) == stamp
    m.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return m.eval().to(DEV)


def apply(scores, stage, entry):
    return (scores + np.asarray(entry["offsets"])[stage]).argmax(1)


def classify(x, a, s, lock):
    predictions = {}
    for name, entry in lock["models"].items():
        m = load(model(name == "Expanded"), ROOT / (name + ".pt"), entry["sha256"])
        z = predict(m, x, a)
        predictions[name + " raw"] = z.argmax(1)
        predictions[name] = apply(z, s, entry)
    previous = Path("experiments/refit")
    for name, entry in read(previous / "lock.json")["models"].items():
        m = load(factory(NAMES[name]), previous / (name + ".pt"), entry["sha256"])
        z = predict(m, x, a[:, :64].copy())
        predictions["Previous " + name + " raw"] = z.argmax(1)
        predictions["Previous " + name] = apply(z, s, entry)
    original = read("experiments/transfer/frozen.json")
    for name, stamp in original["sha256"].items():
        assert digest(name) == stamp
        z = infer(name, x, a)
        predictions[name] = z.argmax(1)
        if name == "A-v6":
            predictions["Joint"] = (
                z
                + np.asarray(
                    read("experiments/targets/locked.json")["offsets"]["Joint"]
                )[s]
            ).argmax(1)
            predictions["Cart review"] = decide(z, s, original)[0]
    return predictions


def run():
    lock = read(ROOT / "lock.json")
    for f, h in lock["files"].items():
        assert sha(f) == h
    n = read(ROOT / "recount.json")["n"]
    records = []
    groups = []
    for k in range(64):
        records.append(part("jan", "test", k))
        groups.append(np.full(len(records[-1][2]), k))
    x, a, y = [np.concatenate(v) for v in zip(*records)]
    del records
    b = np.concatenate(groups)
    assert len(y) == n
    s = x[:, -1, 0].astype(int) - 1
    seen = a[:, 64] > 0
    matched = (a[:, 73:76] > 0).any(1)
    first = x[:, -2, 0] == 0
    preds = classify(x, a, s, lock)
    summary = {}
    for key, p in preds.items():
        d = report(y, p)
        d["passes"] = bool(min(d["accuracy"], d["macro"]) > 0.90)
        summary[key] = d
        print(key, n, d["accuracy"], d["macro"], d["cart"], d["passes"], flush=True)
    main = preds["Expanded"]
    groups = {
        "previous month": seen,
        "no previous month": ~seen,
        "same product": matched,
        "first event this month": first,
        "previous events this month": ~first,
    }
    slices = {
        label: {
            k: report(y[mask], preds[k][mask])
            for k in ("Expanded", "Control", "Previous Transformer")
        }
        for label, mask in groups.items()
    }
    ci = {
        k: intervals(y, preds[k], main, b)
        for k in ("Control", "Previous Transformer", "Previous GRU", "A-v6")
    }
    save(
        "reports/history_features.json",
        {
            m: dict(
                prior=read("data/history/" + m + "/prior.json"),
                **read("data/history/" + m + "/fields.json"),
            )
            for m in ["nov", "dec", "jan"]
        },
    )
    info = read("data/jan/replay/data/processed/jan/prefix.json")
    info["sha256"] = Path("data/jan/jan.sha256").read_text().split()[0]
    np.savez_compressed(
        ROOT / "jan.npz",
        y=y,
        bucket=b,
        seen=seen,
        stage=s,
        first=first,
        matched=matched,
        **preds,
    )
    save(
        "reports/history.json",
        dict(
            n=n,
            models=summary,
            intervals=ci,
            groups=slices,
            source=info,
            lock=sha(ROOT / "lock.json"),
        ),
    )
    with open("reports/history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Period",
                "Model",
                "N",
                "Accuracy",
                "Macro F1",
                "Both >90%",
                "Class",
                "Precision",
                "Recall",
                "F1",
                "Support",
                "TP",
                "FP",
                "FN",
                *["Predicted " + a for a in ACTIONS],
            ]
        )
        for k, m in summary.items():
            for r, row in zip(m["classes"], m["matrix"]):
                w.writerow(
                    [
                        "22-23 Jan 2020",
                        k,
                        n,
                        m["accuracy"],
                        m["macro"],
                        m["passes"],
                        *r.values(),
                        *row,
                    ]
                )


if __name__ == "__main__":
    run()
