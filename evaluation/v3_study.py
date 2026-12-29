"""Score the preselected Transformer V3. Evaluation never updates weights or rules."""

import csv
import gc
import sys

import numpy as np
import torch

from common import ACTIONS, DAY, read, save
from feature_engineering.v3_study import OUT, START, STUDY
from training.v3_study import (
    DEVICE,
    digest,
    get_model,
    load,
    losses,
    matrix,
    predict,
    result,
)


def measure(y, p):
    cm = matrix(y, p)
    stats = result(cm)
    stats.update(n=len(y), counts=cm.tolist(), classes=[])
    for i, label in enumerate(ACTIONS):
        tp, actual, called = map(int, [cm[i, i], cm[i].sum(), cm[:, i].sum()])
        stats["classes"].append(
            {
                "label": label,
                "support": actual,
                "correct": tp,
                "fp": called - tp,
                "fn": actual - tp,
                "precision": tp / max(1, called),
                "recall": tp / max(1, actual),
                "f1": 2 * tp / max(1, actual + called),
            }
        )
    return stats


def restore(reference=False):
    doc = read(STUDY / "locked.json")
    assert all(digest(f) == h for f, h in doc["hashes"].items())
    assert digest(doc["checkpoint"]) == doc["sha256"]
    info = doc["selection"]
    cfg = info["config"].copy()
    path = doc["checkpoint"]
    if reference:
        path = "checkpoints/A-v3.pt"
        cfg.update(encoding="legacy", dropout=0.12)
    model = get_model(cfg)
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True), strict=True
    )
    return model.eval().to(DEVICE), cfg, info


def predict_labels(z, s, info):
    entry = info["best"]
    raw = z.argmax(1)
    adj = (z.astype("f8") + np.asarray(entry["offsets"])[s]).argmax(1)
    return raw, adj if entry["rule"] == "adjusted" else raw


def inspect_split(split):
    m, cfg, info = restore()
    d = load(split)
    z = predict(m, d, cfg)
    y, s = d["y"], d["s"]
    weights = np.array(info["weights"])
    raw, p = predict_labels(z, s, info)
    masks = {split: np.ones(len(y), bool)}
    if split == "valid":
        masks = {
            "calibration": d["shard"] % 2 == 0,
            "validation": d["shard"] % 2 == 1,
            "combined": np.ones(len(y), bool),
        }
    records = {}
    for name, mask in masks.items():
        score = measure(y[mask], p[mask])
        records[name] = {
            **score,
            **losses(y[mask], z[mask], weights),
            "raw": measure(y[mask], raw[mask]),
        }
        if name == "validation":
            best = info["best"]
            assert np.isclose(best["valid"]["loss"], records[name]["loss"], atol=1e-5)
            for k, v in best[best["rule"]].items():
                assert np.isclose(v, score[k], atol=0.00005)
        print(
            name,
            score["n"],
            score["accuracy"],
            score["f1"],
            records[name]["loss"],
            flush=True,
        )
    return records


def bootstrap(y, chosen, ref, b):
    draws = np.random.default_rng(209).multinomial(64, np.full(64, 1 / 64), 2000)

    def estimates(p):
        c = np.bincount(16 * b.astype(int) + 4 * y + p, minlength=1024).reshape(64, 16)
        cm = (draws @ c).reshape(-1, 4, 4)
        tp = cm.diagonal(axis1=1, axis2=2)
        recall = tp / cm.sum(2)
        precision = tp / cm.sum(1).clip(1)
        f1 = 2 * tp / (cm.sum(1) + cm.sum(2))
        return np.column_stack(
            (
                tp.sum(1) / cm.sum((1, 2)),
                precision.mean(1),
                recall.mean(1),
                f1.mean(1),
                f1[:, 1],
            )
        )

    a = estimates(chosen)
    return {
        key: dict(
            zip(
                ["accuracy", "precision", "recall", "f1", "cart"],
                np.percentile(arr, [2.5, 97.5], axis=0).T.tolist(),
            )
        )
        for key, arr in [("chosen", a), ("gain", a - estimates(ref))]
    }


def test():
    m, cfg, info = restore()
    d = load("test")
    y, s = d["y"], d["s"]
    z = predict(m, d, cfg)
    raw, p = predict_labels(z, s, info)
    weights = np.array(info["weights"])
    m0, cfg0, _ = restore(True)
    ref = predict(m0, d, cfg0).argmax(1)
    day = (d["t"] - START["jan"]) // DAY + 1
    earlier = d["x"][:, -2, 0] > 0
    first = (~earlier) & (d["z"][:, 8] == 0)
    assert np.array_equal(np.unique(day), np.arange(8, 15))
    assert d["end"].max() < START["jan"] + 21 * DAY
    assert read(STUDY / "audit-jan.json")["forecasts"] == len(y)
    # No customer identities stored in the reproducibility file.
    np.savez_compressed(
        STUDY / "predictions.npz",
        y=y.astype("i1"),
        original=d["original"],
        stage=s,
        logits=z,
        raw=raw.astype("i1"),
        prediction=p.astype("i1"),
        reference=ref.astype("i1"),
        day=day.astype("i1"),
        bucket=d["shard"],
        no_prior=first,
    )
    tested = measure(y, p)
    by_day = {str(i): measure(y[day == i], p[day == i]) for i in range(8, 15)}
    groups = {
        "no_prior": first,
        "prior": ~first,
        "after_view": s == 0,
        "after_cart": s == 1,
        "after_purchase": s == 2,
    }
    ci = bootstrap(y, p, ref, d["shard"])
    scores = {
        **read(STUDY / "development.json"),
        "test": {**tested, **losses(y, z, weights)},
        "raw": measure(y, raw),
        "original_v3": measure(y, ref),
        "file_order": measure(d["original"], p),
        "changed": int((d["original"] != y).sum()),
        "passed": bool(tested["accuracy"] >= 0.85 and tested["f1"] >= 0.8),
        "intervals": ci,
        "days": by_day,
        "groups": {k: measure(y[g], p[g]) for k, g in groups.items()},
        "inputs": {m: read(OUT / f"{m}.json") for m in ["nov", "dec", "jan"]},
        "audit": {m: read(STUDY / f"audit-{m}.json") for m in ["nov", "dec", "jan"]},
        "run": info["config"],
        "model_sha256": digest(read(STUDY / "locked.json")["checkpoint"]),
        "decision": info["best"]["rule"],
        "epoch": info["best"]["epoch"],
        "seed": read(STUDY / "locked.json")["seed"],
    }
    save("reports/transformer_v3.json", scores)
    with open("reports/transformer_v3.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Sample",
                "Forecasts",
                "Accuracy",
                "Macro precision",
                "Macro recall",
                "Macro F1",
                "Cross entropy",
                "Weighted cross entropy",
                "Class",
                "Actual",
                "TP",
                "FP",
                "FN",
                "Precision",
                "Recall",
                "F1",
                *["Predicted " + c for c in ACTIONS],
            ]
        )
        for name, stats in (
            [
                (k, scores[k])
                for k in [
                    "train",
                    "calibration",
                    "validation",
                    "combined",
                    "test",
                    "raw",
                    "original_v3",
                    "file_order",
                ]
            ]
            + [("Jan " + k, v) for k, v in by_day.items()]
            + list(scores["groups"].items())
        ):
            for c, row in zip(stats["classes"], stats["counts"]):
                w.writerow(
                    [
                        name,
                        *[
                            stats.get(k, "")
                            for k in [
                                "n",
                                "accuracy",
                                "precision",
                                "recall",
                                "f1",
                                "loss",
                                "weighted_loss",
                            ]
                        ],
                        *[
                            c[k]
                            for k in [
                                "label",
                                "support",
                                "correct",
                                "fp",
                                "fn",
                                "precision",
                                "recall",
                                "f1",
                            ]
                        ],
                        *row,
                    ]
                )
    print("Final V3", scores["run"], scores["decision"], scores["test"], flush=True)


def monitoring():
    with open("reports/v3_training.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Run",
                "Optimizer",
                "Peak LR",
                "Batch",
                "Epoch limit",
                "Schedule",
                "Dropout",
                "Weight decay",
                "Class power",
                "Encoding",
                "Epoch",
                "LR start",
                "LR end",
                "Online weighted train loss",
                "Validation loss",
                "Weighted validation loss",
                "Rule",
                "Accuracy",
                "Macro precision",
                "Macro recall",
                "Macro F1",
                "Cart F1",
                "Best epoch",
            ]
        )
        for file in sorted(STUDY.glob("screen-*.json")) + sorted(
            STUDY.glob("refit-*.json")
        ):
            data = read(file)
            for e in data["history"]:
                for rule in ["raw", "adjusted"]:
                    w.writerow(
                        [
                            file.stem,
                            *[
                                data["config"][k]
                                for k in [
                                    "optimizer",
                                    "rate",
                                    "batch",
                                    "epochs",
                                    "schedule",
                                    "dropout",
                                    "decay",
                                    "power",
                                    "encoding",
                                ]
                            ],
                            e["epoch"],
                            e["lr_first"],
                            e["lr_last"],
                            e["train_weighted_loss"],
                            e["valid"]["loss"],
                            e["valid"]["weighted_loss"],
                            rule,
                            *[
                                e[rule][k]
                                for k in [
                                    "accuracy",
                                    "precision",
                                    "recall",
                                    "f1",
                                    "cart",
                                ]
                            ],
                            e["epoch"] == data["best"]["epoch"],
                        ]
                    )


if __name__ == "__main__":
    if sys.argv[1] == "development":
        scores = inspect_split("train")
        gc.collect()
        scores.update(inspect_split("valid"))
        save(STUDY / "development.json", scores)
        monitoring()
    elif sys.argv[1] == "test":
        test()
