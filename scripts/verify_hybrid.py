"""Portable check of both freezes, decisions, subgroups and all threshold tables. Needs NumPy only."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "experiments/v4_hybrid"
OLD = ROOT / "experiments/v3_study"


def read(path):
    return json.loads(path.read_text())


def cm(y, p):
    return np.bincount(4 * y.astype("i8") + p, minlength=16).reshape(4, 4)


def compare(matrix, record):
    total = matrix.sum()
    assert int(total) == record["n"]
    assert record["support"] == matrix.sum(1).tolist()
    if not total:
        assert all(
            record[k] is None
            for k in ["accuracy", "precision", "recall", "f1", "cart_recall"]
        )
        return
    assert matrix.tolist() == record["confusion"]
    tp = np.diag(matrix)
    p = tp / np.maximum(1, matrix.sum(0))
    r = tp / np.maximum(1, matrix.sum(1))
    f = 2 * tp / np.maximum(1, matrix.sum(0) + matrix.sum(1))
    for k, v in [
        ("accuracy", tp.sum() / total),
        ("precision", p.mean()),
        ("recall", r.mean()),
        ("f1", f.mean()),
        ("class_f1", f),
        ("cart_recall", r[1]),
    ]:
        assert np.allclose(record[k], v, atol=1e-12, rtol=0), k


def softmax(z):
    num = np.exp(z - z.max(axis=1, keepdims=True))
    return num / num.sum(axis=1, keepdims=True)


def calibrated(raw, T, s):
    return softmax(np.log(np.maximum(1e-12, raw)) / np.array(T)[s, None])


def verify_december(lock):
    with np.load(RUN / "december.npz") as dec:
        y, s, k = dec["truth"], dec["stage"], dec["shard"]
    assert len(y) == 951223 and (k % 2 == 0).sum() == 475884
    with (ROOT / "reports/hybrid_december.csv").open() as fd:
        table = {(q["Model"], q["Phase"]): q for q in csv.DictReader(fd)}
    assert len(table) == 6
    a = np.load(RUN / ("main-" + lock["loss"] + "-valid.npy"))
    b = np.load(RUN / "gbdt-valid.npy")
    for name, rule in lock["policies"].items():
        prob = calibrated(b if name == "LightGBM" else a, rule["temperature"], s)
        if name == "Hybrid":
            alpha = np.array(rule["mix"])[s, None]
            prob = alpha * prob + (1 - alpha) * calibrated(
                b, rule["second_temperature"], s
            )
        pred = (prob * np.array(rule["multipliers"])[s]).argmax(1)
        conf = prob[np.arange(len(y)), pred]
        true = prob[np.arange(len(y)), y]
        sqerr = np.sum((prob - np.eye(4)[y]) ** 2, axis=1)
        for tag, mask in [("calibration", k % 2 == 0), ("selection", k % 2 == 1)]:
            c = cm(y[mask], pred[mask])
            tp = c.diagonal()
            rec = tp / c.sum(1).clip(1)
            prec = tp / c.sum(0).clip(1)
            f1 = (2 * tp / (c.sum(1) + c.sum(0)).clip(1)).mean()
            acc = tp.sum() / c.sum()
            score = acc + f1 - 2 * max(0, lock["cart_recall_floor"] - rec[1])
            assert abs(rule[tag]["objective"] - score) < 1e-12
            assert tag != "calibration" or rec[1] >= lock["cart_recall_floor"]
            actual = table[name, tag]
            for col, value in [
                ("Decisions", c.sum()),
                ("Accuracy", acc),
                ("Macro F1", f1),
                ("Macro precision", prec.mean()),
                ("Macro recall", rec.mean()),
                ("Cart recall", rec[1]),
                ("Objective", score),
                ("Calibrated log loss", -np.log(true[mask]).mean()),
                ("Mean chosen probability", conf[mask].mean()),
                ("Brier score", sqerr[mask].mean()),
            ]:
                assert abs(float(actual[col]) - value) < 1e-12
    print("Reconstructed the six December calibration and selection rows.")


def verify():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    lock = read(RUN / "locked.json")
    v3 = read(OLD / "locked.json")
    for rule in [lock, v3]:
        for file, expected in rule["hashes"].items():
            with (ROOT / file).open("rb") as fd:
                assert hashlib.file_digest(fd, "sha256").hexdigest() == expected, file
    verify_december(lock)
    report = read(ROOT / "reports/hybrid.json")
    assert (
        report["selected"]
        == lock["selected"]
        == max(
            lock["policies"],
            key=lambda k: lock["policies"][k]["selection"]["objective"],
        )
    )
    with (ROOT / "reports/hybrid.csv").open() as fd:
        records = {q["Model"]: q for q in csv.DictReader(fd)}
    with (ROOT / "reports/hybrid_coverage.csv").open() as fd:
        curves = {(q["Model"], float(q["Threshold"])): q for q in csv.DictReader(fd)}
    assert len(records) == 4 and len(curves) == 24
    with (
        np.load(OLD / "predictions.npz") as orig,
        np.load(RUN / "predictions.npz") as export,
    ):
        y, s, cold = export["truth"], export["stage"], export["cold"]
        assert len(y) == 2308236 and cold.sum() == 581144
        for new, old in [
            ("truth", "y"),
            ("stage", "stage"),
            ("cold", "no_prior"),
            ("day", "day"),
            ("shard", "bucket"),
            ("V3", "prediction"),
        ]:
            assert np.array_equal(export[new], orig[old]), new
        net = np.load(RUN / "v4-test.npy", mmap_mode="r")
        tree = np.load(RUN / "gbdt-test.npy", mmap_mode="r")
        for scores in [net, tree]:
            assert scores.shape == (len(y), 4)
            assert np.all(scores >= 0) and np.allclose(scores.sum(1), 1, atol=2e-5)
        for name, row in report["models"].items():
            if name == "V3":
                logits = orig["logits"].astype("f8")
                p = (logits + np.asarray(v3["selection"]["best"]["offsets"])[s]).argmax(
                    1
                )
                probs = softmax(logits)
            else:
                rule = lock["policies"][name]
                probs = calibrated(
                    tree if name == "LightGBM" else net, rule["temperature"], s
                )
                if name == "Hybrid":
                    alpha = np.asarray(rule["mix"])[s, None]
                    probs = probs * alpha + (1 - alpha) * calibrated(
                        tree, rule["second_temperature"], s
                    )
                p = (probs * np.asarray(rule["multipliers"])[s]).argmax(1)
            conf = probs[np.arange(len(y)), p]
            assert np.array_equal(p, export[name])
            assert np.allclose(conf, export[name + "_confidence"], atol=1e-12, rtol=0)
            compare(cm(y, p), row)
            for label, mask in [
                ("cold", cold),
                ("history", ~cold),
                ("after_view", s == 0),
                ("after_cart", s == 1),
                ("after_purchase", s == 2),
            ]:
                compare(cm(y[mask], p[mask]), row["groups"][label])
            for day, d in row["days"].items():
                use = export["day"] == int(day)
                compare(cm(y[use], p[use]), d)

            def verify_row_csv(q, r):
                for key, field in [
                    ("Accuracy", "accuracy"),
                    ("Macro F1", "f1"),
                    ("Macro precision", "precision"),
                    ("Macro recall", "recall"),
                    ("Cart recall", "cart_recall"),
                ]:
                    assert q[key] == ("" if r[field] is None else str(r[field])), key
                for idx, cls in enumerate(["View", "Cart", "Purchase", "Inactive"]):
                    v = r["class_f1"][idx]
                    assert q[cls + " F1"] == ("" if v is None else str(v))
                    if cls + " support" in q:
                        assert int(q[cls + " support"]) == r["support"][idx]

            q = records[name]
            assert int(q["N"]) == len(y)
            verify_row_csv(q, row)
            for field, group, measure in [
                ("Cold accuracy", "cold", "accuracy"),
                ("Cold macro F1", "cold", "f1"),
                ("After cart macro F1", "after_cart", "f1"),
                ("After purchase macro F1", "after_purchase", "f1"),
            ]:
                assert float(q[field]) == row["groups"][group][measure]
            for t, r in zip(
                [0.50, 0.60, 0.70, 0.80, 0.85, 0.90],
                report["curves"][name],
                strict=True,
            ):
                keep = conf >= t
                assert r["threshold"] == t and r["coverage"] == keep.mean()
                compare(cm(y[keep], p[keep]), r)
                record = curves[name, t]
                verify_row_csv(record, r)
                assert (
                    int(record["Count"]) == r["n"]
                    and float(record["Coverage"]) == r["coverage"]
                )
            print(
                f"{name:<10} n={len(y):,} accuracy={row['accuracy']:.6%} macro F1={row['f1']:.6%}"
            )
    print("Both locks, every prediction, group, day, and 24 threshold rows agree.")


if __name__ == "__main__":
    verify()
