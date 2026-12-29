from common import read, Path
from training.refit import ROOT, sha
from evaluation.refit import WINDOWS
import numpy as np
import csv


def test_refit_lock():
    lock = read(ROOT / "lock.json")
    assert lock["source"] == sha("training/refit.py")
    assert lock["plan"] == sha(ROOT / "plan.md")
    for name, m in lock["models"].items():
        assert m["sha256"] == sha(ROOT / (name + ".pt"))
        history = read(ROOT / (name + ".json"))
        assert len(history) == 5
        best = max(history, key=lambda row: sum(row["adjusted"][:2]))
        assert all(m[k] == v for k, v in best.items())


def test_refit_scores():
    summary = read("reports/refit.json")
    with open("reports/refit.csv") as f:
        rows = list(csv.DictReader(f))
    for window, (month, split) in WINDOWS.items():
        d = summary[window]
        with np.load(ROOT / (month + "-" + split + ".npz")) as z:
            root = Path("data" if month == "November" else "data/dec/replay/data")
            y = np.concatenate(
                [
                    np.load(root / f"features/{k:02}/{split}-labels.npy")[:, 0]
                    for k in range(64)
                ]
            )
            assert np.array_equal(y, z["y"]) and len(y) == d["n"]
            for key, m in d["models"].items():
                pred = z[key]
                t = np.bincount(y, minlength=4)
                p = np.bincount(pred, minlength=4)
                hit = np.bincount(y[y == pred], minlength=4)
                f = 2 * hit / (t + p)
                assert np.isclose(m["macro"], f.mean()) and np.isclose(
                    m["accuracy"], hit.sum() / len(y)
                )
                assert m["met"] == bool(min(m["accuracy"], m["macro"]) >= 0.9)
                exported = [
                    row
                    for row in rows
                    if row["Window"] == window and row["Model"] == key
                ]
                assert len(exported) == 4
                assert np.allclose([float(r["F1"]) for r in exported], f)
                assert np.array_equal([int(r["FP"]) for r in exported], p - hit)
                assert np.array_equal([int(r["FN"]) for r in exported], t - hit)
