"""Unit checks exercise time boundaries separately from actual measured scores."""

import csv

import numpy as np
import torch

from common import DAY, read
from feature_engineering.history import FIELDS, ROOTS, SOURCES, derive
from training.history import ROOT, TRAIN, VALID, model, sha


def test_future_changes_do_not_change_history():
    # The fourth record has the same timestamp as the third but a later position.
    prior = [
        np.array(x)
        for x in (
            [2, 2, 2, 3],
            [-DAY, -DAY + 15, -5, -3],
            [0, 1, 0, 2],
            [5, 5, 7, 7],
            [8, 8, 9, 8],
        )
    ]
    current = [
        np.array(x)
        for x in (
            [2, 2, 2, 2, 3],
            [0, DAY, DAY + 1, DAY + 1, DAY + 2],
            [0, 1, 0, 1, 2],
            [7, 7, 7, 7, 5],
            [9, 9, 9, 9, 8],
            [12.0, 13.0, 13.0, 12.0, 13.0],
            [1, 2, 2, 2, 1],
        )
    ]
    idx = np.array([0, 2])
    cut = derive(*prior, *(r[:3] for r in current), idx)
    np.testing.assert_array_equal(cut, derive(*prior, *current, idx))
    current[2][3] = 2
    current[3][3] = 17
    current[5][3] = 10_000.0
    np.testing.assert_array_equal(cut, derive(*prior, *current, idx))
    assert cut[0, 0] == 1 and cut[0, 9] > 0 and cut[0, 14] > 0
    assert cut[0, 15] == 0.5 and cut[0, 17] == 0
    assert cut[0, 29] == -1 and cut[1, 39] == 1


def test_separation_and_lock():
    lock = read(ROOT / "lock.json")
    assert all(sha(k) == v for k, v in lock["files"].items())
    assert len(FIELDS) == 40
    for key, m in lock["models"].items():
        assert sha(ROOT / (key + ".pt")) == m["sha256"]
        assert (
            m["epoch"]
            == max(read(ROOT / (key + ".json")), key=lambda e: sum(e["adjusted"][:2]))[
                "epoch"
            ]
        )
        net = model(key == "Expanded")
        net.load_state_dict(
            torch.load(ROOT / (key + ".pt"), weights_only=True, map_location="cpu")
        )
        assert torch.all(net.extra[64:] == float(key == "Expanded"))
    times = []
    for blocks in (TRAIN, VALID, [("jan", "test")]):
        start, end = [], []
        for month, split in blocks:
            offset = SOURCES[month][1]
            for k in range(64):
                y, t, f = np.load(
                    ROOTS[month] / f"features/{k:02}/{split}-labels.npy"
                ).T
                assert np.all((t <= f) & (f <= t + 7 * DAY)) and np.all(
                    f[y == 3] == t[y == 3] + 7 * DAY
                )
                start.append(t.min() + offset)
                end.append(f.max() + offset)
        times.append((min(start), max(end)))
    assert times[0][1] < times[1][0] and times[1][1] < times[2][0]


def test_january_scores():
    report = read("reports/history.json")
    assert report["lock"] == sha(ROOT / "lock.json")
    with open("reports/history.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 * len(report["models"]) == 88
    with np.load(ROOT / "jan.npz") as z:
        y = np.concatenate(
            [
                np.load(ROOTS["jan"] / f"features/{k:02}/test-labels.npy")[:, 0]
                for k in range(64)
            ]
        )
        assert len(y) == report["n"] == read(ROOT / "recount.json")["n"]
        assert np.array_equal(y, z["y"])
        assert np.array_equal(z["A-majority"], np.zeros_like(y))
        for name, d in report["models"].items():
            p = z[name]
            m = np.zeros((4, 4), dtype=np.int64)
            np.add.at(m, (y, p), 1)
            f = 2 * np.diag(m) / (m.sum(1) + m.sum(0))
            assert m.tolist() == d["matrix"] and np.isclose(
                m.trace() / len(y), d["accuracy"]
            )
            assert np.isclose(f.mean(), d["macro"])
            assert (min(d["accuracy"], d["macro"]) > 0.90) == d["passes"]
            part = [r for r in rows if r["Model"] == name]
            assert np.allclose(f, [float(r["F1"]) for r in part])
            assert np.array_equal(m.sum(0) - np.diag(m), [int(r["FP"]) for r in part])
            assert np.array_equal(m.sum(1) - np.diag(m), [int(r["FN"]) for r in part])
