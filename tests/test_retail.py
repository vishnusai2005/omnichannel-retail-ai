import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from common import read
from feature_engineering.retail import DAY, SPLIT, H
from training.retail import NETS, OUT, ROOT, STORES, sha


def test_source_lock_and_selection():
    lock = read(OUT / "locked.json")
    assert all(sha(f) == h for f, h in lock["files"].items())
    for store in STORES:
        info = lock["stores"][store]
        assert info == read(OUT / store / "fit.json")
        assert info["archive"] == sha(Path("data") / store / "events.zip")
        for name in NETS:
            selected = info["models"][name]
            assert selected["sha256"] == sha(OUT / store / (name + ".pt"))
            history = read(OUT / store / (name + ".json"))
            assert len(history) == 5
            assert (
                max(history, key=lambda h: sum(h["adjusted"][:2]))["epoch"]
                == selected["epoch"]
            )


def test_time_boundaries_and_replication():
    for store in STORES:
        root = ROOT / store
        verified = read(OUT / f"{store}-verified.json")
        assert verified["replayed"] == 1152
        stop = 0
        for split in SPLIT:
            earliest = 10**18
            last = 0
            count = 0
            for k in range(32):
                with np.load(root / f"{split}-{k}.npz") as d:
                    y, t, end = d["y"], d["t"], d["end"]
                    count += len(y)
                    assert ((t < end) & (end <= t + H)).all()
                    assert np.all(end[y == 3] == t[y == 3] + H)
                    earliest = min(earliest, int(t.min()))
                    last = max(last, int(t.max()) + H)
            assert count == verified["labels"][split]
            assert earliest > stop
            stop = last
        assert stop < (read(root / "audit.json")["last"] + 1) * DAY


def test_retail_metrics_and_csv():
    with open("reports/retail.csv") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 96
    for store in STORES:
        data = read("reports/retail.json")[store]
        source = np.concatenate(
            [np.load(ROOT / store / f"test-{k}.npz")["y"] for k in range(32)]
        )
        with np.load(OUT / store / "scores.npz") as scores:
            y = scores["truth"]
            assert len(y) == data["n"] and np.array_equal(y, source)
            assert len(data["models"]) == 12
            for name, m in data["models"].items():
                p = scores[name]
                cm = np.zeros((4, 4), dtype=int)
                np.add.at(cm, (y, p), 1)
                assert cm.tolist() == m["matrix"]
                per = 2 * np.diag(cm) / (cm.sum(0) + cm.sum(1))
                assert np.isclose((y == p).mean(), m["accuracy"]) and np.isclose(
                    per.mean(), m["macro"]
                )
                assert m["passes"] == bool(min(per.mean(), (y == p).mean()) > 0.90)
                subset = [r for r in rows if r["Study"] == store and r["Model"] == name]
                assert len(subset) == 4
                assert np.allclose(per, [float(r["F1"]) for r in subset])
                assert np.array_equal(
                    cm.sum(0) - np.diag(cm), [int(r["FP"]) for r in subset]
                )
                assert np.array_equal(
                    cm.sum(1) - np.diag(cm), [int(r["FN"]) for r in subset]
                )
            assert np.isclose(
                f1_score(scores["original"], scores["Context"], average="macro"),
                data["timing"]["old_order"]["macro"],
            )


def test_validation_signal_availability():
    from evaluation.retail_availability import count

    audit = read("reports/retail_availability.json")
    for store in STORES:
        assert audit[store] == count(store)
        all_rows = audit[store]["all"]["n"]
        assert all_rows == read(OUT / store / "fit.json")["v"]
        for row in audit[store].values():
            assert 0 <= row["recent"] <= row["earlier"]
            assert row["earlier"] + row["later_only"] <= row["n"]
