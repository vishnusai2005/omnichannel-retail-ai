"""Recalculate the reported F1 scores from the archived decisions, then check served files."""

import csv
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from sklearn.metrics import f1_score
from training.data import labels
from common import read


def check():
    truth = labels("test")
    active = truth[:, 1] >= 0
    online = truth[active, 2] != 2
    dest, cur = truth[active, 1:].T
    base = "http://127.0.0.1:8765/"
    models = read("reports/metrics.json")
    assert json.load(urlopen(base + "model/metrics"))["metrics"] == models
    assert (
        urlopen(base + "export").read() == Path("reports/comparison.csv").read_bytes()
    )
    assert (
        len(list(csv.DictReader(open("reports/comparison.csv")))) == len(models) == 31
    )
    for doc in ["report", "paper", "presentation"]:
        assert (
            urlopen(base + "study/" + doc).read()
            == Path(f"docs/{doc}.pdf").read_bytes()
        )
    assert (
        urlopen(base + "presentation.html").read()
        == Path("docs/presentation.html").read_bytes()
    )
    for model in models:
        name = model["name"]
        with np.load("experiments/v6/" + name + ".npz") as pred:

            def compare(key, target, reported, average="macro"):
                value = f1_score(target, pred[key], average=average, zero_division=0)
                assert abs(value - reported) < 1e-7, (name, key, reported, value)

            compare("action", truth[:, 0], model["action"]["macro_f1"])
            compare("decision", truth[:, 0], model["action_policy"]["macro_f1"])
            assert np.isclose(
                (truth[:, 0] == pred["action"]).mean(), model["action"]["accuracy"]
            )
            for idx in range(4):
                assert (
                    abs(
                        f1_score(
                            truth[:, 0] == idx, pred["action"] == idx, zero_division=0
                        )
                        - model["action"]["per_class"][idx]
                    )
                    < 1e-7
                )
            if name.startswith("B"):
                compare("channel", dest, model["channel"]["macro_f1"])
                compare("all", dest != cur, model["switch"]["all"]["f1"], "binary")
                compare(
                    "online_store",
                    dest[online] == 2,
                    model["switch"]["online_store"]["f1"],
                    "binary",
                )
    print(
        "Recalculated F1 for all 31 evaluations. Live metrics, CSV, slides and all three PDFs match local files."
    )


if __name__ == "__main__":
    check()
