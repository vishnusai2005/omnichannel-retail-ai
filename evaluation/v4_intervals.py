"""Descriptive uncertainty for the entire fixed confidence grid. No policy selection."""

import csv

import numpy as np

from common import read
from evaluation.v4_freeze import check
from training.v4_common import RUN


def main():
    check()
    result = read("reports/hybrid.json")
    draws = np.random.default_rng(1046).multinomial(64, np.ones(64) / 64, 2000)
    with (
        np.load(RUN / "predictions.npz") as scores,
        open("reports/hybrid_uncertainty.csv", "w", newline="") as fd,
    ):
        y = scores["truth"]
        k = scores["shard"].astype("i8")
        full = draws @ np.bincount(k, minlength=64)
        writer = csv.writer(fd)
        writer.writerow(
            [
                "Model",
                "Threshold",
                "Coverage low",
                "Coverage high",
                "Accuracy low",
                "Accuracy high",
                "Macro F1 low",
                "Macro F1 high",
                "All carts retained and correct",
            ]
        )
        for name, points in result["curves"].items():
            code = k * 16 + y * 4 + scores[name]
            conf = scores[name + "_confidence"]
            for row in points:
                t = row["threshold"]
                m = np.bincount(code[conf >= t], minlength=64 * 16).reshape(64, 16)
                assert m.sum() == row["n"]
                if not row["n"]:
                    writer.writerow([name, t, 0, 0, None, None, None, None, 0])
                    continue
                assert m.sum(0).reshape(4, 4).tolist() == row["confusion"]
                c = (draws @ m).reshape(-1, 4, 4)
                tp = c.diagonal(axis1=1, axis2=2)
                size = c.sum((1, 2))
                keep = size > 0
                acc = tp.sum(1)[keep] / size[keep]
                f1 = (2 * tp / (c.sum(1) + c.sum(2)).clip(1)).mean(1)[keep]
                vals = [
                    float(v)
                    for x in [size / full, acc, f1]
                    for v in np.percentile(x, [2.5, 97.5])
                ]
                writer.writerow(
                    [name, t, *vals, row["confusion"][1][1] / (y == 1).sum()]
                )


if __name__ == "__main__":
    main()
