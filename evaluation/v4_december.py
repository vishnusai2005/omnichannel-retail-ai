"""Recount December selection and calibration once the rule is frozen."""

import csv

import numpy as np

from evaluation.v4_freeze import check
from evaluation.v4_policy import apply, confusion, scale
from evaluation.v4_study import detail
from training.v4_common import RUN, labels


def main():
    spec = check()
    y, s, k = labels("valid")
    np.savez_compressed(RUN / "december.npz", truth=y, stage=s, shard=k)
    raw = np.load(RUN / f"main-{spec['loss']}-valid.npy")
    trees = np.load(RUN / "gbdt-valid.npy")
    with open("reports/hybrid_december.csv", "w", newline="") as fd:
        out = csv.writer(fd)
        out.writerow(
            [
                "Phase",
                "Model",
                "Decisions",
                "Accuracy",
                "Macro F1",
                "Macro precision",
                "Macro recall",
                "Cart recall",
                "Objective",
                "Calibrated log loss",
                "Mean chosen probability",
                "Brier score",
            ]
        )
        for name, rule in spec["policies"].items():
            first = scale(trees if name == "LightGBM" else raw, s, rule["temperature"])
            other = (
                scale(trees, s, rule["second_temperature"])
                if name == "Hybrid"
                else None
            )
            p, conf = apply(rule, s, first, other)
            if name == "Hybrid":
                w = np.asarray(rule["mix"])[s, None]
                prob = w * first + (1 - w) * other
            else:
                prob = first
            true = prob[np.arange(len(y)), y]
            brier = 1.0 - 2 * true + (prob**2).sum(1)
            for role, mask in [("calibration", k % 2 == 0), ("selection", k % 2 == 1)]:
                score = detail(confusion(y[mask], p[mask]))
                objective = (
                    score["accuracy"]
                    + score["f1"]
                    - 2 * max(0, spec["cart_recall_floor"] - score["cart_recall"])
                )
                assert abs(rule[role]["objective"] - objective) < 1e-12
                out.writerow(
                    [
                        role,
                        name,
                        int(mask.sum()),
                        score["accuracy"],
                        score["f1"],
                        score["precision"],
                        score["recall"],
                        score["cart_recall"],
                        objective,
                        -np.log(true[mask]).mean(),
                        conf[mask].mean(),
                        brier[mask].mean(),
                    ]
                )


if __name__ == "__main__":
    main()
