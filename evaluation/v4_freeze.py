"""Freeze both models and every adjustment before permitting the January replay."""

from pathlib import Path
import numpy as np

from common import read, save
from evaluation.v4_policy import fit, CART_FLOOR
from training.v4_common import RUN, digest, labels

FILES = [
    "feature_engineering/v4_source.py",
    "feature_engineering/v4_prior.py",
    "feature_engineering/v4_study.py",
    "models/v4_hybrid.py",
    "training/v4_neural.py",
    "training/v4_common.py",
    "training/v4_gbdt.py",
    "evaluation/v4_policy.py",
    "evaluation/v4_freeze.py",
    "evaluation/v4_study.py",
    "scripts/audit_v4.py",
    "experiments/v3_study/locked.json",
    "experiments/v3_study/predictions.npz",
    "experiments/v3_study/refit-E.pt",
]


def paths(loss):
    return FILES + [
        str(RUN / f)
        for f in [
            "plan.md",
            "priors.json",
            "development-inputs.json",
            "audit-development.json",
            "scaler.json",
            "pilots.json",
            f"main-{loss}.pt",
            f"main-{loss}.json",
            f"main-{loss}-valid.npy",
            "gbdt.txt",
            "gbdt.json",
            "gbdt-valid.npy",
        ]
    ]


def check():
    spec = read(RUN / "locked.json")
    for f, h in spec["hashes"].items():
        if digest(f) != h:
            raise ValueError(f"Changed after freeze: {f}")
    return spec


def freeze():
    assert not (RUN / "locked.json").exists()
    loss = read(RUN / "pilots.json")["selected"]
    files = {f: digest(f) for f in paths(loss)}
    y, s, k = labels("valid")
    assert len(y) == 951223 and (k % 2 == 0).sum() == 475884
    hist = read(RUN / f"main-{loss}.json")
    assert (
        hist["history"][-1]["examples"]
        == hist["train_n"]
        == read(RUN / "audit-development.json")["train"]["n"]
    )
    a = np.load(RUN / f"main-{loss}-valid.npy")
    b = np.load(RUN / "gbdt-valid.npy")
    assert len(y) == len(a) == len(b)
    policies = {}
    for name, x, other in [("V4", a, None), ("LightGBM", b, None), ("Hybrid", a, b)]:
        rules = fit(y, s, k, x, other)
        policies[name] = rules
        print(name, rules["selection"], rules["mix"], flush=True)
    best = max(policies, key=lambda name: policies[name]["selection"]["objective"])
    spec = dict(
        hashes=files,
        selected=best,
        policies=policies,
        loss=loss,
        cart_recall_floor=CART_FLOOR,
        calibration_shards="even",
        selection_shards="odd",
    )
    assert all(digest(f) == h for f, h in files.items())
    save(RUN / "locked.json", spec)
    print("Frozen. December choice", best, flush=True)


if __name__ == "__main__":
    freeze()
