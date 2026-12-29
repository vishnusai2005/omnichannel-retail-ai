"""Descriptive slices of the locked test results. No subsequent fitting."""

from common import *
import numpy as np
from training.data import labels
from training.run import score


def details():
    models = read("reports/selection.json")
    y = labels("test")[:, 0]
    seen = []
    action = []
    for k in range(64):
        x = np.load(f"data/features/{k:02}/test.npy", mmap_mode="r")
        seen.append((x[:, :, 0] > 0).sum(1))
        action.append(x[:, -1, 0].astype(int) - 1)
    seen = np.concatenate(seen)
    action = np.concatenate(action)
    masks = {
        "First recorded event": seen == 1,
        "Two to seven events": (seen > 1) & (seen < 8),
        "At least eight events": seen == 8,
    }
    for i, k in enumerate(
        ["After a view", "After a cart addition", "After a purchase"]
    ):
        masks[k] = action == i
    out = {}
    for key in ["A-full", "A-v3", "A-v4", models["A"], models["A"] + "_gru"]:
        pred = np.load("experiments/v6/" + key + ".npz")
        out[key] = {}
        for label, mask in masks.items():
            a = y[mask]
            p = pred["action"][mask]
            out[key][label] = dict(
                count=len(p),
                correct=int((p == a).sum()),
                accuracy=float((p == a).mean()),
                macro_f1=score(a, p, 4),
                inactive_rate=float((a == 3).mean()),
            )
        assert sum(r["count"] for r in list(out[key].values())[:3]) == len(y)
    save("reports/slices.json", out)


if __name__ == "__main__":
    details()
