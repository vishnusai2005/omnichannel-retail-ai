import numpy as np
from common import *


def load(split):
    assert split in ("train", "val")
    return np.concatenate(
        [np.load(f"data/features/{i:02}/{split}-labels.npy") for i in range(64)]
    )[:, 0]


def summarize(path):
    y = load("val")
    train = load("train")
    w = np.bincount(train) / np.bincount(y)
    for p in sorted(Path(path).glob("A-*.npy")):
        x = np.load(p)

        def report(o):
            cm = np.bincount(y * 4 + (x + o).argmax(1), minlength=16).reshape(4, 4)

            def scores(c):
                f = 2 * c.diagonal() / (c.sum(1) + c.sum(0))
                return [np.trace(c) / c.sum(), f.mean(), *f]

            return " ".join(f"{v:.4f}" for v in scores(cm) + scores(cm * w[:, None]))

        print(p.name, report(0))


if __name__ == "__main__":
    summarize("experiments/v6")
