"""Fit small action decision offsets on validation only, leaving probabilities intact."""

import numpy as np
from training.run import score


def fit_policy(y, z):
    # At each step the alternate winner is fixed. Sort the margins once per class.
    offsets = np.zeros(4, "f")
    top = score(y, z.argmax(1), 4)
    initial = top
    for step in [0.1, 0.05]:
        for j in (3, 1, 2):
            values = z + offsets
            values[:, j] = -np.inf
            second = values.argmax(1)
            margins = values[np.arange(len(y)), second] - z[:, j]
            grid = np.arange(-20, 21, dtype="f") * step + offsets[j]
            inds = np.searchsorted(grid, margins, side="right")
            hist = np.bincount(
                inds * 16 + y * 4 + second, minlength=(len(grid) + 1) * 16
            ).reshape(-1, 4, 4)
            moved = hist.cumsum(0)[:-1]
            cm = hist.sum(0) - moved
            cm[:, :, j] += moved.sum(2)
            fs = (
                2
                * np.diagonal(cm, axis1=1, axis2=2)
                / np.maximum(1, cm.sum(1) + cm.sum(2))
            ).mean(1)
            for idx in np.argsort(-fs)[:2]:
                trial = offsets.copy()
                trial[j] = grid[idx]
                f = score(y, (z + trial).argmax(1), 4)
                if f > top:
                    top = f
                    offsets = trial
    return dict(
        offset=offsets.tolist(), validation_argmax=initial, validation_policy=top
    )


if __name__ == "__main__":
    from training.revised import *

    for name in sys.argv[1:]:
        m = load_model(name).to(DEV)
        p, y = infer2(m, "val")
        print(name, fit_policy(y[:, 0], p[:, :4]), flush=True)
