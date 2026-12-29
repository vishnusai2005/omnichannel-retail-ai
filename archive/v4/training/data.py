import numpy as np, torch
from common import *
from feature_engineering.build import SIM

BATCH = 4096


def stream(split, sim, epoch=None, limit=64):
    rng = np.random.default_rng(303 + (epoch or 0))
    ids = np.arange(limit)
    if epoch is not None:
        rng.shuffle(ids)
    left = None
    for k in ids:
        f = f"data/features/{k:02}/{split}"
        g = f"data/simulated/{k:02}-{split}"
        x = np.load(f + ".npy")
        labels = np.load(f + "-labels.npy")
        y = np.column_stack([labels[:, 0], np.load(g + "-labels.npy")]).astype("i8")
        if sim:
            x[:, :, SIM] = np.load(g + ".npy")
        else:
            y[:, 1:] = -1
        if epoch is not None:
            order = rng.permutation(len(x))
            x = x[order]
            y = y[order]
        if left is not None:
            x = np.concatenate((left[0], x))
            y = np.concatenate((left[1], y))
        n = len(x) // BATCH * BATCH
        for i in range(0, n, BATCH):
            yield torch.from_numpy(x[i : i + BATCH]), torch.from_numpy(y[i : i + BATCH])
        left = (x[n:].copy(), y[n:].copy())
    if left is not None and len(left[0]):
        yield torch.from_numpy(left[0]), torch.from_numpy(left[1])


def labels(split):
    return np.concatenate(
        [
            np.column_stack(
                [
                    np.load(f"data/features/{k:02}/{split}-labels.npy")[:, 0],
                    np.load(f"data/simulated/{k:02}-{split}-labels.npy"),
                ]
            )
            for k in range(64)
        ]
    )
