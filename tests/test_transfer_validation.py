"""Check the cached calibration input against inference with the locked weights."""

from common import read
from evaluation.repeat import digest
from training.run import DEV
from training.revised import infer2, load_model
from evaluation.cart import matrix, decide, LOCK
import numpy as np


def test_validation_provenance():
    lock = read(LOCK)
    assert digest("A-v6") == lock["sha256"]["A-v6"]
    z, v = infer2(load_model("A-v6").to(DEV), "val")
    original = np.load("experiments/v6/A-v6.4.npy")
    assert np.allclose(z, original, atol=1e-4, rtol=1e-4)
    s = (
        np.concatenate(
            [
                np.load(f"data/features/{k:02}/val.npy", mmap_mode="r")[:, -1, 0]
                for k in range(64)
            ]
        ).astype(int)
        - 1
    )
    predicted, _ = decide(original, s, lock)
    assert np.array_equal(matrix(v[:, 0], predicted), lock["selected"])
