"""Retrospective gallery lookup, built only after all decisions are locked. Never an input."""

from common import *
import numpy as np


def export():
    assert Path("experiments/v4/locked.json").is_file()
    lookup = {}
    for k in range(64):
        x = np.load(f"data/features/{k:02}/test.npy", mmap_mode="r")
        labels = np.load(f"data/features/{k:02}/test-labels.npy")
        sim = np.load(f"data/simulated/{k:02}-test-labels.npy")
        for row in read(f"data/features/{k:02}/gallery.json"):
            seq = np.array(row["x"], dtype="f2")
            seq[:, [4, 12, 13, 14, 15, 16, 17, 34]] = 0
            idx = np.flatnonzero(labels[:, 1] == row["events"][-1]["time"] - START)
            jj = [j for j in idx if np.array_equal(x[j], seq)]
            assert len(jj) == 1
            j = jj[0]
            a, t, h = map(int, labels[j])
            lookup[row["id"]] = dict(
                action=ACTIONS[a],
                seconds=h - t,
                simulated_channel=CHANNELS[int(sim[j, 0])] if a != 3 else None,
            )
    assert len(lookup) == 768
    save("reports/outcomes.json", lookup)


if __name__ == "__main__":
    export()
