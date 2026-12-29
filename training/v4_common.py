from pathlib import Path
import hashlib
import numpy as np
from feature_engineering.v4_source import DATA, RUN
from common import read, save


def digest(file):
    with Path(file).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stem(split, k):
    if split == "test" and not (RUN / "locked.json").is_file():
        raise RuntimeError("Holdout sealed")
    return str(DATA / f"{split}-{k:02}")


def metadata(split, k):
    with np.load(stem(split, k) + ".npz") as d:
        y = d["y"]
        lens = d["length"]
    return y, lens


def features(split, k):
    return np.load(stem(split, k) + "-z.npy", mmap_mode="r")


def labels(split, shards=range(64)):
    pieces = []
    for i in shards:
        y, _ = metadata(split, i)
        stage = features(split, i)[:, 0].astype("i1")
        pieces.append(np.column_stack((y, stage, np.full_like(y, i))))
    return np.vstack(pieces).T


def normalizer():
    total = 0
    s = np.zeros(80)
    sq = np.zeros(80)
    freq = np.zeros(4, dtype=int)
    for k in range(64):
        z = transform(features("train", k))
        s += z.sum(0, dtype="f8")
        sq += (z * z).sum(0, dtype="f8")
        total += len(z)
        freq += np.bincount(metadata("train", k)[0], minlength=4)
    avg = s / total
    sd = np.sqrt(np.maximum(1.0e-6, sq / total - avg * avg))
    save(
        RUN / "scaler.json",
        {"mean": avg.tolist(), "sd": sd.tolist(), "counts": freq.tolist(), "n": total},
    )
    print(total, freq, flush=True)


def transform(x):
    z = x.copy()
    cols = [
        9,
        10,
        15,
        16,
        18,
        19,
        20,
        21,
        22,
        26,
        27,
        28,
        29,
        30,
        31,
        41,
        42,
        43,
        44,
        45,
        46,
        47,
        48,
        49,
        50,
        51,
        58,
        60,
        61,
        77,
        78,
    ]
    z[:, cols] = np.log1p(z[:, cols].clip(0))
    # Category and brand are represented by the embedding path.
    z[:, 2:4] = 0
    return z


if __name__ == "__main__":
    normalizer()
