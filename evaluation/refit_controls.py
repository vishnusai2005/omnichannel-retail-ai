"""Supplement the new period with all remaining frozen November controls."""

from common import read, Path
from evaluation.refit import publish, ROOT, read_part
from evaluation.repeat import digest
from evaluation.transfer import infer, report
import numpy as np


def run():
    path = ROOT / "December-val.npz"
    with np.load(path) as old:
        arrays = dict(old)
    summary = read("reports/refit.json")
    controls = summary["Dec 13–14"]["models"]
    x, a, y = [
        np.concatenate(v)
        for v in zip(
            *(read_part(Path("data/dec/replay/data"), k, "val") for k in range(64))
        )
    ]
    assert np.array_equal(arrays["y"], y)
    for name, h in read("experiments/transfer/frozen.json")["sha256"].items():
        assert digest(name) == h
        if name == "A-v6":
            continue
        p = infer(name, x, a).argmax(1)
        if name in arrays:
            assert np.array_equal(arrays[name], p)
        arrays[name] = p
        r = report(y, p)
        r["met"] = bool(min(r["accuracy"], r["macro"]) >= 0.90)
        print(name, r["accuracy"], r["macro"], flush=True)
        controls[name] = r
    assert all(set(d["models"]) == set(controls) for d in summary.values())
    np.savez_compressed(ROOT / "supplement.npz", **arrays)
    (ROOT / "supplement.npz").replace(path)
    publish(summary)


if __name__ == "__main__":
    run()
