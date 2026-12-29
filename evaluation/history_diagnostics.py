"""Post-selection stress test. Shuffle entire groups within the same start action."""

import numpy as np

from common import read, save
from evaluation.cart import matrix, metrics
from evaluation.history import apply, load
from training.history import ROOT, VALID, model, pack, predict

FAMILIES = {
    "Previous calendar month": (64, 82),
    "Last seven days": (82, 86),
    "Recent item and category activity": (86, 89),
    "Browsing speed and item changes": (89, 93),
    "Timing, session and price": (93, 104),
    "All additional inputs": (64, 104),
}


def main():
    entry = read(ROOT / "lock.json")["models"]["Expanded"]
    net = load(model(), ROOT / "Expanded.pt", entry["sha256"])
    x, a, y = pack(VALID)
    s = x[:, -1, 0].astype(int) - 1

    def measure(aux):
        z = predict(net, x, aux)
        mat = matrix(y, apply(z, s, entry))
        return np.r_[metrics(mat)[:2], 2 * np.diag(mat) / (mat.sum(1) + mat.sum(0))]

    baseline = measure(a)
    assert np.allclose(baseline[[0, 1, 3]], entry["adjusted"])
    output = {}
    temp = a.copy()
    for key, (lo, hi) in FAMILIES.items():
        results = []
        for repeat in range(3):
            rng = np.random.default_rng(701 + repeat)
            perm = np.arange(len(y))
            for i in range(3):
                idx = np.where(s == i)[0]
                perm[idx] = rng.permutation(idx)
            temp[:, lo:hi] = a[perm, lo:hi]
            results.append(baseline - measure(temp))
            temp[:, lo:hi] = a[:, lo:hi]
        output[key] = dict(
            mean=np.mean(results, axis=0).tolist(), runs=np.array(results).tolist()
        )
        print(key, output[key]["mean"], flush=True)
        save(
            "reports/history_diagnostics.json",
            dict(
                n=len(y),
                metrics=[
                    "Accuracy",
                    "Macro F1",
                    "View F1",
                    "Cart F1",
                    "Purchase F1",
                    "Inactive F1",
                ],
                baseline=baseline.tolist(),
                deltas=output,
            ),
        )


if __name__ == "__main__":
    main()
