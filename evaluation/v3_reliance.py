"""Post-freeze validation checks. Preserve the action and vary one input group at a time."""

import numpy as np

from common import save
from evaluation.v3_study import predict_labels, restore
from training.v3_study import STUDY, load, matrix, predict, result


def main():
    model, cfg, info = restore()
    assert cfg["encoding"] == "history"
    d = load("valid")
    retained = d["shard"] % 2 == 1
    d = {k: v[retained] for k, v in d.items()}

    def score():
        z = predict(model, d, cfg)
        _, p = predict_labels(z, d["s"], info)
        return result(matrix(d["y"], p))

    baseline = score()
    out = {"base": baseline, "n": len(d["s"]), "permutation": {}}
    for label, cols in [
        ("Visit and item history", slice(0, 8)),
        ("Previous month shopper history", slice(8, 12)),
        ("Previous month item and category rates", slice(12, 16)),
    ]:
        original = d["z"][:, cols].copy()
        drops = []
        for seed in (199, 200, 201):
            rng = np.random.default_rng(seed)
            order = np.arange(len(original))
            for j in range(3):
                pos = np.flatnonzero(d["s"] == j)
                order[pos] = rng.permutation(pos)
            d["z"][:, cols] = original[order]
            metrics = score()
            drops.append({k: baseline[k] - metrics[k] for k in metrics})
        d["z"][:, cols] = original
        avg = {k: float(np.mean([r[k] for r in drops])) for k in drops[0]}
        out["permutation"][label] = {"runs": drops, "mean": avg}
        print(label, avg, flush=True)
    save(STUDY / "reliance.json", out)


if __name__ == "__main__":
    main()
