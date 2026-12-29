"""Exploratory post-hoc probe on the frozen B-full embedding."""

from evaluation.run import *
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score


def main():
    m = load("B-full").to(DEV)
    shared = []
    handle = m.fusion.register_forward_hook(
        lambda mod, inp, out: shared.append(out.detach().cpu().numpy())
    )
    temperature = read("reports/B-full.json")["channel"]["temperature"]
    out = {}
    for split in SPLITS:
        shared.clear()
        logits, y, _ = infer(m, split)
        ok = y[:, 1] != -1
        x = np.concatenate(shared)[ok]
        target = y[ok, 1] != y[ok, 2]
        derived = (
            1
            - softmax(logits[ok, 4:] / temperature, axis=1)[
                np.arange(len(target)), y[ok, 2]
            ]
        )
        if split == "train":
            probe = LogisticRegression(max_iter=300).fit(x, target)
            np.savez("checkpoints/B-switch.npz", w=probe.coef_, bias=probe.intercept_)
            continue
        p = probe.predict_proba(x)[:, 1]
        if split == "val":
            cut = tune_switch(target, p)
            dc = tune_switch(target, derived)
        out[split] = {
            name: dict(
                **binary(target, prob, c),
                ap=float(average_precision_score(target, prob)),
                roc=float(roc_auc_score(target, prob)),
                at_half=binary(target, prob, 0.5),
            )
            for name, prob, c in [("head", p, cut), ("derived", derived, dc)]
        }
    handle.remove()
    save("reports/auxiliary.json", out)


if __name__ == "__main__":
    main()
