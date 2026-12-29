"""Frozen November models on matched observed November and December windows."""

from common import *
from evaluation.cart import LOCK, decide, matrix, metrics
from evaluation.repeat import digest
from feature_engineering.build import SIM
from models.network import load
from training.revised import load_model
from training.run import DEV
from scipy.special import softmax
from sklearn.metrics import (
    average_precision_score,
    precision_recall_fscore_support,
    accuracy_score,
)
import torch, numpy as np, csv, sys, hashlib

DEST = LOCK.parent


def inputs(root):
    for k in range(64):
        f = root / f"features/{k:02}"
        y, t, h = np.load(f / "test-labels.npy").T
        assert (
            (t >= 21 * DAY) & (t < 23 * DAY) & (h >= t) & (h <= t + H) & (h < 30 * DAY)
        ).all()
        assert np.all(h[y == 3] == t[y == 3] + H)
        x = np.load(f / "test.npy")
        assert not x[:, :, SIM].any()
        aux = np.column_stack(
            [
                np.load(root / f"{folder}/{k:02}-test.npy")
                for folder in ("v2", "v4", "v6")
            ]
        )
        assert (
            x.shape == (len(y), 8, 35)
            and aux.shape == (len(y), 64)
            and np.isfinite(aux).all()
        )
        yield x, aux, y, np.full(len(y), k), t // DAY + 1


@torch.no_grad()
def infer(name, x, aux):
    if name in ["A-majority", "A-markov"]:
        return np.log(
            np.asarray(read("checkpoints/" + name + ".json")["action"])[
                x[:, -1, 0].astype(int) - 1
            ]
        )
    rev = "-v" in name
    m = (load_model(name) if rev else load(name)).to(DEV)
    out = []
    for i in range(0, len(x), 4096):
        args = [torch.from_numpy(x[i : i + 4096]).to(DEV).float()]
        if rev:
            args.append(
                torch.from_numpy(aux[i : i + 4096, : len(m.extra)].copy())
                .to(DEV)
                .float()
            )
        out.append(m(*args).cpu().numpy())
    z = np.concatenate(out)
    assert z.shape == (len(x), 4) and np.isfinite(z).all()
    return z


def report(y, d):
    m = matrix(y, d)
    acc, macro, cart = metrics(m)
    p, r, f, n = precision_recall_fscore_support(
        y, d, labels=range(4), average=None, zero_division=0
    )
    assert np.allclose([accuracy_score(y, d), f.mean(), f[1]], [acc, macro, cart])
    rows = []
    for j, name in enumerate(ACTIONS):
        tp = int(m[j, j])
        rows.append(
            dict(
                label=name,
                precision=p[j],
                recall=r[j],
                f1=f[j],
                support=int(n[j]),
                tp=tp,
                fp=int(m[:, j].sum() - tp),
                fn=int(n[j] - tp),
            )
        )
    return dict(accuracy=acc, macro=macro, cart=cart, classes=rows, matrix=m.tolist())


def intervals(y, base, chosen, buckets):
    draw = np.random.default_rng(830).multinomial(64, np.ones(64) / 64, 2000)

    def boot(d):
        counts = np.bincount(16 * buckets + 4 * y + d, minlength=1024).reshape(64, 16)
        return metrics((draw @ counts).reshape(-1, 4, 4))

    return dict(
        zip(
            ["accuracy", "macro", "cart"],
            np.percentile(boot(chosen) - boot(base), [2.5, 97.5], axis=0).T.tolist(),
        )
    )


def bands(truth, p, cuts):
    rows = []
    for lo, hi in zip(cuts, cuts[1:]):
        ok = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if ok.any():
            rows.append(
                dict(
                    lo=lo,
                    hi=hi,
                    n=int(ok.sum()),
                    mean=float(p[ok].mean()),
                    rate=float(truth[ok].mean()),
                    hits=int(truth[ok].sum()),
                )
            )
    return rows


def run(month):
    rule = read(LOCK)
    assert (
        rule["plan_sha256"]
        == hashlib.sha256((DEST / "plan.md").read_bytes()).hexdigest()
    )
    root = Path("data") if month == "November" else Path("data/dec/replay/data")
    x, aux, y, b, day = [np.concatenate(xs) for xs in zip(*inputs(root))]
    s = x[:, -1, 0].astype(int) - 1
    print(month, len(y))
    scores = {}
    outputs = dict(y=y, stage=s, bucket=b, day=day)
    for name, h in rule["sha256"].items():
        assert digest(name) == h
        logits = infer(name, x, aux)
        d = logits.argmax(1)
        if month == "November":
            assert np.array_equal(d, np.load(f"experiments/v6/{name}.npz")["action"]), (
                name
            )
        scores[name] = report(y, d)
        outputs[name] = d.astype("i1")
        print(name, metrics(matrix(y, d)))
        if name == "A-v6":
            z = logits
    raw = z.argmax(1)
    chosen, p = decide(z, s, rule)
    prob = softmax(z / read("reports/A-v6.json")["action"]["temperature"], axis=1)
    scores["cart_rule"] = report(y, chosen)
    print("cart_rule", scores["cart_rule"])
    slices = {
        key: dict(raw=report(y[mask], raw[mask]), rule=report(y[mask], chosen[mask]))
        for key, mask in (
            [(ACTIONS[i], s == i) for i in range(3)]
            + [(str(i), day == i) for i in [22, 23]]
        )
    }
    ci = intervals(y, raw, chosen, b)
    print(ci)
    np.savez_compressed(
        DEST / (month + ".npz"),
        **outputs,
        rule=chosen,
        cart_score=p,
        top_score=prob.max(1),
        logits=z,
    )
    result = dict(
        n=len(y),
        models=scores,
        by_start_or_day=slices,
        interval=ci,
        cart_bands=bands(y == 1, p, [0, 0.05, rule["cutoff"], 0.25, 0.5, 1]),
        confidence=bands(y == raw, prob.max(1), [0, 0.55, 0.7, 0.85, 1]),
        cart_ap=average_precision_score(y == 1, p),
        original_cart_ap=average_precision_score(y == 1, prob[:, 1]),
        cart_brier=np.mean((p - (y == 1)) ** 2),
        original_cart_brier=np.mean((prob[:, 1] - (y == 1)) ** 2),
    )
    save(DEST / (month + ".json"), json.loads(json.dumps(result, default=float)))


def publish():
    result = {m: read(DEST / (m + ".json")) for m in ["November", "December"]}
    result["source"] = read("data/dec/replay/data/processed/dec/prefix.json")
    result["source"]["sha256"] = (DEST / "dec.sha256").read_text().split()[0]
    result["rule"] = read(LOCK)
    save("reports/transfer.json", result)
    with open("reports/transfer.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "month",
                "model",
                "n",
                "accuracy",
                "macro_f1",
                "class",
                "precision",
                "recall",
                "f1",
                "support",
                "tp",
                "fp",
                "fn",
                *["predicted_" + v for v in ACTIONS],
            ]
        )
        for m in ["November", "December"]:
            for name, v in result[m]["models"].items():
                for c, row in zip(v["classes"], v["matrix"]):
                    writer.writerow(
                        [
                            m,
                            name,
                            result[m]["n"],
                            v["accuracy"],
                            v["macro"],
                            *c.values(),
                            *row,
                        ]
                    )


if __name__ == "__main__":
    for m in sys.argv[1:] or ["November", "December"]:
        run(m)
    if (DEST / "December.json").exists():
        publish()
