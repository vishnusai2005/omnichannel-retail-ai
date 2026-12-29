"""Freeze models and all operating points before scoring any test predictions."""

from common import *
from training.revised import load_model, infer2, batches
from training.run import DEV, infer, score
from training.data import labels, stream
from models.network import load
from evaluation.run import (
    optimal_temperature,
    threshold,
    reliability,
    summaries,
    binary,
    tune_switch,
)
from evaluation.decisions import fit_policy
from scipy.special import softmax
from sklearn.metrics import roc_auc_score, average_precision_score
import hashlib, numpy as np, torch, time, csv, sys, os

ROOT = Path("experiments/v6")
BASES = [
    "majority",
    "markov",
    "linear",
    "gru",
    "order",
    "full",
    "v3",
    "v3_gru",
    "v4",
    "v4_gru",
]
REMOVALS = ["inventory", "promo", "time", "behavior", "channel", "profiles", "identity"]


def digest(name):
    p = Path(f"checkpoints/{name}.pt")
    return hashlib.sha256(
        (p if p.exists() else p.with_suffix(".json")).read_bytes()
    ).hexdigest()


def select():
    decision = {
        "fields": read("data/v2/manifest.json")["fields"]
        + read("data/v4/manifest.json")["fields"]
        + read("data/v6/manifest.json")["fields"]
    }
    for e in "A":
        candidates = {
            n: max(read("experiments/" + n + ".json"), key=lambda x: x["score"])
            for n in (e + "-v6", e + "-v7", e + "-v8")
        }
        assert all(len(read("experiments/" + n + ".json")) == 4 for n in candidates)
        decision[e] = max(candidates, key=lambda n: candidates[n]["score"])
        decision[e + "_candidates"] = candidates
    decision["B"] = "B-" + decision["A"][2:]
    decision["training"] = (
        "Independent channel likelihood on active training cases with a frozen action encoder"
    )
    decision["models"] = [
        n
        for e in "AB"
        for n in [e + "-" + k for k in BASES] + [decision[e] + "_gru", decision[e]]
    ] + [decision["B"] + "_" + k for k in REMOVALS]
    save(ROOT / "selection.json", decision)
    return decision


@torch.no_grad()
def predict(name, split):
    assert split in ("val", "test")
    sim = name[0] == "B"
    base = name.split("-")[1] in ("majority", "markov")
    rev = "-v" in name
    start = time.perf_counter()
    if base:
        params = read("checkpoints/" + name + ".json")
        a = np.array(params["action"])
        c = np.array(params["channel"])

        def call(x):
            action = a[x[:, -1, 0].numpy().astype(int) - 1]
            return np.log(
                np.column_stack([action, c[x[:, -1, 4].numpy().astype(int) - 1]])
                if sim
                else action
            ).astype("f")

        pred = []
        ys = []
        for x, y in stream(split, sim):
            pred.append(call(x))
            ys.append(y.numpy())
        z, y = np.concatenate(pred), np.concatenate(ys)
        one = lambda: call(x[:1])
    else:
        model = (load_model(name) if rev else load(name)).to(DEV)
        if rev:
            z, y = infer2(model, split)
        else:
            z, y, _ = infer(model, split)
        model.cpu()
        x, extra, _ = next(
            batches(
                split,
                sim,
                extended=len(model.extra) if rev and hasattr(model, "variant") else False,
            )
        )
        args = [x[:1].float()] + ([extra[:1].float()] if rev else [])
        one = lambda: model(*args)
    seconds = time.perf_counter() - start
    truth = labels(split)
    if not sim:
        truth[:, 1:] = -1
    assert np.array_equal(y, truth) and np.isfinite(z).all()
    for _ in range(10):
        one()
    t = time.perf_counter()
    for _ in range(100):
        one()
    return z, y, seconds, (time.perf_counter() - t) * 10


def direction(y, p):
    ok = y[:, 1] != -1
    dest, cur = y[ok, 1:].T
    yield "all", dest != cur, 1 - p[np.arange(len(dest)), cur]
    for label, i, j in [
        ("online_store", -1, 2),
        ("web_store", 0, 2),
        ("app_store", 1, 2),
        ("web_app", 0, 1),
        ("app_web", 1, 0),
        ("store_online", 2, -1),
    ]:
        mask = cur != 2 if i == -1 else cur == i
        yield (
            label,
            (dest[mask] != 2 if j == -1 else dest[mask] == j),
            (1 - p[mask, 2] if j == -1 else p[mask, j]),
        )


def balanced_cutoff(y, p):
    # Youden J on one-percent grid. Include the uninformative all/none endpoints.
    total = np.bincount(np.clip((p * 100).astype(int), 0, 100), minlength=101)
    tp = np.bincount(np.clip((p[y] * 100).astype(int), 0, 100), minlength=101)
    j = np.cumsum(tp[::-1]) / y.sum() - np.cumsum((total - tp)[::-1]) / (~y).sum()
    return (100 - int(j.argmax())) / 100


def freeze(name):
    f = ROOT / (name + ".policy.json")
    old = Path("experiments/v4") / f.name
    if old.exists() and not f.exists() and read(old)["sha256"] == digest(name):
        save(f, read(old))
    if f.exists():
        assert read(f)["sha256"] == digest(name)
        return
    z, y, _, _ = predict(name, "val")
    rule = dict(
        name=name, sha256=digest(name), n=len(y), policy=fit_policy(y[:, 0], z[:, :4])
    )
    for j, h in enumerate(["action", "channel"] if name[0] == "B" else ["action"]):
        keep = y[:, j] >= 0
        target = y[keep, j]
        logits = z[keep, 4:] if j else z[:, :4]
        t = (
            1.0
            if name.split("-")[1] in ("majority", "markov")
            else optimal_temperature(target, logits)
        )
        p = softmax(logits / t, axis=1)
        rule[h] = dict(temperature=t, threshold=threshold(target, p))
        if j:
            rule["switch"] = {
                key: dict(
                    f1=tune_switch(actual, prob), balanced=balanced_cutoff(actual, prob)
                )
                for key, actual, prob in direction(y, p)
            }
    save(f, rule)
    print("Validation", name, rule["policy"], flush=True)


def freeze_all():
    config = read(ROOT / "selection.json")
    for name in config["models"]:
        freeze(name)
    rules = {n: read(ROOT / (n + ".policy.json")) for n in config["models"]}
    save(ROOT / "locked.json", dict(config=config, rules=rules))


def stats(y, p, cut):
    r = binary(y, p, cut)
    tn = len(y) - r["positive"] - r["predicted"] + int(((p >= cut) & y).sum())
    return dict(
        **r,
        balanced=float((r["recall"] + tn / (~y).sum()) / 2),
        alert_rate=r["predicted"] / len(y),
    )


def measure(name, rule):
    assert digest(name) == rule["sha256"]
    z, y, sec, ms = predict(name, "test")
    file = Path("checkpoints/" + name + ".pt")
    r = dict(
        name=name,
        latency_ms=ms,
        test_seconds=sec,
        bytes=(file if file.exists() else file.with_suffix(".json")).stat().st_size,
    )
    data = {}
    for j, h in enumerate(["action", "channel"] if name[0] == "B" else ["action"]):
        mask = y[:, j] >= 0
        actual = y[mask, j]
        logits = z[mask, 4:] if j else z[:, :4]
        p = softmax(logits / rule[h]["temperature"], axis=1)
        r[h] = dict(
            **summaries(actual, p),
            **rule[h],
            coverage=float((p.max(1) >= rule[h]["threshold"]).mean()),
            before=reliability(actual, softmax(logits, axis=1)),
        )
        data[h] = p.argmax(1)
        if not j:
            decision = (logits + np.array(rule["policy"]["offset"], dtype="f")).argmax(
                1
            )
            r["action_policy"] = dict(
                **rule["policy"],
                macro_f1=score(actual, decision, 4),
                accuracy=float(np.mean(decision == actual)),
            )
            data["decision"] = decision
        else:
            r["switch"] = {}
            for key, true, prob in direction(y, p):
                q = rule["switch"][key]
                r["switch"][key] = dict(
                    **stats(true, prob, q["f1"]),
                    at_half=stats(true, prob, 0.5),
                    at_balanced=stats(true, prob, q["balanced"]),
                    ap=float(average_precision_score(true, prob)),
                    roc_auc=float(roc_auc_score(true, prob)),
                    brier=float(np.mean((prob - true) ** 2)),
                )
                if key in ("all", "online_store"):
                    data[key] = prob >= q["f1"]
    np.savez_compressed(ROOT / (name + ".npz"), **data)
    save("reports/" + name + ".json", r)
    print(
        "Test",
        name,
        r["action"]["macro_f1"],
        r["action_policy"]["macro_f1"],
        r.get("switch", {}).get("all", {}).get("ap"),
        flush=True,
    )
    return r


def intervals(conf):
    y = labels("test")
    bucket = np.repeat(
        np.arange(64),
        [
            len(np.load(f"data/features/{i:02}/test-labels.npy", mmap_mode="r"))
            for i in range(64)
        ],
    )
    draws = np.random.default_rng(830).multinomial(64, [1 / 64] * 64, 2000)

    def calc(n, key):
        pr = np.load(ROOT / (n + ".npz"))[
            "action" if key == "accuracy" else key
        ].astype(int)
        active = y[:, 1] >= 0
        if key in ("action", "decision", "accuracy"):
            truth = y[:, 0]
            k = 4
            mask = np.ones(len(y), bool)
        elif key == "channel":
            truth = y[active, 1]
            k = 3
            mask = active
        else:
            mask = active if key == "all" else active & (y[:, 2] != 2)
            truth = (
                y[mask, 1] != y[mask, 2] if key == "all" else y[mask, 1] == 2
            ).astype(int)
            k = 2
        cms = np.bincount(
            bucket[mask] * k * k + truth * k + pr, minlength=64 * k * k
        ).reshape(64, k, k)
        m = np.einsum("db,bij->dij", draws, cms)
        if key == "accuracy":
            return np.trace(m, axis1=1, axis2=2) / m.sum((1, 2))
        f = 2 * np.diagonal(m, axis1=1, axis2=2) / np.maximum(1, m.sum(1) + m.sum(2))
        return f.mean(1) if k > 2 else f[:, 1]

    out = {}
    for e in "AB":
        for key in ["action", "decision", "accuracy"] + (
            ["all", "channel", "online_store"] if e == "B" else []
        ):
            vals = calc(conf[e], key)
            out[e + "_" + key] = {
                base: np.quantile(
                    vals - calc(e + "-" + base, key), [0.025, 0.5, 0.975]
                ).tolist()
                for base in BASES + [conf[e][2:] + "_gru"]
            }
    save("reports/intervals.json", out)


def evaluate():
    lock = read(ROOT / "locked.json")
    conf = lock["config"]
    assert all(digest(n) == lock["rules"][n]["sha256"] for n in conf["models"])
    results = []
    for n in conf["models"]:
        cached = ROOT / (n + ".metrics.json")
        if (
            "--rescore" in sys.argv
            or not cached.exists()
            or not (ROOT / (n + ".npz")).exists()
        ):
            result = measure(n, lock["rules"][n])
            save(cached, result)
        results.append(read(cached))
    intervals(conf)
    save("reports/metrics.json", results)
    save("reports/selection.json", conf)
    with open("reports/comparison.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Model",
                "Action macro F1",
                "Action accuracy",
                "Action F1 with offset policy",
                "Purchase F1",
                "Inactivity F1",
                "Channel macro F1",
                "Switch F1",
                "Switch precision",
                "Switch recall",
                "Switch AP",
                "Switch AUROC",
                "Alert rate",
                "Balanced-cut precision",
                "Balanced-cut recall",
                "Balanced-cut F1",
                "Balanced-cut alert rate",
                "Online-store F1",
                "Online-store AP",
                "CPU ms",
            ]
        )
        for r in results:
            row = [
                r["name"],
                r["action"]["macro_f1"],
                r["action"]["accuracy"],
                r["action_policy"]["macro_f1"],
                *r["action"]["per_class"][2:],
            ]
            if "channel" in r:
                a = r["switch"]["all"]
                b = r["switch"]["online_store"]
                row += (
                    [r["channel"]["macro_f1"]]
                    + [
                        a[k]
                        for k in [
                            "f1",
                            "precision",
                            "recall",
                            "ap",
                            "roc_auc",
                            "alert_rate",
                        ]
                    ]
                    + [
                        a["at_balanced"][k]
                        for k in ["precision", "recall", "f1", "alert_rate"]
                    ]
                    + [b["f1"], b["ap"]]
                )
            else:
                row += [""] * 12
            writer.writerow(row + [r["latency_ms"]])


if __name__ == "__main__":
    op = sys.argv[1]
    if op == "select":
        print(select())
    elif op == "freeze":
        freeze_all()
    elif op == "evaluate":
        evaluate()
    elif op == "baselines":
        for e in "AB":
            for key in BASES:
                freeze(e + "-" + key)
    else:
        raise ValueError(op)
