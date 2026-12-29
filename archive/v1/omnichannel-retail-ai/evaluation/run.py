from common import *
from training.run import infer, DEV, transfer
from training.data import stream, labels
from models.network import load
import time, torch, numpy as np, csv, os
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import roc_auc_score, average_precision_score


def reliability(y, p):
    pred = p.argmax(1)
    conf = p.max(1)
    bins = np.minimum(9, (conf * 10).astype(int))
    cnt = np.bincount(bins, minlength=10)
    acc = np.bincount(bins, weights=pred == y, minlength=10) / np.maximum(cnt, 1)
    avg = np.bincount(bins, weights=conf, minlength=10) / np.maximum(cnt, 1)
    return dict(
        ece=float(np.dot(cnt, abs(acc - avg)) / len(y)),
        curve=np.column_stack([cnt, avg, acc]).tolist(),
        logloss=float(
            -np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)).mean(dtype="f8")
        ),
        brier=float(np.mean((p * p).sum(1) + 1 - 2 * p[np.arange(len(y)), y])),
    )


def optimal_temperature(y, z):
    z = z - z.max(1, keepdims=True)

    def nll(t):
        return float(
            (np.log(np.exp(z / t).sum(1)) - z[np.arange(len(y)), y] / t).mean(
                dtype="f8"
            )
        )

    return float(
        minimize_scalar(
            nll, bounds=(0.3, 5), method="bounded", options={"xatol": 0.002}
        ).x
    )


def threshold(y, p):
    pred = p.argmax(1)
    conf = p.max(1)
    for h in range(55, 96, 2):
        keep = conf >= h / 100
        if keep.sum() >= 100 and np.mean(pred[keep] == y[keep]) >= 0.60:
            return h / 100
    return 1.01


def summaries(y, p):
    k = p.shape[1]
    pred = p.argmax(1)
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    tp = cm.diagonal()
    prec = tp / np.maximum(1, cm.sum(0))
    rec = tp / np.maximum(1, cm.sum(1))
    f1 = 2 * tp / np.maximum(1, cm.sum(0) + cm.sum(1))
    # Exact one-vs-rest AUC and average precision
    auc = []
    ap = []
    for i in range(k):
        if 0 < (y == i).sum() < len(y):
            auc.append(roc_auc_score(y == i, p[:, i]))
            ap.append(average_precision_score(y == i, p[:, i]))
    return dict(
        n=len(y),
        accuracy=float(tp.sum() / len(y)),
        balanced=float(rec.mean()),
        precision=float(prec.mean()),
        recall=float(rec.mean()),
        macro_f1=float(f1.mean()),
        weighted_f1=float(f1 @ cm.sum(1) / len(y)),
        per_class=f1.tolist(),
        confusion=cm.tolist(),
        roc_auc=float(np.mean(auc)) if auc else None,
        pr_auc=float(np.mean(ap)) if ap else None,
        top2=float(np.mean((p.argsort(1)[:, -2:] == y[:, None]).any(1))),
        **reliability(y, p),
    )


def binary(y, prob, cut):
    hit = prob >= cut
    tp = int((hit & y).sum())
    n = int(y.sum())
    m = int(hit.sum())
    return dict(
        n=len(y),
        positive=n,
        predicted=m,
        probability=float(prob.mean()),
        precision=tp / max(m, 1),
        recall=tp / max(n, 1),
        f1=2 * tp / max(n + m, 1),
        threshold=cut,
    )


def tune_switch(y, prob):
    return max(
        [h / 100 for h in range(5, 96, 2)], key=lambda h: binary(y, prob, h)["f1"]
    )


def switching(y, cur, p, vy, vcur, vp):
    sw = 1 - p[np.arange(len(y)), cur]
    vs = 1 - vp[np.arange(len(vy)), vcur]
    result = {"all": binary(y != cur, sw, tune_switch(vy != vcur, vs))}
    for label, i, j in [
        ("online_store", -1, 2),
        ("web_store", 0, 2),
        ("app_store", 1, 2),
        ("web_app", 0, 1),
        ("app_web", 1, 0),
        ("store_online", 2, -1),
    ]:

        def subset(a, b, c):
            mask = b != 2 if i == -1 else b == i
            return (
                (a[mask] != 2, 1 - c[mask, 2])
                if j == -1
                else (a[mask] == j, c[mask, j])
            )

        target, prob = subset(y, cur, p)
        result[label] = binary(target, prob, tune_switch(*subset(vy, vcur, vp)))
    return result


def baseline(name):
    sim = name.startswith("B")
    mark = name.endswith("markov")
    a = np.ones((3, 4))
    c = np.ones((3, 3))
    for x, y in stream("train", sim):
        valid = y[:, 1] >= 0
        np.add.at(a, (x[:, -1, 0].numpy().astype(int) - 1, y[:, 0].numpy()), 1)
        if sim:
            np.add.at(c, (y[valid, 2].numpy(), y[valid, 1].numpy()), 1)
    if not mark:
        a[:] = a.sum(0)
        c[:] = c.sum(0)
    a /= a.sum(1, keepdims=True)
    c /= c.sum(1, keepdims=True)
    save(
        f"checkpoints/{name}.json",
        dict(action=a.tolist(), channel=c.tolist() if sim else None),
    )

    def predict(x, y):
        aa = a[x[:, -1, 0].numpy().astype(int) - 1]
        return np.log(np.column_stack((aa, c[y[:, 2].numpy()])) if sim else aa).astype(
            "f"
        )

    def predictions(split):
        l = []
        ys = []
        t = time.perf_counter()
        for x, y in stream(split, sim):
            l.append(predict(x, y))
            ys.append(y.numpy())
        return np.concatenate(l), np.concatenate(ys), time.perf_counter() - t

    return predictions, predict


def run(name):
    sim = name.startswith("B")
    base = name.split("-")[1] in ("majority", "markov")
    if base:
        get, predict = baseline(name)
    else:
        model = load(name).to(DEV)
        get = lambda split: infer(model, split)

        def predict(x, y):
            return model(transfer(x)).cpu().numpy()

    with torch.no_grad():
        z, v, vs = get("val")
        l, y, ts = get("test")
        assert np.array_equal(y[:, 0], labels("test")[:, 0])
        x, b = next(stream("test", sim))
        if not base:
            model.cpu()

        def once():
            return predict(x[:1], b[:1]) if base else model(x[:1].float())

        for _ in range(10):
            once()
        t = time.perf_counter()
        for _ in range(100):
            once()
        latency = (time.perf_counter() - t) * 10
    r = dict(
        name=name,
        latency_ms=latency,
        bytes=Path("checkpoints/" + name + (".json" if base else ".pt")).stat().st_size,
        test_seconds=ts,
    )
    for j, head in enumerate(["action", "channel"] if sim else ["action"]):
        valid = v[:, j] >= 0
        test = y[:, j] >= 0
        cols = slice(4, None) if j else slice(None, 4)
        vy = v[valid, j]
        ty = y[test, j]
        vz = z[valid, cols]
        tz = l[test, cols]
        temp = 1.0 if base else optimal_temperature(vy, vz)
        vp = softmax(vz / temp, axis=1)
        tp = softmax(tz / temp, axis=1)
        cut = threshold(vy, vp)
        r[head] = dict(
            **summaries(ty, tp),
            temperature=temp,
            threshold=cut,
            coverage=float((tp.max(1) >= cut).mean()),
            before=reliability(ty, softmax(tz, axis=1)),
        )
        if j:
            r["switch"] = switching(ty, y[test, 2], tp, vy, v[valid, 2], vp)
    return r


def main():
    out = []
    for exp in ["A", "B"]:
        for v in ["majority", "markov", "linear", "gru", "order", "full"] + (
            ["no_inventory", "no_promo", "no_time", "no_behavior", "no_channel"]
            if exp == "B"
            else []
        ):
            name = exp + "-" + v
            path = "reports/" + name + ".json"
            if not Path(path).exists():
                save(path, run(name))
            r = read(path)
            out.append(r)
            print(
                name,
                r["action"]["macro_f1"],
                r.get("channel", {}).get("macro_f1"),
                flush=True,
            )
    save("reports/metrics.json", out)
    with open("reports/comparison.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Model",
                "Head",
                "Accuracy",
                "Balanced",
                "Macro F1",
                "Weighted F1",
                "ROC AUC",
                "AP",
                "ECE",
                "NLL",
                "Switch P",
                "Switch R",
                "Switch F1",
                "Online-store F1",
            ]
        )
        for r in out:
            for h in ["action", "channel"]:
                if h not in r:
                    continue
                row = [r["name"], h] + [
                    r[h][k]
                    for k in [
                        "accuracy",
                        "balanced",
                        "macro_f1",
                        "weighted_f1",
                        "roc_auc",
                        "pr_auc",
                        "ece",
                        "logloss",
                    ]
                ]
                if h == "channel":
                    row += [
                        r["switch"]["all"][k] for k in ["precision", "recall", "f1"]
                    ] + [r["switch"]["online_store"]["f1"]]
                writer.writerow(row)


if __name__ == "__main__":
    main()
