"""Fit two independent four-class experiments. This entry point never reads test arrays."""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch.nn import functional as F

from common import Path, read, save
from evaluation.cart import matrix, metrics
from evaluation.targets import fit
from feature_engineering.retail import DATES, ROOT, H, utc
from models.horizon import factory
from training.refit import predict, sha
from training.run import DEV, tensor_save, transfer

OUT = Path("experiments/retail")
NETS = ["Context", "Core", "GRU", "Order"]
STORES = ["ga4", "cosmetics"]
FILES = [
    "experiments/retail/plan.md",
    "feature_engineering/retail_import.py",
    "feature_engineering/retail.py",
    "training/retail.py",
    "models/recency.py",
    "models/revised.py",
    "evaluation/targets.py",
]


def load_data(store, split):
    if split == "test" and not (OUT / "locked.json").exists():
        raise ValueError("Require both locks")
    fields = ["x", "z", "y", "u", "t", "end", "same", "ambiguous", "original"]
    lists = {k: [] for k in fields}
    for i in range(32):
        with np.load(ROOT / store / f"{split}-{i}.npz", allow_pickle=False) as pack:
            for k in fields:
                lists[k].append(pack[k])
    return {k: np.concatenate(lists.pop(k)) for k in fields}


def net(name):
    m = factory("A-v6_gru" if name == "GRU" else "A-v6")
    if name == "Core":
        m.extra[24:] = 0
    if name == "Order":
        m.extra[:] = 0
        m.mask[1:] = 0
    return m


def stage(data):
    return data["x"][:, -1, 0].astype("i8") - 1


def linear_x(d):
    return np.column_stack([np.eye(3, dtype="f")[stage(d)], d["z"].astype("f")])


def policy(z, y, s):
    offsets = fit(z.astype(float), y, s, 1)
    raw = metrics(matrix(y, z.argmax(1)))
    adj = metrics(matrix(y, (z + offsets[s]).argmax(1)))
    return dict(
        raw=raw.tolist(),
        adjusted=adj.tolist(),
        offsets=offsets.tolist(),
        score=float(sum(adj[:2])),
    )


def baseline_scores(name, d, spec):
    if name in ["Majority", "Markov"]:
        return np.log(np.array(spec["table"])[stage(d)])
    return linear_x(d).astype(float) @ np.array(spec["weight"]).T + np.array(
        spec["bias"]
    )


def train(store):
    folder = OUT / store
    folder.mkdir(exist_ok=True)
    tr = load_data(store, "train")
    va = load_data(store, "validation")
    assert tr["end"].max() < va["t"].min() and va["end"].max() < utc(DATES[store][2][0])
    assert (tr["t"] + H).max() < va["t"].min() and (va["t"] + H).max() < utc(
        DATES[store][2][0]
    )
    y = tr["y"].astype("i8")
    vy = va["y"].astype("i8")
    s = stage(tr)
    vs = stage(va)
    counts = np.bincount(y)
    w = np.sqrt(counts.max() / counts)
    info = dict(
        archive=read(ROOT / store / "audit.json")["sha256"],
        n=len(y),
        v=len(vy),
        weights=w.tolist(),
        device=DEV,
        models={},
    )
    print(store, len(y), len(vy), w, DEV, flush=True)
    for name in NETS:
        torch.manual_seed(1901)
        m = net(name).to(DEV)
        opt = torch.optim.AdamW(m.parameters(), weight_decay=0.015)
        weight = torch.tensor(w, dtype=torch.float32, device=DEV)
        history = []
        best = -1
        batch = 512 if store == "ga4" else 4096
        for i, rate in enumerate([0.004, 0.003, 0.002, 0.001, 0.0005]):
            torch.manual_seed(1901 + i)
            order = np.random.default_rng(1901 + i).permutation(len(y))
            opt.param_groups[0]["lr"] = rate
            m.train()
            for j in range(0, len(order), batch):
                b = order[j : j + batch]
                opt.zero_grad(set_to_none=True)
                scores = m(
                    transfer(torch.from_numpy(tr["x"][b])),
                    transfer(torch.from_numpy(tr["z"][b])),
                )
                loss = F.cross_entropy(
                    scores, torch.from_numpy(y[b]).to(DEV), weight=weight
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            z = predict(m, va["x"], va["z"])
            assert np.isfinite(z).all()
            entry = dict(epoch=i + 1, lr=rate, **policy(z, vy, vs))
            history.append(entry)
            print(store, name, i + 1, entry["adjusted"], flush=True)
            if entry["score"] > best:
                dest = folder / (name + ".pt")
                tensor_save(m.state_dict(), str(dest))
                info["models"][name] = dict(**entry, sha256=sha(dest))
                best = entry["score"]
            save(folder / (name + ".json"), history)
        del opt, m
        if DEV == "mps":
            torch.mps.empty_cache()
    tables = {
        "Majority": np.tile(counts, (3, 1)),
        "Markov": np.bincount(s * 4 + y, minlength=12).reshape(3, 4),
    }
    for name, table in tables.items():
        spec = dict(
            table=((table + 1) / (table.sum(axis=1, keepdims=True) + 4)).tolist()
        )
        z = baseline_scores(name, va, spec)
        raw = metrics(matrix(vy, z.argmax(1))).tolist()
        info["models"][name] = dict(**spec, raw=raw)
    clf = LogisticRegression(
        max_iter=350, tol=2e-5, class_weight=dict(enumerate(w)), solver="lbfgs"
    )
    clf.fit(linear_x(tr), y)
    spec = dict(
        weight=clf.coef_.tolist(),
        bias=clf.intercept_.tolist(),
        iterations=int(clf.n_iter_[0]),
    )
    z = baseline_scores("Logistic", va, spec)
    info["models"]["Logistic"] = dict(**spec, **policy(z, vy, vs))
    save(folder / "fit.json", info)
    return info


def main():
    dest = OUT / "locked.json"
    if dest.exists():
        raise RuntimeError("Keep the frozen study intact")
    manifest = dict(files={f: sha(f) for f in FILES}, stores={})
    for store in STORES:
        manifest["stores"][store] = train(store)
    assert all(sha(f) == h for f, h in manifest["files"].items())
    save(dest, manifest)
    print("Locked both stores", flush=True)


if __name__ == "__main__":
    main()
