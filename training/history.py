"""Prospective split for January. Never load January in the development process."""

from common import Path, DAY, read, save
from training.refit import sha, predict, read_part
from feature_engineering.history import ROOTS, BASE, FIELDS
from models.horizon import factory
from training.run import DEV, tensor_save, transfer
from evaluation.targets import fit
from evaluation.cart import matrix, metrics
import numpy as np, torch
from torch.nn import functional as F

ROOT = Path("experiments/history")
TRAIN = [("nov", "val"), ("nov", "test"), ("dec", "val")]
VALID = [("dec", "test")]
SOURCES = [
    "training/history.py",
    "feature_engineering/history.py",
    "feature_engineering/prior_month.py",
    "evaluation/targets.py",
    "models/recency.py",
    "training/refit.py",
]


def model(use_history=True):
    net = factory("A-v6")
    net.extra = torch.cat([net.extra, torch.full((len(FIELDS),), float(use_history))])
    net.shared[0] = torch.nn.Linear(net.shared[0].in_features + len(FIELDS), 128)
    return net


def part(month, split, k):
    x, a, y = read_part(ROOTS[month], k, split)
    extra = np.load(BASE / month / f"{k:02}-{split}.npy")
    assert extra.shape == (len(y), 40) and np.isfinite(extra).all()
    return x, np.column_stack([a, extra]), y


def development(parts):
    assert parts == TRAIN or parts == VALID
    for month, split in parts:
        assert month != "jan"
        assert read(BASE / month / "fields.json")["fields"] == FIELDS
        for k in range(64):
            y, t, end = np.load(ROOTS[month] / f"features/{k:02}/{split}-labels.npy").T
            off = 30 * DAY if month == "dec" else 0
            if parts == TRAIN:
                assert end.max() + off < 51 * DAY
            else:
                assert t.min() + off >= 51 * DAY and end.max() + off < 61 * DAY
            yield part(month, split, k)


def pack(parts):
    n = sum(read(BASE / m / "fields.json")["coverage"][s][0] for m, s in parts)
    x = np.empty((n, 8, 35), dtype="f2")
    a = np.empty((n, 104), dtype="f2")
    y = np.empty(n, dtype="i8")
    pos = 0
    for b, c, l in development(parts):
        j = pos + len(l)
        x[pos:j], a[pos:j], y[pos:j] = b, c, l
        pos = j
    assert pos == n
    return x, a, y


def main():
    lock = ROOT / "lock.json"
    if lock.exists():
        raise RuntimeError("Keep frozen training artifacts")
    info = dict(
        files={str(f): sha(f) for f in [ROOT / "plan.md", *SOURCES]},
        models={},
        device=DEV,
    )
    x, a, y = pack(TRAIN)
    vx, va, vy = pack(VALID)
    s = vx[:, -1, 0].astype(int) - 1
    info.update(train=np.bincount(y).tolist(), validation=np.bincount(vy).tolist())
    print(info)
    for name in ("Expanded", "Control"):
        torch.manual_seed(1901)
        net = model(name == "Expanded").to(DEV)
        opt = torch.optim.AdamW(net.parameters(), weight_decay=0.015)
        w = torch.tensor([1.0, 3.4, 2.65, 2.55], device=DEV)
        best = -1.0
        history = []
        for i, rate in enumerate([0.004, 0.003, 0.002, 0.001, 0.0005]):
            torch.manual_seed(1901 + i)
            net.train()
            opt.param_groups[0]["lr"] = rate
            ids = np.random.default_rng(1901 + i).permutation(len(y))
            for j in range(0, len(ids), 4096):
                b = ids[j : j + 4096]
                opt.zero_grad(set_to_none=True)
                z = net(
                    transfer(torch.from_numpy(x[b])), transfer(torch.from_numpy(a[b]))
                )
                loss = F.cross_entropy(z, torch.from_numpy(y[b]).to(DEV), weight=w)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            z = predict(net, vx, va)
            off = fit(z, vy, s, 1)
            raw = metrics(matrix(vy, z.argmax(1)))
            adj = metrics(matrix(vy, (z + off[s]).argmax(1)))
            quality = float(adj[:2].sum())
            entry = dict(
                epoch=i + 1,
                raw=raw.tolist(),
                adjusted=adj.tolist(),
                offsets=off.tolist(),
                quality=quality,
            )
            print(name, entry, flush=True)
            history.append(entry)
            if quality > best:
                best = quality
                dest = ROOT / (name + ".pt")
                tensor_save(net.state_dict(), str(dest))
                np.save(ROOT / (name + ".npy"), z.astype("f"))
                info["models"][name] = dict(**entry, sha256=sha(dest))
            save(ROOT / (name + ".json"), history)
        del opt, net
        if DEV == "mps":
            torch.mps.empty_cache()
    save(lock, info)


if __name__ == "__main__":
    main()
