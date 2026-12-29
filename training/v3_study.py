"""One architecture. Screens and refits see November and December only."""

import gc
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from common import ACTIONS, DAY, H, read, save
from feature_engineering.v3_study import BLOCKS, OUT, START, STUDY, FIELDS
from models.revised import Revised

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
torch.set_num_threads(3)
SEED = 1947
FILES = [
    "experiments/v3_study/plan.md",
    "training/v3_study.py",
    "models/revised.py",
    "feature_engineering/v3_study.py",
    "feature_engineering/v3_prior.py",
    "common.py",
    "checkpoints/A-v3.pt",
]
# Configurations change hyperparameters and feature encoding only.
KEYS = "name optimizer rate batch epochs schedule dropout decay power encoding".split()
CONFIGS = [
    dict(zip(KEYS, row))
    for row in [
        ("A", "AdamW", 0.004, 4096, 4, "steps", 0.12, 0.015, 0.42, "original"),
        ("B", "AdamW", 0.004, 4096, 4, "steps", 0.12, 0.015, 0.42, "history"),
        ("C", "AdamW", 0.003, 2048, 6, "cosine", 0.09, 0.010, 0.55, "history"),
        ("D", "Adam", 0.002, 4096, 5, "cosine", 0.15, 0.00001, 0.48, "history"),
        ("E", "AdamW", 0.005, 4096, 7, "onecycle", 0.07, 0.025, 0.61, "history"),
        ("F", "AdamW", 0.0035, 2048, 5, "cosine", 0.18, 0.035, 0.50, "original"),
    ]
]


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get_model(cfg):
    m = Revised(sim=False, robust=True)
    assert isinstance(m.encoder, torch.nn.TransformerEncoderLayer)
    assert m.encoder.norm_first and m.encoder.self_attn.num_heads == 2
    assert sum(p.numel() for p in m.parameters()) == 149020
    drop = cfg["dropout"]
    m.encoder.self_attn.dropout = drop
    for layer in (m.encoder.dropout, m.encoder.dropout1, m.encoder.dropout2):
        layer.p = drop
    m.shared[2].p = drop * 5 / 6
    with torch.no_grad():
        m.embedding.weight[0].zero_()
        if cfg["encoding"] == "history":
            m.item_weight[0, 0, :, 0] = torch.tensor([2.0, 0.09, 0.28, 0.22, 0.0])
            m.pos.mul_(0.70)
    return m


def load(split, n=64):
    if split == "test" and not (STUDY / "locked.json").exists():
        raise ValueError("Holdout sealed")
    paths = [
        (OUT / f"{month}-{lo}-{k:02}.npz", month, lo, hi, k)
        for month, blocks in BLOCKS.items()
        for role, lo, hi in blocks
        if role == split
        for k in range(n)
    ]
    sizes = []
    for file, *_ in paths:
        with np.load(file) as a:
            sizes.append(len(a["y"]))
    total = sum(sizes)
    data = {
        q: np.empty((total, *shape), dtype)
        for q, shape, dtype in [
            ("x", (8, 35), "f2"),
            ("product", (8,), "u2"),
            ("z", (16,), "f2"),
            ("legacy", (16,), "f2"),
            ("y", (), "i8"),
            ("original", (), "i1"),
            ("t", (), "i4"),
            ("end", (), "i4"),
            ("shard", (), "i1"),
        ]
    }
    pos = 0
    for (file, month, lo, hi, k), length in zip(paths, sizes):
        sl = slice(pos, pos + length)
        with np.load(file) as a:
            for q in data:
                data[q][sl] = a[q] if q != "shard" else k
        assert (data["t"][sl] >= START[month] + lo * DAY).all() and (
            data["t"][sl] < START[month] + hi * DAY
        ).all()
        pos += length
    assert np.all((data["t"] < data["end"]) & (data["end"] <= data["t"] + H))
    data["s"] = data["x"][:, -1, 0].astype("i1") - 1
    return data


def get_batch(data, ix, cfg):
    # Use integer product indices until after expansion to float32.
    x = data["x"][ix].astype("f")
    if cfg["encoding"] != "legacy":
        x[:, :, 1] = data["product"][ix]
    z = data["z" if cfg["encoding"] == "history" else "legacy"][ix].astype("f")
    return torch.from_numpy(x).to(DEVICE), torch.from_numpy(z).to(DEVICE)


@torch.no_grad()
def predict(m, data, cfg):
    m.eval()
    logits = []
    for i in range(0, len(data["y"]), 8192):
        logits.append(m(*get_batch(data, slice(i, i + 8192), cfg)).cpu().numpy())
    z = np.concatenate(logits)
    assert np.isfinite(z).all()
    return z


def matrix(y, p):
    return np.bincount(4 * y.astype("i8") + p, minlength=16).reshape(4, 4)


def result(cm):
    tp = np.diag(cm)
    pred = cm.sum(0)
    actual = cm.sum(1)
    pr = tp / np.maximum(1, pred)
    re = tp / np.maximum(1, actual)
    f = 2 * tp / np.maximum(1, pred + actual)
    return {
        "accuracy": float(tp.sum() / cm.sum()),
        "precision": float(pr.mean()),
        "recall": float(re.mean()),
        "f1": float(f.mean()),
        "cart": float(f[1]),
    }


def objective(m):
    return (
        int(m["accuracy"] >= 0.85 and m["f1"] >= 0.8),
        m["accuracy"] + m["f1"],
        m["f1"],
    )


def offsets(y, z, s):
    # Coordinate search using class-pair histograms at logit margin cut points.
    delta = np.zeros((3, 4))
    z = z.astype("f8")
    parts = []
    for a in range(3):
        mask = s == a
        parts.append((y[mask], z[mask]))
    cms = [matrix(t, r.argmax(1)) for t, r in parts]
    for step in [0.20, 0.05, 0.01]:
        for a, (t, r) in enumerate(parts):
            fixed = sum(cms) - cms[a]
            for j in [1, 2, 3]:
                choices = delta[a, j] + np.arange(-10, 11) * step
                other = r + delta[a]
                other[:, j] = -np.inf
                arg = other.argmax(1)
                margin = other.max(1) - r[:, j]
                cut = np.searchsorted(choices, margin, side="right")
                hist = np.bincount(16 * cut + 4 * t + arg, minlength=22 * 16).reshape(
                    22, 4, 4
                )
                moved = hist.cumsum(0)[:-1]
                mats = fixed + hist.sum(0) - moved
                mats[:, :, j] += moved.sum(2)
                pick = max(
                    range(21),
                    key=lambda i: (objective(result(mats[i])), -abs(choices[i])),
                )
                delta[a, j] = choices[pick]
                cms[a] = mats[pick] - fixed
    return delta


def losses(y, z, w):
    r = torch.from_numpy(z)
    cost = (
        F.cross_entropy(r, torch.from_numpy(y), reduction="none").numpy().astype("f8")
    )
    return {
        "loss": float(cost.mean()),
        "weighted_loss": float(np.average(cost, weights=w[y])),
    }


def lr_at(cfg, e, progress):
    if cfg["schedule"] == "steps":
        return cfg["rate"] * [1, 0.75, 0.375, 0.15][e]
    t = (e + progress) / cfg["epochs"]
    warm = 0.18 if cfg["schedule"] == "onecycle" else 0.05
    scale = (
        0.10 + 0.90 * t / warm
        if t < warm
        else 0.04 + 0.96 * (0.5 + 0.5 * math.cos(math.pi * (t - warm) / (1 - warm)))
    )
    return cfg["rate"] * scale


def fit(cfg, tr, dev, phase):
    torch.manual_seed(SEED)
    start = time.monotonic()
    m = get_model(cfg).to(DEVICE)
    opt = getattr(torch.optim, cfg["optimizer"])(
        m.parameters(), lr=cfg["rate"], weight_decay=cfg["decay"]
    )
    freq = np.bincount(tr["y"], minlength=4)
    weights = (freq.max() / freq) ** cfg["power"]
    w = torch.tensor(weights, dtype=torch.float32, device=DEVICE)
    n = len(tr["y"])
    bs = cfg["batch"]
    cal = dev["shard"] % 2 == 0
    select = ~cal
    log = []
    best = None
    run = phase + "-" + cfg["name"]
    for e in range(cfg["epochs"]):
        torch.manual_seed(SEED + e)
        rng = np.random.default_rng(SEED + e)
        order = rng.permutation(n)
        m.train()
        total = torch.zeros(2, device=DEVICE)
        for i in range(0, n, bs):
            opt.param_groups[0]["lr"] = lr_at(cfg, e, i / n)
            ix = order[i : i + bs]
            y = torch.from_numpy(tr["y"][ix]).to(DEVICE)
            opt.zero_grad(set_to_none=True)
            logits = m(*get_batch(tr, ix, cfg))
            loss = F.cross_entropy(logits, y, weight=w, reduction="sum")
            den = w[y].sum()
            total[0] += loss.detach()
            total[1] += den
            (loss / den).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        v = predict(m, dev, cfg)
        y, s = dev["y"], dev["s"]
        loss = losses(y[select], v[select], weights)
        adj = offsets(y[cal], v[cal], s[cal])
        raw = result(matrix(y[select], v[select].argmax(1)))
        adjusted = result(matrix(y[select], (v[select] + adj[s[select]]).argmax(1)))
        chosen = "adjusted" if objective(adjusted) > objective(raw) else "raw"
        r = adjusted if chosen == "adjusted" else raw
        row = {
            "epoch": e + 1,
            "lr_first": lr_at(cfg, e, 0),
            "lr_last": float(opt.param_groups[0]["lr"]),
            "train_weighted_loss": float((total[0] / total[1]).item()),
            "valid": loss,
            "raw": raw,
            "adjusted": adjusted,
            "rule": chosen,
            "offsets": adj.tolist(),
            "rank": [*objective(r), -loss["loss"]],
            "elapsed": time.monotonic() - start,
        }
        log.append(row)
        print(
            run,
            e + 1,
            chosen,
            *[
                f"{q:.5f}"
                for q in [
                    row["train_weighted_loss"],
                    loss["weighted_loss"],
                    r["accuracy"],
                    r["precision"],
                    r["recall"],
                    r["f1"],
                ]
            ],
            round(row["elapsed"], 1),
            flush=True,
        )
        if not best or row["rank"] > best["rank"]:
            best = row
            if phase == "refit":
                torch.save(m.state_dict(), STUDY / (run + ".pt"))
        save(
            STUDY / (run + ".json"),
            {
                "config": cfg,
                "counts": freq.tolist(),
                "weights": weights.tolist(),
                "history": log,
                "best": best,
            },
        )
        if e + 1 - best["epoch"] >= 2:
            break
    return best


def batch_phase(configs, n, phase):
    tr = load("train", n)
    va = load("valid", n)
    assert tr["t"].max() + H < va["t"].min()
    assert va["t"].max() + H < START["jan"] + DAY * 7
    counts = {k: int(v) for k, v in zip(ACTIONS, np.bincount(tr["y"]))}
    print(phase, counts, "validation", len(va["y"]), flush=True)
    best = {}
    for cfg in configs:
        best[cfg["name"]] = fit(cfg, tr, va, phase)
    return sorted(configs, key=lambda c: best[c["name"]]["rank"], reverse=True)


def main():
    assert not (STUDY / "locked.json").exists()
    meta = {
        "hashes": {f: digest(f) for f in FILES},
        "configs": CONFIGS,
        "seed": SEED,
        "device": DEVICE,
        "fields": FIELDS,
    }
    save(STUDY / "design.json", meta)
    short = batch_phase(CONFIGS, 16, "screen")[:2]
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()
    final = batch_phase(short, 64, "refit")[0]
    file = STUDY / ("refit-" + final["name"])
    assert all(digest(f) == h for f, h in meta["hashes"].items())
    meta.update(
        {
            "selection": read(file.with_suffix(".json")),
            "checkpoint": str(file.with_suffix(".pt")),
            "sha256": digest(file.with_suffix(".pt")),
        }
    )
    save(STUDY / "locked.json", meta)
    print("V3 frozen", final["name"], meta["selection"]["best"]["epoch"], flush=True)


if __name__ == "__main__":
    main()
