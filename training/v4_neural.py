"""V4 loss screen, full training and inference. Validation never changes gradients."""

import math
import sys
import time
import numpy as np
import torch
from common import read, save
from models.v4_hybrid import TransformerV4, objective
from training.v4_common import RUN, stem, metadata, features, transform

torch.set_num_threads(2)
torch.backends.mha.set_fastpath_enabled(False)
DEV = (
    "mps"
    if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
AMP = DEV == "mps" or (DEV == "cuda" and torch.cuda.is_bf16_supported())
SEED = 3041
ARCH = {"width": 128, "depth": 3, "heads": 4, "length": 32, "dropout": 0.10}
BATCH = 1024 if "pilot" in sys.argv else 512


def shard(split, k):
    sc = read(RUN / "scaler.json")
    z = transform(features(split, k))
    z -= np.asarray(sc["mean"], "f")
    z /= np.asarray(sc["sd"], "f")
    np.clip(z, -7, 7, out=z)
    y, lens = metadata(split, k)
    data = np.load(stem(split, k) + "-tokens.npy", mmap_mode="r")
    return z, y, lens, data, lens.cumsum(dtype="i8")


def batches(d, rng=None):
    z, y, lens, tokens, end = d
    bins = []
    for left, width in [(0, 4), (4, 12), (12, 32)]:
        indices = np.flatnonzero((lens > left) & (lens <= width))
        if rng is not None:
            rng.shuffle(indices)
        bs = BATCH * (2 if width < 32 else 1)
        for i in range(0, len(indices), bs):
            bins.append((width, indices[i : i + bs]))
    if rng is not None:
        rng.shuffle(bins)
    for width, idx in bins:
        # Keep a finite set of Metal graph shapes. Extra rows are ignored before loss.
        actual = idx
        bs = BATCH * (2 if width < 32 else 1)
        if DEV == "mps" and "pilot" not in sys.argv and len(idx) < bs:
            idx = np.pad(idx, (0, bs - len(idx)), mode="edge")
        offsets = np.arange(width, 0, -1)
        pos = end[idx, None] - offsets
        x = tokens[pos.clip(0)].astype("i4")
        x[offsets > lens[idx, None]] = 0
        yield actual, torch.from_numpy(x).to(DEV), torch.from_numpy(z[idx]).to(DEV)


def network(loss):
    torch.manual_seed(SEED)
    return TransformerV4(**ARCH, conditional=loss == "multi").to(DEV)


@torch.no_grad()
def predict(m, split, shards=range(64)):
    m.eval()
    rows = []
    start = time.monotonic()
    for k in shards:
        d = shard(split, k)
        p = np.empty((len(d[0]), 4), "f")
        for idx, x, z in batches(d):
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=AMP):
                raw = m(x, z)
            p[idx] = m.log_probs(raw[: len(idx)]).exp().cpu().numpy()
        assert np.isfinite(p).all() and np.allclose(p.sum(1), 1.0, atol=2e-5)
        rows.append(p)
        if k % 8 == 7:
            print("inference", split, k, round(time.monotonic() - start), flush=True)
    return np.vstack(rows)


def train(loss, screen=False):
    assert not (RUN / "locked.json").exists()
    label = ("pilot-" if screen else "main-") + loss
    shards = [0] if screen else np.random.default_rng(SEED).permutation(64).tolist()
    m = network(loss)
    print("fit", label, sum(p.numel() for p in m.parameters()), DEV, AMP, flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.02)
    sc = read(RUN / "scaler.json")
    freq = (
        np.array(sc["counts"], float)
        if not screen
        else np.bincount(metadata("train", 0)[0])
    )
    w = (freq.max() / freq) ** 0.28
    w /= np.average(w, weights=freq)
    weights = torch.tensor(w, dtype=torch.float32, device=DEV)
    n = int(freq.sum())
    history = []
    step = seen = 0
    rng = np.random.default_rng(SEED)
    t = time.monotonic()
    resume = RUN / "partial-v4.pt"
    if not screen and resume.is_file():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        assert saved["loss"] == loss
        m.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        history = saved["history"]
        step = history[-1]["updates"]
        seen = history[-1]["examples"]
        rng.bit_generator.state = saved["rng"]
        torch.manual_seed(SEED + step)
        t -= history[-1]["seconds"]
    for i, k in enumerate(shards):
        if i < len(history):
            continue
        data = shard("train", k)
        y = data[1].astype("i8")
        m.train()
        total = torch.zeros((), device=DEV)
        for ix, x, z in batches(data, rng):
            progress = seen / n
            warm = 0.1 if screen else 0.04
            lr = 0.0012 * (
                0.12 + 0.88 * progress / warm
                if progress < warm
                else 0.05
                + 0.95 * 0.5 * (1 + math.cos(math.pi * (progress - warm) / (1 - warm)))
            )
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            target = torch.from_numpy(y[ix]).to(DEV)
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=AMP):
                raw = m(x, z)
            cost = objective(m, raw[: len(ix)], target, loss, weights)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            total += cost.detach() * len(ix)
            step += 1
            seen += len(ix)
        cost = float(total.item()) / len(y)
        assert np.isfinite(cost)
        record = dict(
            shard=k,
            examples=seen,
            updates=step,
            loss=cost,
            lr=lr,
            seconds=time.monotonic() - t,
        )
        history.append(record)
        print(label, record, flush=True)
        doc = dict(
            architecture=ARCH,
            seed=SEED,
            device=DEV,
            bfloat16=AMP,
            loss=loss,
            history=history,
            train_n=n,
            class_weights=w.tolist() if loss == "focal" else None,
        )
        save(RUN / (label + ".json"), doc)
        if not screen and (i + 1) % 2 == 0:
            tmp = RUN / "resume-pending.pt"
            torch.save(
                dict(
                    model=m.state_dict(),
                    opt=opt.state_dict(),
                    history=history,
                    rng=rng.bit_generator.state,
                    loss=loss,
                ),
                tmp,
            )
            tmp.replace(resume)
    assert seen == n
    torch.save(m.state_dict(), RUN / (label + ".pt"))
    del opt
    if DEV == "mps":
        torch.mps.empty_cache()
    pred = predict(m, "valid", range(4) if screen else range(64))
    np.save(RUN / (label + "-valid"), pred)


def restore(loss):
    m = network(loss)
    m.load_state_dict(
        torch.load(RUN / f"main-{loss}.pt", map_location="cpu", weights_only=True)
    )
    return m.eval()


if __name__ == "__main__":
    if sys.argv[1] == "pilot":
        for name in ("multi", "focal"):
            train(name, True)
    else:
        train(read(RUN / "pilots.json")["selected"])
