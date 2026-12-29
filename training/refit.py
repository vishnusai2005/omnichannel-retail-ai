"""Refit using only November development data. No evaluation month files here."""

import hashlib
import numpy as np
import torch
from torch.nn import functional as F
from common import DAY, H, Path, save
from training.run import DEV, tensor_save, transfer
from models.horizon import factory
from feature_engineering.build import SIM
from evaluation.cart import metrics, matrix
from evaluation.targets import fit

ROOT = Path("experiments/refit")
NAMES = {"Transformer": "A-v6", "GRU": "A-v6_gru"}


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def read_part(root, k, split):
    f = root / f"features/{k:02}/{split}"
    x = np.load(str(f) + ".npy")
    a = np.column_stack(
        [np.load(root / f"{v}/{k:02}-{split}.npy") for v in ("v2", "v4", "v6")]
    )
    y, t, end = np.load(str(f) + "-labels.npy").T
    lo, hi = {"train": (0, 5), "val": (12, 14), "test": (21, 23)}[split]
    assert (t >= lo * DAY).all() and (t < hi * DAY).all()
    assert ((t <= end) & (end <= t + H) & (end < (hi + 7) * DAY)).all()
    assert (end[y == 3] == t[y == 3] + H).all() and np.isin(y, [0, 1, 2, 3]).all()
    assert x.shape == (len(y), 8, 35) and a.shape == (len(y), 64)
    assert not x[:, :, SIM].any() and np.isfinite(a).all()
    return x, a, y


def development(holdout):
    groups = range(48, 64) if holdout else range(48)
    parts = ["val"] if holdout else ["train", "val"]
    for k in groups:
        for part in parts:
            yield read_part(Path("data"), k, part)


@torch.no_grad()
def predict(net, x, a):
    net.eval()
    out = []
    for i in range(0, len(a), 4096):
        out.append(
            net(*[transfer(torch.from_numpy(v[i : i + 4096])) for v in (x, a)])
            .cpu()
            .numpy()
        )
    z = np.concatenate(out).astype(float)
    assert np.isfinite(z).all()
    return z


def main():
    file = ROOT / "lock.json"
    if file.exists():
        raise RuntimeError("Preserve locked run")
    x, a, y = [np.concatenate(v) for v in zip(*development(False))]
    vx, va, vy = [np.concatenate(v) for v in zip(*development(True))]
    s = vx[:, -1, 0].astype(int) - 1
    info = dict(
        plan=sha(ROOT / "plan.md"),
        source=sha(__file__),
        train=np.bincount(y).tolist(),
        calibration=np.bincount(vy).tolist(),
        models={},
    )
    print(DEV, info)
    for name, model in NAMES.items():
        torch.manual_seed(917)
        net = factory(model).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), weight_decay=0.015)
        w = torch.tensor([1.0, 3.4, 2.65, 2.55], device=DEV)
        best = -1.0
        history = []
        for i, rate in enumerate([0.004, 0.003, 0.002, 0.001, 0.0005]):
            torch.manual_seed(917 + i)
            net.train()
            opt.param_groups[0]["lr"] = rate
            ids = np.random.default_rng(917 + i).permutation(len(y))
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
                info["models"][name] = dict(**entry, sha256=sha(dest))
        save(ROOT / (name + ".json"), history)
    save(file, info)


if __name__ == "__main__":
    main()
