from common import *
from training.run import DEV, transfer, score, tensor_save
from training.data import stream
from models.horizon import factory
import torch, numpy as np, time, psutil, sys
from torch.nn import functional as F
from scipy.special import softmax
from sklearn.metrics import average_precision_score
from feature_engineering.build import SIM


def batches(split, sim, epoch=None, extended=False):
    # Preserve exactly the v1 example order, including carried remainders.
    rng = np.random.default_rng(303 + (epoch or 0))
    ids = np.arange(64)
    if epoch is not None:
        rng.shuffle(ids)

    def extras():
        for i in ids:
            z = np.load(f"data/v2/{i:02}-{split}.npy")
            if extended:
                z = np.column_stack([z, np.load(f"data/v4/{i:02}-{split}.npy")])
            if extended == 64:
                z = np.column_stack([z, np.load(f"data/v6/{i:02}-{split}.npy")])
            if epoch is not None:
                z = z[rng.permutation(len(z))]
            yield z

    source = iter(extras())
    buf = np.empty((0, 64 if extended == 64 else 40 if extended else 16), "f2")
    for x, y in stream(split, sim, epoch):
        if len(buf) < len(x):
            buf = np.concatenate((buf, next(source)))
        aux, buf = buf[: len(x)], buf[len(x) :]
        yield x, torch.from_numpy(aux), y
    assert len(buf) == 0 and next(source, None) is None


def load_model(name):
    model = factory(name)
    model.load_state_dict(
        torch.load("checkpoints/" + name + ".pt", map_location="cpu", weights_only=True)
    )
    return model.eval()


@torch.no_grad()
def infer2(m, split):
    m.eval()
    pred = []
    actual = []
    for x, z, y in batches(
        split, m.sim, extended=len(m.extra) if hasattr(m, "variant") else False
    ):
        pred.append(m(transfer(x), transfer(z)).cpu().numpy())
        actual.append(y.numpy())
    return np.concatenate(pred), np.concatenate(actual)


def objective(logits, y, w):
    loss = F.cross_entropy(logits[:, :4], y[:, 0], weight=w)
    if logits.shape[1] > 4:
        z = logits[:, 4:]
        stay = z.softmax(1).gather(1, y[:, 2:3]).flatten().clamp(1e-5, 1 - 1e-5)
        active = (y[:, 1] >= 0).float()
        binary = F.binary_cross_entropy(
            stay, (y[:, 1] == y[:, 2]).float(), reduction="none"
        )
        loss = (
            loss
            + F.cross_entropy(z, y[:, 1], ignore_index=-1)
            + 0.5 * (active * binary).sum() / active.sum().clamp_min(1)
        )
    return loss


def run(name, epochs=4):
    path = "checkpoints/" + name
    resume = path + ".state"
    sim = name[0] == "B"
    torch.manual_seed(317)
    m = factory(name).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), weight_decay=0.015)
    counts = np.array(read("reports/audit.json")["splits"]["train"])
    w = torch.tensor(
        (counts.max() / counts)
        ** (np.array([0, 0.36, 0.36, 0.68]) if m.robust else 0.48),
        dtype=torch.float32,
        device=DEV,
    )
    if hasattr(m, "variant"):
        w = torch.tensor(
            [1.0, 4.6, 3.4, 3.75] if m.variant == 4 else [1.0, 5.1, 3.15, 3.35],
            device=DEV,
        )
        if m.variant >= 6:
            weights = {
                6: [1.0, 3.4, 2.65, 2.55],
                7: [1.0, 3.85, 2.85, 2.85],
                8: [1.0, 4.3, 2.28, 2.45],
            }
            w = torch.tensor(weights[m.variant], device=DEV)
        if sim:
            opt = torch.optim.AdamW(
                [
                    {
                        "params": [
                            p for n, p in m.named_parameters() if n != "transitions"
                        ]
                    },
                    {"params": [m.transitions], "mult": 6.0},
                ],
                lr=0.004,
                weight_decay=0.015,
            )
    history = []
    best = -1
    if Path(resume).exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        history = state["history"]
        best = state["best"]
        m.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
    proc = psutil.Process()
    for e in range(len(history), epochs):
        torch.manual_seed(317 + e)
        rate = [0.004, 0.003, 0.0015, 0.0006][e]
        for g in opt.param_groups:
            g["lr"] = rate * g.get("mult", 1.0)
        t = time.monotonic()
        m.train()
        total = torch.zeros((), device=DEV)
        n = 0
        proc.cpu_percent()
        for x, z, y in batches(
            "train", sim, e, extended=len(m.extra) if hasattr(m, "variant") else False
        ):
            opt.zero_grad(set_to_none=True)
            loss = objective(m(transfer(x), transfer(z)), y.to(DEV), w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            n += len(y)
            total += loss.detach() * len(y)
        avg = total.item() / n
        duration = time.monotonic() - t
        assert n == sum(counts) and np.isfinite(avg)
        p, v = infer2(m, "val")
        assert len(v) == sum(read("reports/audit.json")["splits"]["val"])
        valid = objective(torch.from_numpy(p), torch.from_numpy(v), w.cpu()).item()
        f = score(v[:, 0], p[:, :4].argmax(1), 4)
        c = ap = online = None
        if sim:
            ok = v[:, 1] >= 0
            true, cur = v[ok, 1:].T
            pr = softmax(p[ok, 4:], axis=1)
            c = score(true, pr.argmax(1), 3)
            ap = float(
                average_precision_score(true != cur, 1 - pr[np.arange(len(cur)), cur])
            )
            online = float(
                average_precision_score(true[cur != 2] == 2, pr[cur != 2, 2])
            )
        quality = 0.5 * f + 0.15 * c + 0.20 * ap + 0.15 * online if sim else f
        acc = float((v[:, 0] == p[:, :4].argmax(1)).mean())
        if hasattr(m, "variant"):
            quality = (
                0.75 * f + 0.25 * acc
                if not sim
                else 0.45 * f + 0.15 * acc + 0.1 * c + 0.15 * ap + 0.15 * online
            )
        if getattr(m, "variant", 0) >= 6:
            quality = f + 0.42 * acc - 1.5 * max(0, 0.742 - acc)
            if sim:
                quality += ap + online
        r = dict(
            action_accuracy=acc,
            model=name,
            epoch=e + 1,
            lr=rate,
            device=DEV,
            examples=n,
            seed=317,
            train_loss=avg,
            val_loss=valid,
            action_f1=f,
            channel_f1=c,
            switch_ap=ap,
            online_ap=online,
            score=quality,
            seconds=duration,
            validation_seconds=time.monotonic() - t - duration,
            rows_sec=n / duration,
            parameters=sum(q.numel() for q in m.parameters()),
            cpu_pct=proc.cpu_percent(),
            rss_mb=proc.memory_info().rss / 1e6,
            gpu_mb=torch.mps.driver_allocated_memory() / 1e6 if DEV == "mps" else 0,
        )
        print(json.dumps(r), flush=True)
        history.append(r)
        if getattr(m, "variant", 0) >= 6:
            tensor_save(m.state_dict(), f"experiments/v6/{name}.{e + 1}.pt")
            np.save(f"experiments/v6/{name}.{e + 1}.npy", p)
        if quality > best:
            best = quality
            tensor_save(m.state_dict(), path + ".pt")
        tensor_save(
            dict(
                model=m.state_dict(), opt=opt.state_dict(), best=best, history=history
            ),
            resume,
        )
        save("experiments/" + name + ".json", history)
    load_model(name)
    if DEV == "mps":
        torch.mps.empty_cache()


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
