from common import *
from models.network import build, load
from training.data import stream
import os, torch, psutil, time, numpy as np, optuna, random
from torch.nn import functional as F

torch.set_num_threads(3)
DEV = os.getenv("DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")
EPOCHS = 2


def tensor_save(o, p):
    torch.save(o, p + ".tmp")
    os.replace(p + ".tmp", p)


def score(y, p, k):
    cm = np.bincount(k * y + p, minlength=k * k).reshape(k, k)
    return float(np.mean(2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)))


def transfer(x):
    return x.to(DEV).float()


@torch.no_grad()
def infer(m, split, limit=64):
    m.eval()
    out = []
    actual = []
    t = time.perf_counter()
    for x, y in stream(split, m.sim, limit=limit):
        out.append(m(transfer(x)).cpu().numpy())
        actual.append(y.numpy())
    return np.concatenate(out), np.concatenate(actual), time.perf_counter() - t


def loss_fn(l, y, w):
    a = F.cross_entropy(l[:, :4], y[:, 0], weight=w)
    return (
        a
        if l.shape[1] == 4
        else a + F.cross_entropy(l[:, 4:], y[:, 1], ignore_index=-1)
    )


def run(name, lr, tag=None, epochs=EPOCHS):
    tag = tag or name
    path = "checkpoints/" + tag
    resume = path + ".state"
    torch.manual_seed(21)
    np.random.seed(21)
    random.seed(21)
    m = build(name).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.003)
    audit = read("reports/audit.json")["splits"]
    counts = np.array(audit["train"])
    w = torch.tensor((counts.max() / counts) ** 0.40, dtype=torch.float32, device=DEV)
    history = []
    best = -1
    start = 0
    if Path(resume).exists():
        s = torch.load(resume, map_location="cpu", weights_only=False)
        history = s["history"]
        start = len(history)
        best = s["best"]
        m.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
    process = psutil.Process()
    for e in range(start, epochs):
        if len(history) >= 2 and history[-1]["score"] < best:
            break
        m.train()
        t = time.monotonic()
        n = 0
        total = torch.zeros((), device=DEV)
        rate = lr * (0.5**e)
        for group in opt.param_groups:
            group["lr"] = rate
        process.cpu_percent()
        for i, (x, y) in enumerate(stream("train", m.sim, e)):
            opt.zero_grad(set_to_none=True)
            l = m(transfer(x))
            loss = loss_fn(l, y.to(DEV), w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            total += loss.detach() * len(x)
            n += len(x)
            if i % 100 == 0:
                print(
                    json.dumps(
                        dict(model=tag, epoch=e + 1, examples=n, loss=total.item() / n)
                    ),
                    flush=True,
                )
        avg = total.item() / n
        seconds = time.monotonic() - t
        assert n == sum(counts) and np.isfinite(avg)
        p, y, vt = infer(m, "val")
        assert len(y) == sum(audit["val"])
        valid = loss_fn(torch.from_numpy(p), torch.from_numpy(y), w.cpu()).item()
        f = score(y[:, 0], p[:, :4].argmax(1), 4)
        ok = y[:, 1] >= 0
        c = score(y[ok, 1], p[ok, 4:].argmax(1), 3) if m.sim else None
        s = (f + c) / 2 if m.sim else f
        r = dict(
            model=tag,
            device=DEV,
            epoch=e + 1,
            parameters=sum(q.numel() for q in m.parameters()),
            lr=rate,
            train_loss=avg,
            val_loss=valid,
            action_f1=f,
            channel_f1=c,
            score=s,
            seconds=seconds,
            validation_seconds=vt,
            examples=n,
            rows_sec=n / seconds,
            rss_mb=process.memory_info().rss / 1e6,
            cpu_pct=process.cpu_percent(),
            gpu_mb=torch.mps.driver_allocated_memory() / 1e6 if DEV == "mps" else 0,
        )
        print(json.dumps(r), flush=True)
        history.append(r)
        if s > best:
            best = s
            tensor_save(m.state_dict(), path + ".pt")
        tensor_save(
            dict(
                history=history, model=m.state_dict(), best=best, opt=opt.state_dict()
            ),
            resume,
        )
        save("experiments/" + tag + ".json", history)
        with open("PROJECT_STATUS.md", "a") as log:
            log.write(
                f"\n- {tag} epoch {e + 1}, {n:,} training anchors, validation score {s:.5f}. Best weights at {path}.pt.\n"
            )
    return best


def main():
    print(DEV, flush=True)
    # Two full-cohort trials. Compare on validation, never use the test split here.
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.GridSampler({"lr": [0.003, 0.007]}, seed=21),
    )

    def objective(trial):
        lr = trial.suggest_categorical("lr", [0.003, 0.007])
        return run("B-full", lr, "trial" + str(trial.number), 1)

    study.optimize(objective, n_trials=2)
    import shutil

    lr = study.best_params["lr"]
    save(
        "experiments/search.json",
        dict(
            lr=lr, trial=study.best_trial.number, scores=[z.value for z in study.trials]
        ),
    )
    if not Path("checkpoints/B-full.state").exists():
        for ext in [".pt", ".state"]:
            shutil.copyfile(
                f"checkpoints/trial{study.best_trial.number}" + ext,
                "checkpoints/B-full" + ext,
            )
    for exp, variants in [
        (
            "B",
            [
                "full",
                "order",
                "gru",
                "linear",
                "no_inventory",
                "no_promo",
                "no_time",
                "no_behavior",
                "no_channel",
            ],
        ),
        ("A", ["full", "order", "gru", "linear"]),
    ]:
        for v in variants:
            name = exp + "-" + v
            run(name, 0.025 if v == "linear" else lr)
            load(name)
            if DEV == "mps":
                torch.mps.empty_cache()
    save("experiments/complete.json", dict(training=True))


if __name__ == "__main__":
    main()
