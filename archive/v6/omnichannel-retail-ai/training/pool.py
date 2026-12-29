"""Final training-only maximum likelihood update for the independent channel parameters."""

from common import *
from training.revised import load_model, tensor_save
from feature_engineering.build import SIM
from torch.nn import functional as F
import torch, numpy as np, sys, time


def counts():
    # (start, availability, pickup, eligible offer level, destination)
    data = np.zeros((3, 2, 2, 7, 3), np.int64)
    for k in range(64):
        s = np.load(f"data/simulated/{k:02}-train.npy", mmap_mode="r")[:, -1].astype(
            "f"
        )
        target, cur = np.load(f"data/simulated/{k:02}-train-labels.npy").T
        valid = target >= 0
        assert np.array_equal(s[:, 0] - 1, cur)
        near = ((s[:, 1] > 0) & (s[:, 2] > 0)).astype("i")
        eligible = np.rint(6 * s[:, 5] * s[:, 6]).astype("i")
        np.add.at(
            data,
            tuple(v[valid] for v in (cur, near, s[:, 3].astype("i"), eligible, target)),
            1,
        )
    assert data.sum() == sum(read("reports/audit.json")["splits"]["train"][:3])
    return data


def refine(name, table):
    m = load_model(name)
    x = torch.zeros((3 * 2 * 2 * 7, 8, 35), dtype=torch.float32)
    cur, near, pick, d = np.indices(table.shape[:-1]).reshape(4, -1)
    x[:, -1, 0] = 1
    x[:, -1, 4] = torch.tensor(cur + 1)
    x[:, -1, 12] = x[:, -1, 13] = torch.tensor(near)
    x[:, -1, 14] = torch.tensor(pick)
    x[:, -1, 16] = torch.tensor(d / 6)
    x[:, -1, 17] = 1
    # components returns float32 indicators; run in training precision.
    target = torch.tensor(table.reshape(-1, 3), dtype=torch.float32) / int(table.sum())
    opt = torch.optim.LBFGS(
        [m.transitions], lr=0.8, max_iter=80, line_search_fn="strong_wolfe"
    )
    for p in m.parameters():
        p.requires_grad_(p is m.transitions)

    def closure():
        opt.zero_grad()
        logp = m(x, torch.zeros(len(x), 64))[:, 4:].log_softmax(1)
        loss = -(target * logp).sum()
        loss.backward()
        return loss

    before = closure().item()
    opt.step(closure)
    after = closure().item()
    assert after <= before + 1e-6
    tensor_save(m.state_dict(), f"checkpoints/{name}.pt")
    print(name, before, after, m.transitions.tolist())
    return {
        "initial_channel_nll": before,
        "final_channel_nll": after,
        "training_rows": int(table.sum()),
    }


if __name__ == "__main__":
    tab = counts()
    for n in sys.argv[1:]:
        target = Path("experiments/v6/" + n + ".refit.json")
        if not target.exists():
            t = time.monotonic()
            r = refine(n, tab)
            save(target, dict(**r, seconds=time.monotonic() - t))
