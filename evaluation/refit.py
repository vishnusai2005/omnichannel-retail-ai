"""Evaluate the locked refits on all three windows and audit earlier predictions."""

import csv
import numpy as np
import torch
from common import Path, read, save, ACTIONS
from training.refit import ROOT, NAMES, read_part, predict, factory, sha, DEV
from training.revised import load_model
from evaluation.transfer import report, intervals
from evaluation.cart import decide

WINDOWS = {
    "Nov 22–23": ("November", "test"),
    "Dec 13–14": ("December", "val"),
    "Dec 22–23": ("December", "test"),
}


def run():
    lock = read(ROOT / "lock.json")
    assert (
        sha(ROOT / "plan.md") == lock["plan"]
        and sha("training/refit.py") == lock["source"]
    )
    assert (
        sha("checkpoints/A-v6.pt")
        == read("experiments/transfer/frozen.json")["sha256"]["A-v6"]
    )
    nets = {"A-v6": load_model("A-v6").to(DEV)}
    for n, model in NAMES.items():
        fn = ROOT / (n + ".pt")
        assert sha(fn) == lock["models"][n]["sha256"]
        nets[n] = factory(model).to(DEV)
        nets[n].load_state_dict(torch.load(fn, map_location="cpu", weights_only=True))
    summary = {}
    for title, (month, split) in WINDOWS.items():
        root = Path("data" if month == "November" else "data/dec/replay/data")
        records = []
        for i in range(64):
            x, a, y = read_part(root, i, split)
            s = x[:, -1, 0].astype(int) - 1
            records.append(
                (
                    y,
                    s,
                    np.full(len(y), i),
                    *[predict(net, x, a) for net in nets.values()],
                )
            )
        y, s, b, z, *outputs = [np.concatenate(v) for v in zip(*records)]
        del records
        predictions = {
            "A-majority": np.zeros_like(y),
            "A-v6": z.argmax(1),
            "Joint": (
                z
                + np.array(read("experiments/targets/locked.json")["offsets"]["Joint"])[
                    s
                ]
            ).argmax(1),
            "cart_rule": decide(z, s, read("experiments/transfer/frozen.json"))[0],
        }
        if split == "test":
            with np.load(f"experiments/transfer/{month}.npz") as data:
                for key, value in {"y": y, "stage": s, "bucket": b}.items():
                    assert np.array_equal(data[key], value)
                for key in read("reports/transfer.json")[month]["models"]:
                    cached = data["rule" if key == "cart_rule" else key]
                    if key in predictions:
                        assert np.array_equal(cached, predictions[key]), key
                    predictions[key] = cached.astype(int)
        else:
            assert len(y) == read(ROOT / "recount.json")["n"]
        for n, out in zip(NAMES, outputs):
            predictions[n + " raw"] = out.argmax(1)
            predictions[n] = (out + np.array(lock["models"][n]["offsets"])[s]).argmax(1)
        models = {}
        for k, p in predictions.items():
            r = report(y, p)
            if split == "test" and k in read("reports/transfer.json")[month]["models"]:
                assert (
                    r["matrix"]
                    == read("reports/transfer.json")[month]["models"][k]["matrix"]
                )
            r["met"] = bool(min(r["accuracy"], r["macro"]) >= 0.90)
            models[k] = r
            print(title, k, len(y), r["accuracy"], r["macro"], r["cart"])
        summary[title] = dict(
            n=len(y),
            models=models,
            intervals={
                k: intervals(y, predictions[k], predictions["Transformer"], b)
                for k in ["A-v6", "Joint", "GRU"]
            },
        )
        np.savez_compressed(
            ROOT / (month + "-" + split + ".npz"), y=y, bucket=b, stage=s, **predictions
        )
    publish(summary)


def publish(summary):
    save("reports/refit.json", summary)
    with open("reports/refit.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Window",
                "Model",
                "N",
                "Accuracy",
                "Macro F1",
                "Both >=90%",
                "Class",
                "Precision",
                "Recall",
                "F1",
                "Actual",
                "TP",
                "FP",
                "FN",
                *["Predicted " + a for a in ACTIONS],
            ]
        )
        for t, d in summary.items():
            for k, m in d["models"].items():
                for c, row in zip(m["classes"], m["matrix"]):
                    w.writerow(
                        [
                            t,
                            k,
                            d["n"],
                            m["accuracy"],
                            m["macro"],
                            m["met"],
                            *c.values(),
                            *row,
                        ]
                    )


if __name__ == "__main__":
    run()
