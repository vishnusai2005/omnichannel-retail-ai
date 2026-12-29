import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, log_loss, precision_recall_fscore_support

from common import DAY, H, read
from feature_engineering.v3_study import BLOCKS, START, STUDY, inputs
from training.v3_study import CONFIGS, digest, get_model, load


def test_v3_architecture_and_freeze():
    lock = read(STUDY / "locked.json")
    assert all(digest(k) == v for k, v in lock["hashes"].items())
    assert lock["sha256"] == digest(lock["checkpoint"])
    assert len(CONFIGS) == 6
    prev = torch.load("checkpoints/A-v3.pt", map_location="cpu", weights_only=True)
    state = torch.load(lock["checkpoint"], map_location="cpu", weights_only=True)
    for config in CONFIGS:
        model = get_model(config)
        assert type(model.encoder) == torch.nn.TransformerEncoderLayer
        assert model.encoder.self_attn.num_heads == 2 and model.pos.shape == (8, 24)
        assert model.action.out_features == 4 and model.extra.numel() == 16
        assert sum(v.numel() for v in model.parameters()) == 149020
        assert set(prev) == set(state) == set(model.state_dict())
        assert all(prev[k].shape == state[k].shape for k in state)
        model.load_state_dict(state, strict=True)


def test_v3_prefix_replay_excludes_later_and_simultaneous():
    # Anchor at row two. Row one has the same timestamp.
    u = np.array([10, 10, 10, 10])
    t = np.array([1, 6, 6, 8], dtype="i4")
    a = np.array([0, 0, 1, 2], dtype="i4")
    p = np.array([2552, 2215, 2552, 2552])
    price = np.array([2.0, 3.0, 5.0, 6.0])
    sess = np.ones(len(t), dtype="uint64")
    args = (u, t, a, p, p, p, price, sess)
    x, z = inputs(*args, np.array([2]))
    xp, zp = inputs(*(q[[0, 2]] for q in args), np.array([1]))
    assert np.array_equal(x, xp) and np.array_equal(z, zp)
    assert x[0, -1, 1] == 2553 and np.float16(2553).item() != 2553
    assert np.count_nonzero(x[0, :, 0]) == 2


def test_v3_validation_and_order():
    windows = {}
    for month, blocks in BLOCKS.items():
        for split, lo, hi in blocks:
            windows.setdefault(split, []).append(
                (START[month] + lo * DAY, START[month] + hi * DAY)
            )
    for a, b in [("train", "valid"), ("valid", "test")]:
        assert max(e for _, e in windows[a]) + H <= min(t for t, _ in windows[b])
    files = list(STUDY.glob("screen-*.json"))
    assert len(files) == 6
    ordered = sorted(
        (read(f) for f in files), key=lambda a: a["best"]["rank"], reverse=True
    )
    full = [read(f) for f in STUDY.glob("refit-*.json")]
    assert {f["config"]["name"] for f in full} == {
        q["config"]["name"] for q in ordered[:2]
    }
    best = max(full, key=lambda a: a["best"]["rank"])
    assert best == read(STUDY / "locked.json")["selection"]
    for d in ordered + full:
        assert d["best"] == max(d["history"], key=lambda e: e["rank"])
        assert np.allclose(
            d["weights"],
            (max(d["counts"]) / np.asarray(d["counts"])) ** d["config"]["power"],
        )
    v = load("valid")
    mask = v["shard"] % 2 == 0
    assert not set(v["shard"][mask]) & set(v["shard"][~mask])
    report = read("reports/transformer_v3.json")
    assert (
        report["calibration"]["n"] == mask.sum()
        and report["validation"]["n"] == (~mask).sum()
    )
    assert report["train"]["n"] == sum(best["counts"])


def test_v3_reconstruct_decisions_and_metrics():
    from scipy.special import softmax

    info = read(STUDY / "locked.json")["selection"]
    report = read("reports/transformer_v3.json")
    with np.load(STUDY / "predictions.npz") as data:
        y = data["y"]
        z = data["logits"].astype("f8")
        s = data["stage"]
        row = info["best"]
        chosen = z + np.array(row["offsets"])[s] if row["rule"] == "adjusted" else z
        assert np.array_equal(chosen.argmax(1), data["prediction"])
        assert np.array_equal(z.argmax(1), data["raw"])
        assert len(y) == report["audit"]["jan"]["forecasts"]
        weights = np.asarray(info["weights"])[y]
        probs = softmax(z, axis=1)
        assert np.isclose(log_loss(y, probs), report["test"]["loss"])
        assert np.isclose(
            log_loss(y, probs, sample_weight=weights), report["test"]["weighted_loss"]
        )
        for name, col in [
            ("test", "prediction"),
            ("raw", "raw"),
            ("original_v3", "reference"),
            ("file_order", "prediction"),
        ]:
            target = y if name != "file_order" else data["original"]
            pred = data[col]
            r = report[name]
            assert np.array_equal(confusion_matrix(target, pred), r["counts"])
            pr, rec, f, _ = precision_recall_fscore_support(
                target, pred, average="macro", zero_division=0
            )
            assert np.allclose(
                [pr, rec, f, np.mean(target == pred)],
                [r["precision"], r["recall"], r["f1"], r["accuracy"]],
            )
        assert report["passed"] == bool(
            report["test"]["accuracy"] >= 0.85 and report["test"]["f1"] >= 0.80
        )
        for day in range(8, 15):
            mask = data["day"] == day
            assert np.array_equal(
                confusion_matrix(y[mask], data["prediction"][mask]),
                report["days"][str(day)]["counts"],
            )
    with Path("reports/transformer_v3.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["Sample"] == "test"]
        assert len(rows) == 4
        assert np.allclose(
            [float(r["F1"]) for r in rows], [q["f1"] for q in report["test"]["classes"]]
        )


def test_v3_locked_checkpoint_replays_scored_shard():
    from feature_engineering.v3_study import OUT
    from scripts.predict_v3 import predict_action

    with np.load(OUT / "jan-7-00.npz") as d:
        n = len(d["y"])
        x = d["x"].astype("f")
        x[:, :, 1] = d["product"]
        logits, raw, selected = predict_action(x, d["z"])
    with np.load(STUDY / "predictions.npz") as rows:
        assert np.allclose(rows["logits"][:n], logits, atol=5e-5)
        assert np.array_equal(rows["raw"][:n], raw)
        assert np.array_equal(rows["prediction"][:n], selected)
