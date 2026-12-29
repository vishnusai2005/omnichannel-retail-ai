"""V4 input, chronology, probability, calibration and frozen-score checks."""

import numpy as np
import polars as pl
import torch

from common import DAY, H, read
from evaluation.v4_policy import CART_FLOOR, apply, scale
from evaluation.v4_study import THRESHOLDS, detail
from feature_engineering.v4_prior import anchors, median
from feature_engineering.v4_source import RANGES, RUN
from feature_engineering.v4_study import NAMES, encode
from models.v4_hybrid import TransformerV4, objective
from training.v4_common import digest


def test_history_ties_and_product_identity():
    # Rows 4 and 5 share a second. Each decision can see only rows 0–3 and itself.
    t = np.array([10, 12, 18, 30, 42, 42, 60], dtype="i4")
    u = np.ones(len(t), dtype="i8")
    p = np.array([32, 4128, 8224, 8224, 99, 32, 87], dtype="i4")
    a = np.array([0, 0, 0, 1, 0, 1, 2], dtype="i1")
    pr = np.array([20, 22, 15, 12, 2, 19, 4], dtype="f")
    data = (u, t, a, p, u, u.astype("u8"), pr, u.astype("u8"), p % 8192, p % 8192)
    z, seq, n = encode(*data, np.array([5]))
    before = [0, 1, 2, 3, 5]
    zp, sp, npast = encode(*(q[before] for q in data), np.array([4]))
    assert np.array_equal(z, zp) and np.array_equal(seq, sp) and n[0] == npast[0] == 5
    assert len(set(map(tuple, seq[:3, 1:3]))) == 3
    assert np.allclose(z[0, 11:14], np.log1p([12, 24, 30]))
    assert z[0, 19] == 1 and z[0, 20] == 3 and z[0, 21] == 3
    assert np.isclose(z[0, 22], 19 / 19)
    assert z[0, 25] == 0 and z[0, 9] == 5 and len(NAMES) == 80


def test_target_timing_and_median():
    # Event exactly seven days later qualifies. One second later does not.
    frame = pl.DataFrame(
        {"u": [1, 1, 1, 2, 2], "t": [1, 1, 1 + H, 1, 2 + H], "a": [0, 1, 2, 0, 2]}
    )
    _, y, end = anchors(frame, 0, DAY)
    assert y.tolist() == [2, 2, 3] and end.tolist() == [1 + H] * 3
    hist = pl.DataFrame(
        {"c": [1, 1, 2, 2], "price": [1.0, 7.0, 1.0, 5.0], "n": [3, 3, 1, 4]}
    )
    assert median(hist).sort("c")["median"].to_list() == [4.0, 5.0]


def test_both_heads_and_mask():
    torch.manual_seed(265)
    torch.set_num_threads(2)
    x = torch.randint(1, 4, (6, 32, 8), dtype=torch.int32)
    z = torch.randn(6, 80)
    x[:, :20] = 0
    for loss in ("multi", "focal"):
        m = TransformerV4(conditional=loss == "multi").eval()
        assert (
            len(m.layers) == 3
            and m.layers[0].norm_first
            and m.layers[0].self_attn.num_heads == 4
        )
        r = m(x, z)
        p = m.log_probs(r).exp()
        assert torch.allclose(p.sum(1), torch.ones(6), atol=1e-6)
        assert torch.allclose(m(x[:, 20:], z), r, atol=1e-5)
        if loss == "multi":
            assert torch.allclose(p[:, 3], 1 - r[:, 0].sigmoid(), atol=1e-6)
            assert torch.allclose(
                p[:, :3], r[:, 0:1].sigmoid() * r[:, 1:].softmax(1), atol=1e-6
            )
        val = objective(m, r, torch.tensor([0, 0, 1, 2, 3, 3]), loss, torch.ones(4))
        val.backward()
        assert torch.isfinite(val) and all(
            torch.isfinite(v.grad).all() for v in m.parameters()
        )


def test_prior_cutoffs_and_history():
    assert RANGES["train"][1] - RANGES["train"][0] == 21 * DAY
    for left, right in [("train", "valid"), ("valid", "test")]:
        assert RANGES[left][1] + H <= RANGES[right][0]
    for name, d in read(RUN / "priors.json").items():
        assert d["asof"] == RANGES["train" if name == "train" else "valid"][0]
        assert d["last_end"] < d["asof"] and d["max_feature_time"] + H < d["asof"]
    for name, stats in read(RUN / "audit-development.json").items():
        assert stats["n"] == read(RUN / "development-inputs.json")["counts"][name][0]
        assert (
            stats["history_checks"] >= 1024
            and stats["distinct_products"] == stats["v4_unique_pairs"]
        )
    assert read(RUN / "scaler.json")["n"] == 6698263
    assert (
        digest("experiments/v3_study/predictions.npz")
        == "cac17d3e455ebf3469da5ca6408df4c0a8ea2a0523690d12dd639bdca8235d19"
    )


def test_lock_and_december_policies():
    from evaluation.v4_freeze import check
    from training.v4_common import labels

    spec = check()
    y, s, k = labels("valid")
    cal = k % 2 == 0
    assert cal.sum() == 475884 and (~cal).sum() == 475339
    raw = np.load(RUN / ("main-" + spec["loss"] + "-valid.npy"))
    gb = np.load(RUN / "gbdt-valid.npy")
    for name, policy in spec["policies"].items():
        a = scale(gb if name == "LightGBM" else raw, s, policy["temperature"])
        b = scale(gb, s, policy["second_temperature"]) if name == "Hybrid" else None
        p, conf = apply(policy, s, a, b)
        assert np.all((conf >= 0) & (conf <= 1))
        assert policy["calibration"]["cart_recall"] >= CART_FLOOR
        for tag, ix in [("calibration", cal), ("selection", ~cal)]:
            cm = np.zeros((4, 4), dtype=np.int64)
            np.add.at(cm, (y[ix], p[ix]), 1)
            score = detail(cm)
            assert np.allclose(
                [score["accuracy"], score["f1"], score["cart_recall"]],
                [policy[tag][key] for key in ["accuracy", "macro_f1", "cart_recall"]],
            )


def test_january_reproduction():
    from scipy.special import softmax
    from sklearn.metrics import precision_recall_fscore_support

    spec = read(RUN / "locked.json")
    results = read("reports/hybrid.json")
    audit = read(RUN / "audit-test.json")["test"]
    assert (
        audit["n"] == 2308236 and audit["distinct_products"] == audit["v4_unique_pairs"]
    )
    with (
        np.load(RUN / "predictions.npz") as out,
        np.load("experiments/v3_study/predictions.npz") as base,
    ):
        y = out["truth"]
        s = out["stage"]
        assert np.array_equal(base["y"], y) and np.array_equal(
            base["prediction"], out["V3"]
        )
        assert np.array_equal(s, base["stage"]) and np.array_equal(
            base["no_prior"], out["cold"]
        )
        assert np.array_equal(base["day"], out["day"]) and np.array_equal(
            base["bucket"], out["shard"]
        )
        for name, row in results["models"].items():
            pred = out[name]
            confidence = out[name + "_confidence"]
            pr, rc, f, _ = precision_recall_fscore_support(
                y, pred, labels=range(4), average=None, zero_division=0
            )
            assert np.allclose(
                [pr.mean(), rc.mean(), f.mean(), (pred == y).mean(), rc[1]],
                [
                    row["precision"],
                    row["recall"],
                    row["f1"],
                    row["accuracy"],
                    row["cart_recall"],
                ],
            )
            assert np.allclose(f, row["class_f1"])
            for key, mask in [
                ("cold", out["cold"]),
                ("after_cart", s == 1),
                ("after_purchase", s == 2),
            ]:
                cm = np.zeros((4, 4), dtype="i8")
                np.add.at(cm, (y[mask], pred[mask]), 1)
                assert cm.tolist() == row["groups"][key]["confusion"]
            last = len(y)
            for threshold, r in zip(THRESHOLDS, results["curves"][name], strict=True):
                ok = confidence >= threshold
                assert r["threshold"] == threshold and r["n"] == ok.sum() <= last
                assert np.isclose(r["coverage"], ok.mean())
                last = r["n"]
                if not last:
                    assert r["accuracy"] is None and r["f1"] is None
                    continue
                cm = np.zeros((4, 4), dtype="i8")
                np.add.at(cm, (y[ok], pred[ok]), 1)
                f = 2 * np.diag(cm) / np.maximum(1, cm.sum(1) + cm.sum(0))
                assert np.isclose(r["accuracy"], np.trace(cm) / last) and np.isclose(
                    r["f1"], f.mean()
                )
            if name == "V3":
                assert np.allclose(
                    confidence,
                    softmax(base["logits"].astype("f8"), axis=1)[
                        np.arange(len(y)), pred
                    ],
                )
            else:
                rule = spec["policies"][name]
                first = np.load(
                    RUN / ("gbdt-test.npy" if name == "LightGBM" else "v4-test.npy")
                )
                p = scale(first, s, rule["temperature"])
                if name == "Hybrid":
                    w = np.array(rule["mix"])[s, None]
                    p = w * p + (1 - w) * scale(
                        np.load(RUN / "gbdt-test.npy"), s, rule["second_temperature"]
                    )
                assert np.array_equal(
                    pred, (p * np.asarray(rule["multipliers"])[s]).argmax(1)
                )
                assert np.allclose(confidence, p[np.arange(len(y)), pred])


def test_truncation_excludes_full_peer_group_and_preserves_gaps():
    # The anchor at t=41 has both a preceding and a following peer at the same second.
    t = np.r_[np.arange(1, 41), 41, 41, 41, 42, 43].astype("i4")
    n = len(t)
    same = np.ones(n, dtype="i8")
    actions = np.zeros(n, dtype="i1")
    actions[40:44] = [2, 1, 2, 1]
    products = np.arange(100, 100 + n, dtype="i4")
    prices = np.full(n, 20, dtype="f")
    prices[41] = 30
    z, seq, lens = encode(
        same, t, actions, products, same, same, prices, same, same, same, np.array([41])
    )
    assert lens.tolist() == [32]
    assert seq[:, 1].tolist() == list(range(109, 140)) + [141]
    assert seq[-1, 0] == 2 and seq[-1, 7] == 0
    assert (seq[:-1, 7] > 0).all() and (seq[:, 6] == int(1000 * np.log(2))).all()
    r = dict(zip(NAMES, z[0]))
    assert r["purchase_count"] == r["cart_count"] == 0
    assert r["session_count"] == 41 and r["view_count"] == r["repeat_category"] == 40
    assert np.isclose(r["velocity"], 24) and np.isclose(r["relative_user"], 1.5)


def test_return_history_uses_only_mature_window():
    # The return at day 2 is visible but cannot enter a mature rate until after day 7.
    t = np.array([0, 2 * DAY, 7 * DAY, 8 * DAY, 11 * DAY], dtype="i4")
    n = len(t)
    same = np.ones(n, dtype="i8")
    a = np.array([1, 2, 0, 0, 0], dtype="i1")
    z, _, _ = encode(
        same,
        t,
        a,
        same,
        same,
        same,
        same.astype("f"),
        same,
        same,
        same,
        np.array([2, 3, 4]),
    )
    assert z[:, 18].tolist() == [0, 1, 2]
    assert z[:, 17].tolist() == [-1, 1, 1]
    assert np.isclose(z[-1, 15], 8 / 3) and np.isclose(z[-1, 16], 2.0)
    assert np.allclose(z[-1, 23:25], np.log1p([11 * DAY, 9 * DAY]))


def test_smoothed_item_brand_category_priors_and_backoff():
    from feature_engineering.v4_prior import rates

    totals = {
        "views": 100,
        "carts": 10,
        "n": 120,
        "vc": 5,
        "cp": 4,
        "inactive": 24,
        "exit": 12,
    }
    tables = {}
    for field in "pbc":
        counts = {
            field: [11],
            "views": [10],
            "carts": [4],
            "n": [15],
            "vc": [3],
            "cp": [2],
            "inactive": [1],
            "exit": [1],
        }
        if field == "c":
            counts["median"] = [9.0]
        tables[field] = pl.DataFrame(counts)
    rows = pl.DataFrame(
        {"p": [11, 21], "c": [11, 21], "b": [11, 21], "price": [18.0, 22.0]}
    )
    r = rates(rows, (totals, tables))
    for i in range(0, 15, 5):
        assert np.allclose(r[1, i : i + 5], [0.05, 0.4, 0.2, 0.12, 0.0])
        assert np.allclose(
            r[0, i : i + 5],
            [
                (3 + 32 * 0.05) / 42,
                (2 + 16 * 0.4) / 20,
                (1 + 48 * 0.2) / 63,
                (1 + 48 * 0.12) / 58,
                np.log1p(15),
            ],
        )
    assert r[:, 15].tolist() == [9.0, 0.0] and r[:, 17].tolist() == [1.0, 0.0]
