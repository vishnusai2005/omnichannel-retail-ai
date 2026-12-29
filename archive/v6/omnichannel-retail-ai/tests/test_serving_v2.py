"""Verify checkpoint-to-API consistency and that the deployment uses frozen validation settings."""

from common import *
from backend.main import app
from fastapi.testclient import TestClient
from evaluation.repeat import digest
from training.revised import load_model
import numpy as np, torch
from scipy.special import softmax


def test_study():
    lock = read("experiments/v6/locked.json")
    assert lock["config"] == read("reports/selection.json")
    metrics = read("reports/metrics.json")
    assert [m["name"] for m in metrics] == lock["config"]["models"]
    for r in metrics:
        name = r["name"]
        rule = lock["rules"][name]
        assert rule["n"] == 727175 and rule["sha256"] == digest(name)
        assert (
            r["action"]["n"] == 595747
            and r["action"]["temperature"] == rule["action"]["temperature"]
        )
        assert r["action_policy"]["offset"] == rule["policy"]["offset"]
        if name.startswith("B"):
            assert r["channel"]["n"] == 487375
            for k, v in r["switch"].items():
                assert v["threshold"] == rule["switch"][k]["f1"]
                assert v["at_balanced"]["threshold"] == rule["switch"][k]["balanced"]
                assert 0 <= v["ap"] <= 1


def test_live_model_outputs():
    c = TestClient(app)
    key = "d260edb7b1cf"
    x = next(v["x"] for v in read("data/features/00/gallery.json") if v["id"] == key)
    extra = (
        read("data/features/gallery-v2.json")[key]
        + read("data/features/gallery-v4.json")[key]
        + read("data/features/gallery-v6.json")[key]
    )
    for exp in "AB":
        name = read("reports/selection.json")[exp]
        m = load_model(name)
        metrics = read("reports/" + name + ".json")
        with torch.no_grad():
            z = m(
                *[torch.tensor(np.array([v], dtype="f2")).float() for v in (x, extra)]
            )[0].numpy()
        pred = c.post("/predict", json=dict(id=key, experiment=exp)).json()
        assert pred["model"] == name
        assert np.allclose(
            list(pred["action"].values()),
            softmax(z[:4] / metrics["action"]["temperature"]),
            atol=1e-6,
        )
        if exp == "B":
            p = softmax(z[4:] / metrics["channel"]["temperature"])
            assert np.allclose(list(pred["channel"].values()), p, atol=1e-6)
            assert np.isclose(1 - p[int(x[-1][4]) - 1], pred["switch"])
            assert pred["switch_flag"] == (pred["switch"] >= pred["switch_cutoff"])
        exp_result = c.post("/explain", json=dict(id=key, experiment=exp)).json()
        assert len(exp_result["features"]) == 99 and abs(exp_result["residual"]) < 0.001


def test_retrospective_data_separate():
    client = TestClient(app)
    key = "d260edb7b1cf"
    req = dict(id=key, experiment="A")
    before = client.post("/predict", json=req).json()
    follow = client.get("/customers/" + key + "/outcome").json()
    assert 0 <= follow["seconds"] <= H
    assert "seconds" not in before and "outcome" not in before
    assert before == client.post("/predict", json=req).json()
    for doc in ["report", "paper", "presentation"]:
        assert client.get("/study/" + doc).content.startswith(b"%PDF")
    assert client.get("/customers/000000000000/outcome").status_code == 404


def test_explanation_focus():
    c = TestClient(app)
    req = {"id": "d260edb7b1cf", "experiment": "B"}
    action = c.post("/predict", json=req).json()["action_label"]
    for target in ["action", "store"]:
        response = c.post("/explain", json={**req, "target": target}).json()
        assert response["target"] == (
            action if target == "action" else "Store given another interaction"
        )
        assert abs(response["residual"]) < 0.001
    assert (
        c.post(
            "/explain", json={**req, "target": "store", "experiment": "A"}
        ).status_code
        == 422
    )


def test_history_comparison():
    client = TestClient(app)
    key = "d260edb7b1cf"
    result = client.get(f"/customers/{key}/forecasts").json()
    assert [row["model"] for row in result] == [
        "A-v3",
        "A-v4",
        read("reports/selection.json")["A"],
    ]
    assert all(
        abs(sum(row["action"].values()) - 1) < 1e-6 and "outcome" not in row
        for row in result
    )
    assert (
        result[-1]["action"]
        == client.post("/predict", json={"id": key, "experiment": "A"}).json()["action"]
    )
