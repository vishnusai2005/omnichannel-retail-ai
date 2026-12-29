from common import *
from evaluation.cart import decide, metrics, matrix, LOCK
from fastapi.testclient import TestClient
from backend.main import app
import numpy as np

client = TestClient(app)


def test_frozen_validation_only():
    rule = read(LOCK)
    assert rule["n"] == 727175 and rule["cutoff"] == 0.125
    assert len(rule["sha256"]) == 12
    assert (metrics(np.array(rule["selected"])) >= metrics(np.array(rule["raw"]))).all()
    assert read("reports/transfer.json")["rule"] == rule


def test_scores_and_cutoff():
    scores = np.array([[0, 0, 0, 0], [1, 5, 0, 0], [0, 0, 2, 0]], float)
    d, p = decide(scores, np.arange(3), read(LOCK))
    assert p[1] > 0.125 and p[2] < 0.125
    assert d[2] == 2 and d[1] == 1
    assert (decide(scores + 9, np.arange(3), read(LOCK))[0] == d).all()


def test_dashboard_records():
    data = client.get("/study-transfer").json()
    assert data["source"]["valid"] == sum(data["source"]["daily"]) == 67542878
    assert data["December"]["n"] == 951223
    assert (
        client.get("/export/transfer").content
        == Path("reports/transfer.csv").read_bytes()
    )
    for month in ("November", "December"):
        m = data[month]
        assert len(m["models"]) == 13
        for row in m["models"].values():
            cm = np.array(row["matrix"])
            assert cm.sum() == m["n"]
            assert np.allclose(
                metrics(cm), [row["accuracy"], row["macro"], row["cart"]]
            )
            for i, c in enumerate(row["classes"]):
                assert c["tp"] + c["fp"] == cm[:, i].sum()
                assert c["tp"] + c["fn"] == cm[i].sum()


def test_explanations_and_observed_separation():
    for sample in read("reports/cases.json"):
        req = dict(id=sample["id"], experiment="A")
        p = client.post("/predict", json=req).json()
        assert p["cart_review"] == sample["review"]
        assert p["action_basis"] == "Observed events only" and "channel" not in p
        q = client.post("/predict", json={**req, "experiment": "B"}).json()
        assert (
            q["channel_basis"] == "Simulation only"
            and p["cart_review"] == q["cart_review"]
        )
        for target in ("action", "cart", "store"):
            r = client.post(
                "/explain",
                json={
                    **req,
                    "target": target,
                    "experiment": "B" if target == "store" else "A",
                },
            ).json()
            assert r["simulated"] == (target == "store")
            if target == "cart":
                assert np.isclose(r["score"], p["cart_review"]["score"])
            if target == "action":
                assert np.isclose(r["score"], max(p["action"].values()))
            assert (
                abs(r["reference"] + sum(r["features"].values()) - r["score"]) < 0.001
            )
            assert abs(sum(r["events"]) - r["net"]) < 1e-5
            assert abs(r["residual"]) < 0.001
