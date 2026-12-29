from fastapi.testclient import TestClient
from backend.main import app
import math

client = TestClient(app)


def test_all_routes():
    for url in [
        "health",
        "customers",
        "inventory",
        "promotions",
        "analytics",
        "model/metrics",
        "model/comparison",
        "docs",
        "openapi.json",
        "export",
        "/",
    ]:
        assert client.get("/" + url.strip("/")).status_code == 200, url
    users = client.get("/customers").json()
    key = users[0]["id"]
    req = {"id": key}
    assert client.get("/customers/" + key + "/journey").status_code == 200
    b = client.post("/predict", json=req).json()
    assert abs(sum(b["channel"].values()) - 1) < 1e-5
    assert client.get("/recommendations/" + key).json()["switch"] == b["switch"]
    a = client.post(
        "/predict/batch", json={"customers": [req, dict(**req, experiment="A")]}
    ).json()
    assert (
        len(a) == 2
        and "channel" not in a[1]
        and abs(sum(a[1]["action"].values()) - 1) < 1e-5
    )
    for e in "AB":
        out = client.post("/explain", json=dict(**req, experiment=e)).json()
        assert len(out["events"]) == 8 and abs(out["residual"]) < 0.01
    cf = client.post(
        "/counterfactual",
        json=dict(**req, stock=0, near=False, eligible=False, discount=0, pickup=True),
    ).json()
    assert cf["original"] == b and not cf["modified"]["context"]["pickup"]
    assert client.post("/counterfactual", json=req).status_code == 422
    assert client.post("/predict", json={"id": "000000000000"}).status_code == 404
    assert client.post("/predict", json={"id": "invalid"}).status_code == 422


def test_inventory_override():
    key = client.get("/customers").json()[0]["id"]
    req = {"id": key}
    old = client.post("/predict", json=req).json()
    try:
        r = client.put(
            "/inventory/scenario",
            json=dict(
                **req, stock=19, discount=25, eligible=True, pickup=True, near=True
            ),
        )
        assert r.status_code == 200
        new = client.post("/predict", json=req).json()
        assert new["context"]["stock"] == 19 and new["context"]["discount"] == 25
    finally:
        client.delete("/inventory/scenario/" + key)
    assert client.post("/predict", json=req).json() == old
