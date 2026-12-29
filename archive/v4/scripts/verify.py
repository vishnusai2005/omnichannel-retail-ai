"""Run at project root with python -m scripts.verify while serving."""

from common import *
from models.network import load
from training.revised import load_model
import numpy as np, sqlite3, hashlib, urllib.request
from database.store import rows
import torch
from pathlib import Path


def main():
    metrics = read("reports/metrics.json")
    assert len(metrics) == 26
    assert (
        read("reports/parquet.json")["rows"]
        == read("reports/audit.json")["raw"]
        == 67501979
    )
    assert len(list(Path("reports/figures").glob("*.png"))) >= 30
    assert len(read("experiments/run_ids.json")) == 26
    assert set(r["name"] for r in metrics) <= set(
        r["id"] for r in rows("select id from versions")
    )
    status = json.load(urllib.request.urlopen("http://127.0.0.1:8765/health"))
    assert status == {"status": "ready", "customers": 768}
    with sqlite3.connect("experiments/mlflow.db") as c:
        assert (
            c.execute("SELECT count(*) FROM runs WHERE status='FINISHED'").fetchone()[0]
            >= 26
        )
    report = {}
    for r in metrics:
        name = r["name"]
        ck = Path("checkpoints/" + name + ".pt")
        if ck.exists():
            m = load_model(name) if "-v" in name else load(name)
            with torch.no_grad():
                a = (
                    m(torch.ones(2, 8, 35), torch.zeros(2, len(m.extra)))
                    if "-v" in name
                    else m(torch.ones(2, 8, 35))
                )
                assert a.isfinite().all()
        else:
            ck = ck.with_suffix(".json")
            assert np.allclose(np.array(read(ck)["action"]).sum(1), 1)
        assert r["action"]["n"] == 595747
        if name.startswith("B"):
            assert r["channel"]["n"] == 487375
        report[name] = hashlib.sha256(ck.read_bytes()).hexdigest()
    for p in ["report", "presentation", "paper"]:
        assert Path("docs/" + p + ".pdf").read_bytes().startswith(b"%PDF")
    save("reports/verified.json", dict(status=status, checkpoints=report))
    print(len(report), "model files verified")


if __name__ == "__main__":
    main()
