"""Checks against independent run artifacts and the validation manifest."""

from common import read
import numpy as np
from pathlib import Path


def test_acc_and_f1_unchanged_for_historical_models():
    current = {r["name"]: r for r in read("reports/metrics.json")}
    lock = read("experiments/v6/locked.json")
    assert len(lock["rules"]) == 31
    assert list(current) == lock["config"]["models"]
    for exp in "AB":
        for key in [
            "majority",
            "markov",
            "linear",
            "gru",
            "order",
            "full",
            "v3",
            "v3_gru",
            "v4",
            "v4_gru",
        ]:
            name = exp + "-" + key
            path = Path("experiments/v4/" + name + ".metrics.json")
            if path.is_file():
                older = read(path)
                if (
                    read("experiments/v4/" + name + ".policy.json")["sha256"]
                    == lock["rules"][name]["sha256"]
                ):
                    assert (
                        older["action"]["confusion"]
                        == current[name]["action"]["confusion"]
                    )
                    if exp == "B":
                        assert (
                            older["channel"]["confusion"]
                            == current[name]["channel"]["confusion"]
                        )
                        assert np.isclose(
                            older["switch"]["all"]["f1"],
                            current[name]["switch"]["all"]["f1"],
                            atol=1e-6,
                        )


def test_exact_control_and_channel_isolation():
    selected = read("reports/selection.json")
    rows = {r["name"]: r for r in read("reports/metrics.json")}
    a, b = selected["A"], selected["B"]
    for suffix in ["", "_gru"]:
        assert (
            rows[a + suffix]["action"]["confusion"]
            == rows[b + suffix]["action"]["confusion"]
        )
    for suffix in ["_inventory", "_promo", "_channel"]:
        assert rows[b]["action"]["confusion"] == rows[b + suffix]["action"]["confusion"]
    for suffix in ["_gru", "_time", "_identity", "_behavior", "_profiles"]:
        assert (
            rows[b]["channel"]["confusion"] == rows[b + suffix]["channel"]["confusion"]
        )
        assert np.isclose(
            rows[b]["switch"]["all"]["f1"], rows[b + suffix]["switch"]["all"]["f1"]
        )
    selected_epoch = selected["A_candidates"][a]
    assert selected_epoch["score"] == max(
        x["score"] for x in selected["A_candidates"].values()
    )
    assert selected_epoch["action_f1"] == rows[a]["action_policy"]["validation_argmax"]
