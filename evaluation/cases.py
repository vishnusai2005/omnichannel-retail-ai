"""Illustrations chosen retrospectively from gallery, never evaluation samples."""

from backend.service import explain, predict
from common import *


def main():
    hist = [read(f"data/features/gallery-v{k}.json") for k in (2, 4, 6)]
    outcomes = read("reports/outcomes.json")
    found = {}
    examples = sorted(
        [r for f in Path("data/features").glob("*/gallery.json") for r in read(f)],
        key=lambda r: r["id"],
    )
    for row in examples:
        key = row["id"]
        aux = sum([d[key] for d in hist], [])
        x = row["x"]
        p = predict(x, aux, "A")
        rule = p["cart_review"]
        actual = outcomes[key]["action"]
        name = (
            ("Hit" if actual == "Cart" else "False alert")
            if rule["flag"]
            else ("Miss" if actual == "Cart" else "No alert")
        )
        if name in found or name == "No alert":
            continue
        e = explain(x, aux, "A", "cart")
        assert abs(e["residual"]) < 0.001 and abs(e["score"] - rule["score"]) < 1e-5
        found[name] = dict(
            id=key,
            type=name,
            actual=actual,
            seconds=outcomes[key]["seconds"],
            label=p["action_label"],
            top=max(p["action"].values()),
            guidance=p["guidance"],
            review=rule,
            history=[ACTIONS[v["action"]] for v in row["events"]],
            drivers=e["drivers"],
            reference=e["reference"],
            residual=e["residual"],
            net=e["net"],
        )
        if len(found) == 3:
            break
    assert len(found) == 3
    save("reports/cases.json", [found[k] for k in ["Hit", "False alert", "Miss"]])


if __name__ == "__main__":
    main()
