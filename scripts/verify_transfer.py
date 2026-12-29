"""Independent source check of all eligible December decisions and exported scores."""

from common import *
from evaluation.cart import LOCK, decide
from feature_engineering.december import DEC, ROOT, DIR
import numpy as np, polars as pl
from sklearn.metrics import confusion_matrix, f1_score
import sys


def recount(split="test", *, first_weekday=6, destination=None):
    start = {"test": 21, "val": 12}[split]
    total = 0
    for i in range(64):
        d = (
            pl.read_parquet(
                ROOT / DIR / f"raw{i}.parquet",
                columns=["user_id", "t", "seq", "event_type", "product_id"],
            )
            .filter(pl.col("t") >= DEC + start * DAY)
            .sort("user_id", "t", "seq")
            .with_columns(
                ((pl.col("t") - DEC) // DAY).alias("day"),
                pl.col("event_type")
                .replace_strict({"view": 0, "cart": 1, "purchase": 2})
                .alias("a"),
            )
            .with_columns(
                pl.col("a").shift(-1).over("user_id").alias("next"),
                pl.col("t").shift(-1).over("user_id").alias("end"),
            )
            .filter(pl.col("day") < start + 2)
            .unique(["user_id", "day", "a"], keep="first", maintain_order=True)
            .with_columns(
                pl.when(pl.col("end") - pl.col("t") <= H)
                .then("next")
                .otherwise(3)
                .alias("truth"),
                pl.min_horizontal(pl.col("end"), pl.col("t") + H).alias("finish"),
            )
        )
        stem = ROOT / f"data/features/{i:02}"
        labels = np.load(stem / f"{split}-labels.npy")
        assert np.array_equal(
            d.select("truth", pl.col("t") - DEC, pl.col("finish") - DEC).to_numpy(),
            labels,
        )
        x = np.load(stem / f"{split}.npy", mmap_mode="r")
        assert np.array_equal(x[:, -1, 0], d["a"].to_numpy() + 1)
        assert np.array_equal(
            x[:, -1, 1], (d["product_id"].to_numpy() % 4096 + 1).astype("f2")
        )
        assert np.array_equal(
            x[:, -1, 10], ((d["day"].to_numpy() + first_weekday) % 7 >= 5)
        )
        total += len(labels)
    print(
        "All source labels, times, stages, weekend flags and product codes verified",
        total,
    )
    save(
        destination
        or (
            "experiments/transfer/recount.json"
            if split == "test"
            else "experiments/refit/recount.json"
        ),
        dict(n=total, partitions=64),
    )


def audit():
    data = read("reports/transfer.json")
    assert read("experiments/transfer/recount.json")["n"] == data["December"]["n"]
    assert data["rule"] == read(LOCK)
    for month in ["November", "December"]:
        with np.load("experiments/transfer/" + month + ".npz") as records:
            target = records["y"]
            p, score = decide(records["logits"], records["stage"], data["rule"])
            assert np.array_equal(p, records["rule"]) and np.allclose(
                score, records["cart_score"]
            )
            for name, r in data[month]["models"].items():
                pred = records["rule" if name == "cart_rule" else name]
                assert np.array_equal(confusion_matrix(target, pred), r["matrix"])
                assert np.isclose(f1_score(target == 1, pred == 1), r["cart"])
                assert np.isclose(f1_score(target, pred, average="macro"), r["macro"])
            print(month, len(target), "predictions verified for all 13 rules")


if __name__ == "__main__":
    if "--scores" not in sys.argv:
        recount("val" if "--mid" in sys.argv else "test")
    if "--source" not in sys.argv:
        audit()
