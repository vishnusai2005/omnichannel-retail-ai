from common import read, save, Path, ACTIONS
from evaluation.cart import metrics, matrix
import numpy as np, hashlib, csv

root = Path("experiments/targets")


def fit(z, y, s, weight):
    offset = np.zeros((3, 4))
    for step in [0.2, 0.05, 0.01]:
        for i in range(3):
            mask = s == i
            sub = z[mask]
            labels = y[mask]
            fixed = matrix(y[~mask], (z[~mask] + offset[s[~mask]]).argmax(1))
            for j in [1, 2, 3]:
                scores = sub + offset[i]
                scores[:, j] = -np.inf
                other = scores.argmax(1)
                diff = scores.max(1) - sub[:, j]

                def quality(a):
                    v = metrics(fixed + matrix(labels, np.where(diff < a, j, other)))
                    return v[0] + weight * v[1], -abs(a)

                offset[i, j] = max(
                    offset[i, j] + step * np.arange(-10, 11), key=quality
                )
    return offset


def lock():
    z = np.load("experiments/v6/A-v6.4.npy").astype(float)
    y = np.concatenate(
        [np.load(f"data/features/{i:02}/val-labels.npy")[:, 0] for i in range(64)]
    )
    s = (
        np.concatenate(
            [
                np.load(f"data/features/{i:02}/val.npy", mmap_mode="r")[:, -1, 0]
                for i in range(64)
            ]
        ).astype(int)
        - 1
    )
    assert (
        matrix(y, z.argmax(1)).tolist()
        == read("experiments/transfer/frozen.json")["raw"]
    )
    rules = {
        k: fit(z, y, s, w).tolist() for k, w in [("Joint", 1), ("Accuracy only", 0)]
    }
    d = dict(
        offsets=rules,
        majority=int(np.argmax(read("reports/audit.json")["splits"]["train"])),
        validation={
            k: metrics(matrix(y, (z + np.array(v)[s]).argmax(1))).tolist()
            for k, v in rules.items()
        },
        plan=hashlib.sha256((root / "plan.md").read_bytes()).hexdigest(),
    )
    f = root / "locked.json"
    if f.exists():
        assert read(f) == d
    else:
        save(f, d)
    print(d, flush=True)


def evaluate():
    from sklearn.metrics import f1_score

    config = read(root / "locked.json")
    rows = []
    for month in ["November", "December"]:
        data = np.load(f"experiments/transfer/{month}.npz")
        y, z, s = data["y"], data["logits"], data["stage"]
        pred = {
            "Majority": np.full_like(y, config["majority"]),
            "Standard": z.argmax(1),
        }
        assert np.array_equal(pred["Majority"], data["A-majority"]) and np.array_equal(
            pred["Standard"], data["A-v6"]
        )
        for key, offset in config["offsets"].items():
            pred[key] = (z + np.array(offset)[s]).argmax(1)
        for k, d in pred.items():
            a, f, c = metrics(matrix(y, d))
            per = f1_score(y, d, average=None, labels=range(4), zero_division=0)
            assert np.isclose(per.mean(), f) and np.isclose((y == d).mean(), a)
            rows.append([month, k, len(y), a, f, *per, bool(a >= 0.93 and f >= 0.89)])
            print(month, k, a, f, c)
    with open("reports/targets.csv", "w", newline="") as file:
        w = csv.writer(file)
        w.writerow(
            [
                "Month",
                "Decision rule",
                "N",
                "Accuracy",
                "Macro F1",
                *[a + " F1" for a in ACTIONS],
                "Meets both targets",
            ]
        )
        w.writerows(rows)
    lines = [
        "# Action prediction against the requested targets",
        "",
        "Each row uses all eligible decisions. The targets are 93% accuracy and 89% macro F1 on the same predictions. Both months are previously reported benchmarks.",
        "",
        "| Month | Rule | Decisions | Accuracy | Macro F1 | Cart F1 | Meets both |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for m, k, n, a, f, _, c, _, _, ok in rows:
        lines.append(
            f"| {m} | {k} | {n:,} | {a:.2%} | {f:.2%} | {c:.2%} | {'Yes' if ok else 'No'} |"
        )
    lines += [
        "",
        "The majority rule always predicts View. At prevalence p its accuracy equals p and four-class macro F1 equals 2p / (1+p) / 4. With all four classes present it cannot reach 25% macro F1.",
        "",
        "The two extra rules use the same frozen Transformer. They adjust class scores separately after views, cart additions and purchases. November 13–14 supplied all fitting data. Joint gives accuracy and macro F1 equal weight. Accuracy only measures the cost of focusing solely on correct decisions. No labels were removed or merged. Neither rule changes the deployed model.",
        "",
        "## Simulated switches",
        "",
        "The simulator keeps an online channel with probability 0.52 before redrawing. Store persistence is 0.40 and the redraw returns to store with at least 0.03 probability. Thus even the highest conditional switch probability is at most 0.60 × 0.97 = 0.582. With fresh independent draws, population precision cannot exceed this value using visible context. Even granting perfect recall, population switch F1 cannot exceed 2 × 0.582 / 1.582 ≈ 73.58%. This is a loose population bound, separate from the observed action results.",
        "",
        "[Decision rules](../experiments/targets/locked.json) · [Study design](../experiments/targets/plan.md) · [Class scores](targets.csv)",
    ]
    Path("reports/targets.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    lock()
    evaluate()
