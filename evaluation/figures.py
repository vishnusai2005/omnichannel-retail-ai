from common import *
import numpy as np, matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
from backend.service import explain, scenario

C = "#08776c"
D = "#25495b"
O = "#d47a45"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#bfd1d3",
        "axes.labelcolor": D,
        "axes.titlecolor": D,
        "text.color": D,
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "axes.grid": True,
        "grid.alpha": 0.16,
        "axes.axisbelow": True,
        "figure.constrained_layout.use": True,
    }
)
dest = Path("reports/figures")
dest.mkdir(exist_ok=True)


def finish(fig, key):
    fig.savefig(dest / (key + ".png"), dpi=170, facecolor="white")
    plt.close(fig)


def bars(ax, title, names, v, colors=C):
    ax.barh(names, v, color=colors)
    ax.invert_yaxis()
    ax.set_title(title, loc="left")
    ax.xaxis.set_major_formatter(
        FuncFormatter(
            lambda n, _: (
                f"{n:,.2f}"
                if abs(n) < 1
                else f"{n / 1e6:.1f}m"
                if n >= 1e6
                else f"{n / 1000:.0f}k"
                if n >= 1e3
                else f"{n:g}"
            )
        )
    )


def matrix(ax, title, v, labels):
    v = np.array(v)
    norm = v / v.sum(1, keepdims=True)
    ax.imshow(norm, cmap="GnBu", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title(title)
    ax.grid(False)
    for (i, j), s in np.ndenumerate(norm):
        ax.text(
            j,
            i,
            f"{s:.1%}\n{v[i, j]:,}",
            ha="center",
            va="center",
            color="white" if s > 0.62 else D,
            fontsize=9,
        )


def explore():
    a = read("reports/audit.json")
    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    bars(
        axes[0, 0],
        "November totals",
        ["Events", "Sessions", "Customers", "Products"],
        [a[k] for k in ["raw", "sessions", "customers", "products"]],
    )
    bars(axes[0, 1], "Event counts", list(a["types"]), list(a["types"].values()))
    bars(
        axes[1, 0],
        "Customer funnel by reach (any order)",
        ["Views", "Carts", "Purchases"],
        [a[k] for k in ["views_users", "cart_users", "buyers"]],
    )
    r = [
        a["abandoned"] / a["sessions_cart"],
        a["retained"] / a["customers"],
        a["repeat"] / a["buyers"],
    ]
    bars(
        axes[1, 1],
        "Behavioural rates",
        ["Cart abandonment", "Multiple days", "Repeat purchases"],
        r,
    )
    axes[1, 1].set_xlim(0, 1)
    for j, x in enumerate(r):
        axes[1, 1].text(x + 0.03, j, f"{x:.2%}", va="center")
    finish(fig, "overview")
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for ax, k, offset in [(axes[0, 0], "daily", 1), (axes[0, 1], "hourly", 0)]:
        xs = np.arange(len(a[k])) + offset
        ax.plot(xs, np.array(a[k]) / 1e6, color=C, lw=2)
        ax.fill_between(xs, 0, np.array(a[k]) / 1e6, color=C, alpha=0.12)
        ax.set_title(k.title() + " activity in UTC (millions)", loc="left")
    for ax, k in zip(axes[1], ["brands", "categories"]):
        rank = sorted(a[k].items(), key=lambda v: -v[1])[:9]
        bars(ax, "Event counts by " + k, [x[0] for x in rank], [x[1] for x in rank])
    finish(fig, "activity")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    bars(
        axes[0, 0],
        "Events per customer",
        ["1", "2–4", "5–9", "10–19", "20–49", "50–99", "100+"],
        a["lengths"],
    )
    bars(
        axes[0, 1],
        "Price (lower bounds)",
        ["0", "10", "50", "100", "250", "500", "1000+"],
        a["prices"],
    )
    bars(
        axes[1, 0],
        "Inter-event gap (lower bounds)",
        ["0 s", "1 s", "1 min", "10 min", "30 min", "1 d", "7 d"],
        a["gaps"],
    )
    matrix(
        axes[1, 1],
        "Observed action transitions",
        np.array(a["transitions"]).reshape(3, 3),
        ACTIONS[:3],
    )
    finish(fig, "distributions")
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.2))
    for ax, k in zip(axes, SPLITS):
        bars(ax, k.title() + " labels", ACTIONS, a["splits"][k])
    finish(fig, "imbalance")


def results():
    m = read("reports/metrics.json")
    chosen = read("reports/selection.json")
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    for a, k in zip(ax, ["action", "channel", "switch"]):
        z = [
            r
            for r in m
            if k in r
            and ("_" not in r["name"] or r["name"].endswith("_gru"))
            and (k != "action" or r["name"][0] == "A")
        ]
        bars(
            a,
            k.title() + " F1" + (" (macro)" if k != "switch" else ""),
            [r["name"] for r in z],
            [r[k]["macro_f1"] if k != "switch" else r[k]["all"]["f1"] for r in z],
            [C if r["name"] == chosen[r["name"][0]] else D for r in z],
        )
        a.set_xlim(0, 0.8)
    finish(fig, "comparison")
    observed = {r["name"]: r["action"] for r in m if r["name"].startswith("A-")}
    selected = chosen["A"]
    labels = [
        "Original Transformer",
        "Transformer v3",
        "Transformer v4",
        "Matched GRU",
        "Current Transformer",
    ]
    methods = ["A-full", "A-v3", "A-v4", selected + "_gru", selected]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for idx, (ax, k, title, goal) in enumerate(
        zip(
            axes,
            ["accuracy", "macro_f1"],
            ["Accuracy", "Action macro F1"],
            ["A-v3", "A-v4"],
        )
    ):
        vals = np.array([observed[name][k] for name in methods])
        ref = observed[goal][k]
        ax.set_title(title, loc="left")
        ax.axvline(ref, color=O, ls="--", lw=1.6, label="Reference • " + goal[2:])
        ax.set_yticks(range(len(labels)), labels if not idx else [""] * len(labels))
        pad = max(np.ptp(vals), 0.02)
        ax.set_xlim(vals.min() - 0.12 * pad, vals.max() + 0.48 * pad)
        ax.set_ylim(4.6, -0.7)
        for j, v in enumerate(vals):
            color = C if j == 4 else D
            ax.hlines(j, min(v, ref), max(v, ref), color=color, linewidth=2, alpha=0.45)
            ax.scatter([v], [j], s=78, c=color, edgecolors="white", zorder=3)
            ax.annotate(
                f"{v:.4f}" if idx else f"{v:.2%}",
                (v, j),
                xytext=(9, 0),
                textcoords="offset points",
                va="center",
                color=color,
                weight="bold" if j == 4 else "regular",
                bbox=dict(facecolor="white", edgecolor="none", pad=1),
            )
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda x, _, is_f1=idx: f"{x:.3f}" if is_f1 else f"{x:.0%}")
        )
        ax.locator_params(axis="x", nbins=5)
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.11), frameon=False)
    finish(fig, "targets")
    for r in m:
        keys = [k for k in ("action", "channel") if k in r]
        fig, axes = plt.subplots(
            len(keys), 2, figsize=(10, 4 * len(keys)), squeeze=False
        )
        for (a, b), k in zip(axes, keys):
            h = r[k]
            matrix(
                a,
                r["name"] + " / " + k,
                h["confusion"],
                ACTIONS if k == "action" else CHANNELS,
            )
            a.set_xlabel("Predicted")
            a.set_ylabel("Actual")
            b.plot([0, 1], [0, 1], ":", color=D)
            for label, col, me in [("Raw", O, h["before"]), ("Scaled", C, h)]:
                data = np.array(me["curve"])
                data = data[data[:, 0] > 0]
                b.plot(
                    data[:, 1],
                    data[:, 2],
                    "o-",
                    color=col,
                    label=f"{label} ECE {me['ece']:.4f}",
                )
            b.set(
                xlim=(0, 1),
                ylim=(0, 1),
                xlabel="Mean confidence",
                ylabel="Accuracy",
                title="Reliability",
            )
            b.legend()
        finish(fig, r["name"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, e in zip(axes, ["", "_gru"]):
        h = read("experiments/" + chosen["A"] + e + ".json")
        for k, c in [("train_loss", C), ("val_loss", O)]:
            ax.plot([r["epoch"] for r in h], [r[k] for r in h], "o-", color=c, label=k)
        ax.set(
            xticks=[1, 2, 3, 4],
            xlabel="Epoch",
            ylabel="Weighted loss",
            title="Matched GRU" if e else "Context Transformer",
        )
        ax.legend()
    finish(fig, "learning")
    b = next(r for r in m if r["name"] == chosen["B"])
    ab = [r for r in m if "_" in r["name"] and not r["name"].endswith("_gru")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for a, k in zip(axes, ["action", "channel", "switch"]):

        def get(r):
            return r[k]["macro_f1"] if k != "switch" else r[k]["all"]["f1"]

        d = [get(r) - get(b) for r in ab]
        bars(
            a,
            k.title() + " change in F1",
            [r["name"][5:] for r in ab],
            d,
            [C if v >= 0 else O for v in d],
        )
        a.axvline(0, color=D, lw=0.7)
    finish(fig, "ablations")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    models = [
        r
        for r in m
        if "switch" in r and ("_" not in r["name"] or r["name"].endswith("_gru"))
    ]
    for ax, key, title in zip(
        axes, ["all", "online_store"], ["Any change", "Online to store"]
    ):
        v = [r["switch"][key]["ap"] for r in models]
        bars(
            ax,
            title + " / average precision",
            [r["name"] for r in models],
            v,
            [C if r["name"] == chosen["B"] else D for r in models],
        )
        for i, x in enumerate(v):
            ax.text(x + 0.007, i, f"{x:.4f}", va="center")
        ax.set_xlim(0, max(v) * 1.23)
        base = models[0]["switch"][key]
        ax.axvline(
            base["positive"] / base["n"], ls="--", color=O, label="Positive fraction"
        )
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0))
    finish(fig, "ranking")


def attribution():
    # 256 online histories spread over all partitions, separate from the gallery.
    from feature_engineering.build import SIM

    labels = FIELDS + read("reports/selection.json")["fields"]
    vals = []
    for k in range(64):
        a = np.load(f"data/features/{k:02}/test.npy", mmap_mode="r")
        s = np.load(f"data/simulated/{k:02}-test.npy", mmap_mode="r")
        for i in np.flatnonzero(s[:, -1, 0] != 3)[:4]:
            x = a[i].copy()
            x[:, SIM] = s[i]
            vals.append(
                list(
                    explain(
                        x.tolist(),
                        np.load(f"data/v2/{k:02}-test.npy", mmap_mode="r")[i].tolist()
                        + np.load(f"data/v4/{k:02}-test.npy", mmap_mode="r")[i].tolist()
                        + np.load(f"data/v6/{k:02}-test.npy", mmap_mode="r")[
                            i
                        ].tolist(),
                    )["features"].values()
                )
            )
    global_scores = np.abs(vals).mean(0)
    sample = next(
        z for z in read("data/features/00/gallery.json") if z["x"][-1][4] != 3
    )
    x = sample["x"]
    extra = (
        read("data/features/gallery-v2.json")[sample["id"]]
        + read("data/features/gallery-v4.json")[sample["id"]]
        + read("data/features/gallery-v6.json")[sample["id"]]
    )
    local = explain(x, extra)
    change = scenario(
        x, extra, dict(near=True, stock=20, discount=30, pickup=True, eligible=True)
    )
    save(
        "reports/explanation.json",
        dict(
            n=len(vals),
            global_mean_abs=dict(zip(labels, global_scores.tolist())),
            local=local,
            customer=sample["id"],
            scenario=change,
        ),
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, title, v in [
        (axes[0], "Online histories (mean absolute)", global_scores),
        (axes[1], "One customer (signed)", np.array(list(local["features"].values()))),
    ]:
        top = np.argsort(-abs(v))[:10]
        bars(
            ax,
            title,
            [labels[i] for i in top],
            v[top],
            [C if v[i] > 0 else O for i in top],
        )
    bars(
        axes[2],
        "Event contributions",
        [
            str(i + 1) + " " + ACTIONS[z["action"]]
            for i, z in enumerate(sample["events"])
        ],
        local["events"],
        [C if j > 0 else O for j in local["events"]],
    )
    fig.suptitle("Simulated store probability given another event", fontsize=15)
    finish(fig, "explanations")


if __name__ == "__main__":
    explore()
    results()
    attribution()
