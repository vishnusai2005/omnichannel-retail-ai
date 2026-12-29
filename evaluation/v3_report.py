"""Offline Transformer V3 report and dashboard, generated from the locked scores."""

import base64
import json
from pathlib import Path

from common import ACTIONS, read

ROOT = Path("experiments/v3_study")
MEASURES = ["accuracy", "precision", "recall", "f1"]


def pct(v):
    return f"{v:.2%}"


def pp(v):
    return f"{v * 100:+.2f}"


def num(v):
    return f"{v:,}"


def cells(m):
    return [pct(m[k]) for k in MEASURES]


def table(cols, rows, marked=(), id_=""):
    header = "".join(f"<th>{t}</th>" for t in cols)
    body = []
    for i, row in enumerate(rows):
        cls = "hi" if i in marked else ""
        body.append(
            f'<tr class="{cls}">' + "".join(f"<td>{x}</td>" for x in row) + "</tr>"
        )
    return f'<div class="block" id="{id_}"><table><thead><tr>{header}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def page(i, key, title, content):
    style = "dense" if i == 3 else ""
    return f"""<section id="{key}" class="{style}"><header><span>JOURNEY LAB &nbsp; / &nbsp; TRANSFORMER V3</span><span>MARKETPLACE &nbsp; · &nbsp; {i:02d} / 04</span></header>
    <h1>{title}</h1>{content}<footer><span>Observed online actions &nbsp; / &nbsp; Seven-day follow-up</span><span>January 8–14, 2020</span></footer></section>"""


def headline(d):
    t = d["test"]
    baseline = d["original_v3"]
    cards = "".join(
        f"<div><span>{name}</span><b>{pct(t[k])}</b><em>{sub}</em></div>"
        for k, name, sub in [
            ("accuracy", "Accuracy", "Target 85%"),
            ("f1", "Macro F1", "Target 80%"),
            ("precision", "Precision", "Macro average"),
            ("recall", "Recall", "Macro average"),
        ]
    )
    lossrows = []
    for key, name in [
        ("train", "Training"),
        ("validation", "Validation"),
        ("test", "Test"),
    ]:
        f = d[key]
        lossrows.append(
            [
                name,
                num(f["n"]),
                *cells(f),
                f"{f['loss']:.4f}",
                f"{f['weighted_loss']:.4f}",
            ]
        )
    testrows = [
        [name, *cells(d[key]), pct(d[key]["cart"])]
        for name, key in [
            ("Original V3 checkpoint", "original_v3"),
            ("Retrained V3 · raw", "raw"),
            ("Retrained V3 · selected", "test"),
        ]
    ]
    summary = (
        "Both targets were met." if d["passed"] else "The joint target was missed."
    )
    ci = d["intervals"]["gain"]
    return page(
        1,
        "results",
        "Predicting the next retail action",
        f"""
    <p class="lead">We tested Transformer V3 on {num(t["n"])} decisions over seven days. Each forecast covers a product view, cart addition, purchase or seven days with no further recorded action.</p>
    <div class="kpis">{cards}</div>
    <div class="callout"><b>{summary}</b> On the same January records, retraining and the selected decision rule changed accuracy by {pp(t["accuracy"] - baseline["accuracy"])} percentage points and macro F1 by {pp(t["f1"] - baseline["f1"])} points relative to the original V3 checkpoint.</div>
    <h2>Performance at the selected checkpoint</h2>
    {table(["Sample", "Forecasts", "Accuracy", "Precision", "Recall", "Macro F1", "Loss", "Weighted"], lossrows, [2])}
    <small>Loss is mean cross-entropy on the raw logits. Weighted loss applies the training class weights. Both were recomputed with dropout off. Precision, recall and F1 are unweighted averages over the four classes. Validation here is the checkpoint selection subset.</small>
    <h2>Same V3 architecture, same test decisions</h2>
    {table(["Prediction rule", "Accuracy", "Precision", "Recall", "Macro F1", "Cart F1"], testrows, [2])}
    <p>Raw predictions select the largest logit. We selected the {d["decision"]} rule on December data. The adjusted rule adds class offsets that depend on the current event. It uses the same weights as the raw rule. The original checkpoint had different training dates and inputs, so the difference reflects the complete retraining process.</p>
    <p>Adjustment raised accuracy by {pp(t["accuracy"] - d["raw"]["accuracy"])} points but reduced macro recall by {100 * (d["raw"]["recall"] - t["recall"]):.2f} points. It also reduced cart F1 by {100 * (d["raw"]["cart"] - t["cart"]):.2f} points.</p>
    <small>Paired 95% intervals for changes from original V3 were {pp(ci["accuracy"][0])} to {pp(ci["accuracy"][1])} points in accuracy and {pp(ci["f1"][0])} to {pp(ci["f1"][1])} points in macro F1. We resampled 64 shopper groups 2,000 times. These intervals describe variation within this test week.</small>""",
    )


def errors(d):
    t = d["test"]
    cart = t["classes"][1]
    cm = t["counts"]
    rows = []
    for r in t["classes"]:
        rows.append(
            [
                r["label"],
                num(r["support"]),
                num(r["correct"]),
                pct(r["precision"]),
                pct(r["recall"]),
                pct(r["f1"]),
                num(r["fp"]),
                num(r["fn"]),
            ]
        )
    matrix = []
    for a, row in zip(ACTIONS, cm):
        entries = [a]
        for n in row:
            share = n / sum(row)
            entries.append(
                f'<span class="number">{num(n)}</span><span class="share">{pct(share)}</span>'
            )
        matrix.append(entries)
    group = []
    for k, name in [
        ("no_prior", "No prior activity"),
        ("prior", "Earlier activity"),
        ("after_view", "After a view"),
        ("after_cart", "After a cart addition"),
        ("after_purchase", "After a purchase"),
    ]:
        q = d["groups"][k]
        group.append([name, num(q["n"]), *cells(q)])
    largest = max(
        (cm[i][j], ACTIONS[i], ACTIONS[j]) for i in range(4) for j in range(4) if i != j
    )
    a = d["groups"]["no_prior"]
    return page(
        2,
        "errors",
        "Where V3 made mistakes",
        f"""
    <p class="lead">The most common error was predicting {largest[2]} when the recorded outcome was {largest[1]}. That happened {num(largest[0])} times.</p>
    {table(["Outcome", "Actual", "Correct", "Precision", "Recall", "F1", "False alerts", "Missed"], rows, [1])}
    <div class="row"><h2>Recorded outcome by prediction</h2><button aria-pressed="false" onclick="switchCounts(this)">Show row percentages</button></div>
    {table(["Actual ↓ &nbsp; Predicted →", *ACTIONS], matrix, (), "matrix")}
    <p>Of {num(cart["fp"])} false cart alerts, {num(cm[0][1])} were views, {num(cm[2][1])} were purchases and {num(cm[3][1])} were inactive. V3 also classified {num(cm[1][0])} genuine additions as views. Review these alerts before offering discounts.</p>
    <p>Views made up {pct(t["classes"][0]["support"] / t["n"])} of test outcomes. Confusion between views and inactivity accounted for {pct((cm[0][3] + cm[3][0]) / (t["n"] - sum(r["correct"] for r in t["classes"])))} of all errors. At {pct(cart["recall"])}, cart recall was the lowest of the four classes.</p>
    <h2>How much shopping history was available?</h2>
    {table(["Forecast context", "Decisions", "Accuracy", "Precision", "Recall", "Macro F1"], group)}
    <small>The first two rows split the sample by recorded activity before the current timestamp in January or the preceding calendar month. The last three rows split the same decisions by the action at prediction time. All groups stay in the primary result.</small>
    <div class="callout"><b>{pct(a["n"] / t["n"])} of forecasts had no earlier activity in this window.</b> Useful next inputs to test include a product variant selection, exact basket quantities and the shipping price already shown. Each needs a timestamp showing when it became available.</div>""",
    )


def training(d, lock):
    sel = lock["selection"]
    cfg = sel["config"]
    rows = []
    for p in sorted(ROOT.glob("screen-*.json")):
        f = read(p)
        c = f["config"]
        b = f["best"]
        q = b[b["rule"]]
        rows.append(
            [
                c["name"],
                c["optimizer"],
                c["rate"],
                num(c["batch"]),
                f"{b['epoch']} / {c['epochs']}",
                c["schedule"],
                c["dropout"],
                c["decay"],
                c["power"],
                pct(q["accuracy"]),
                pct(q["f1"]),
            ]
        )
    full = []
    marks = []
    for p in sorted(ROOT.glob("refit-*.json")):
        f = read(p)
        for e in f["history"]:
            if p.stem == "refit-" + cfg["name"] and e["epoch"] == sel["best"]["epoch"]:
                marks.append(len(full))
            full.append(
                [
                    p.stem[-1] + " · " + str(e["epoch"]),
                    f"{e['train_weighted_loss']:.4f}",
                    f"{e['valid']['weighted_loss']:.4f}",
                    *cells(e[e["rule"]]),
                ]
            )
    weight = " · ".join(f"{k} {v:.3f}" for k, v in zip(ACTIONS, sel["weights"]))
    original = read(ROOT / "screen-A.json")["best"]
    revised = read(ROOT / "screen-B.json")["best"]
    shift = revised[revised["rule"]]["f1"] - original[original["rule"]]["f1"]
    return page(
        3,
        "training",
        "How we tuned Transformer V3",
        f"""
    <p>We kept V3’s 149,020 parameters, eight event positions, width of 24, two attention heads and one pre-normalized encoder layer. We retained the final layer normalization, 16 context fields and four output logits. The random seed was {lock["seed"]}.</p>
    <h2>Six settings on a fixed quarter of the data</h2>
    {table(["Run", "Optimizer", "Peak LR", "Batch", "Epoch¹", "Schedule", "Drop²", "Decay", "Power", "Acc.", "F1"], rows, [i for i, r in enumerate(rows) if r[0] == cfg["name"]])}
    <small>¹ Best epoch / maximum. ² Attention and encoder dropout. Head dropout was five-sixths of this rate. Weights use (largest class count / class count) raised to Power. LR is learning rate. We clipped the gradient norm at 1 and stopped after two epochs without improvement.</small>
    <p class="callout">A and F used the original context fields. B–E combined visit features with earlier shopper, item and category activity, reduced item embedding scale and initialized learned positions at 70% of the original scale. From A to B, validation macro F1 changed by {pp(shift)} points with the same optimizer settings.</p>
    <h2>Full training runs · selected epoch shaded</h2>
    {table(["Run · epoch", "Train loss", "Val. loss", "Accuracy", "Precision", "Recall", "Macro F1"], full, marks)}
    <small>Both losses are weighted. Training loss tracks updates with dropout on. Validation uses the end-of-epoch weights with dropout off. Metrics use the best validation rule at each epoch.</small>
    <p><b>Run {cfg["name"]}, epoch {sel["best"]["epoch"]}.</b> Weights were {weight}.</p>""",
    )


def validation(d):
    reliance = read(ROOT / "reliance.json")
    permute = [
        [name, pp(v["mean"]["accuracy"]), pp(v["mean"]["f1"]), pp(v["mean"]["cart"])]
        for name, v in reliance["permutation"].items()
    ]
    days = [
        [f"Jan {i}", num(q["n"]), *cells(q), pct(q["cart"])]
        for i, q in d["days"].items()
    ]
    nreplay = sum(q["replayed"] for q in d["audit"].values())
    nchecks = sum(q["forecasts"] for q in d["audit"].values())
    rounded = d["inputs"]["jan"]["jan-7"]["rounded"]
    return page(
        4,
        "validation",
        "What the test establishes",
        f"""
    <p>We used the REES46 multi-category marketplace logs. Training covered November 13–14, November 22–23 and December 13–14, 2019. Each prediction period had seven days of follow-up before the next split. Returning shoppers could contribute earlier events.</p>
    <p>On December 22–23, {num(d["calibration"]["n"])} decisions supplied class offsets and a separate {num(d["validation"]["n"])} supplied validation scores. We preferred meeting both targets, then the highest sum of accuracy and macro F1. We froze the winning epoch and rule before January scoring.</p>
    <h2>Daily test results · January 2020</h2>
    {table(["Day", "Decisions", "Accuracy", "Precision", "Recall", "Macro F1", "Cart F1"], days)}
    <p>We counted the first event of each type per shopper per UTC day. We excluded simultaneous peers from the inputs. The next strictly later time determines the label, with source order breaking ties there. Allowing same-second outcomes would change {num(d["changed"])} labels and give {pct(d["file_order"]["accuracy"])} accuracy and {pct(d["file_order"]["f1"])} macro F1 with unchanged predictions.</p>
    <h2>Which information mattered on validation?</h2>
    {table(["Context shuffled", "Accuracy loss", "Macro F1 loss", "Cart F1 loss"], permute)}
    <small>Mean percentage-point loss across three shuffles within each current action. A positive value shows reliance on that group. Shuffling can break relationships between inputs, so these changes do not establish cause and effect.</small>
    <h2>Checks and limits</h2>
    <p>We reconstructed {num(nchecks)} labels independently and replayed {num(nreplay)} histories after removing future and simultaneous records. Exact integer storage prevented rounding on {num(rounded)} current product codes. V3 still hashes products into 4,096 slots.</p>
    <small>The time split is retrospective. The project used other January dates previously. The logs lack arrival timestamps and verified offline visits. Inactive means no subsequent recorded event within seven days. The test covers one week at one marketplace.</small>""",
    )


def write():
    d = read("reports/transformer_v3.json")
    lock = read(ROOT / "locked.json")
    assert d["model_sha256"] == lock["sha256"]
    text = Path("evaluation/v3_visual.html").read_text()
    files = {
        k: base64.b64encode(Path("reports/" + v + ".csv").read_bytes()).decode()
        for k, v in [("results", "transformer_v3"), ("epochs", "v3_training")]
    }
    content = headline(d) + errors(d) + training(d, lock) + validation(d)
    text = text.replace("<!-- CONTENT -->", content).replace(
        "/* FILES */", json.dumps(files)
    )
    for path in ["docs/transformer-v3.html", "frontend/public/transformer-v3.html"]:
        Path(path).write_text(text)


if __name__ == "__main__":
    write()
