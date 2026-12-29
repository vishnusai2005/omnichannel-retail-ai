"""Render the frozen four-model benchmark. Every score comes from an exported prediction."""

import base64
import csv
import json
from pathlib import Path

from common import ACTIONS, read
from evaluation.v3_report import num, pct, pp, table

HOME = Path("experiments/v4_hybrid")
NAMES = {
    "V3": "Frozen V3",
    "LightGBM": "LightGBM",
    "V4": "Transformer V4",
    "Hybrid": "V4 + LightGBM",
}


def fmt(v):
    return "—" if v is None else pct(v)


def cover(v):
    return f"{v:.4%}" if 0 < v < 0.01 else pct(v)


def page(i, title, body):
    return f"""<section id="page-{i}"><header><span>JOURNEY LAB &nbsp; / &nbsp; REES46 MARKETPLACE</span><span>JAN 8–14, 2020 &nbsp; · &nbsp; {i} / 5</span></header><h1>{title}</h1>{body}<footer><span>Observed online actions &nbsp; / &nbsp; Seven-day follow-up</span><span>Frozen January benchmark</span></footer></section>"""


def highlight(key):
    return [list(NAMES).index(key)]


def summary(data, spec):
    models = data["models"]
    choice = data["selected"]
    cur = models[choice]
    original = models["V3"]
    top = max(models, key=lambda k: models[k]["accuracy"])
    topf = max(models, key=lambda k: models[k]["f1"])
    overall = []
    classes = []
    for k, r in models.items():
        overall.append(
            [NAMES[k], *[pct(r[t]) for t in ("accuracy", "f1", "precision", "recall")]]
        )
        classes.append([NAMES[k], *map(pct, r["class_f1"]), pct(r["cart_recall"])])
    leader = f"{NAMES[top]} had the highest accuracy ({pct(models[top]['accuracy'])}). {NAMES[topf]} had the highest macro F1 ({pct(models[topf]['f1'])})."
    if top == topf:
        leader = f"{NAMES[top]} led on both accuracy ({pct(models[top]['accuracy'])}) and macro F1 ({pct(models[top]['f1'])})."
    passed = [NAMES[k] for k in models if models[k]["passed"]]
    target = (
        "Both targets were met by " + ", ".join(passed) + "."
        if passed
        else "No model reached 85% accuracy and 80% macro F1 together on the full test."
    )
    return page(
        1,
        "Next action across 2.31 million decisions",
        f"""
    <p class="lead">{leader} {target}</p>
    <div class="callout"><b>The December validation rule selected {NAMES[choice]}.</b> Compared with the frozen V3 on the same {num(cur["n"])} forecasts, its accuracy changed by {pp(cur["accuracy"] - original["accuracy"])} points and macro F1 by {pp(cur["f1"] - original["f1"])} points. Its cart recall changed by {pp(cur["cart_recall"] - original["cart_recall"])} points.</div>
    <h2>Every eligible decision</h2>
    {table(["System", "Accuracy", "Macro F1", "Macro precision", "Macro recall"], overall, highlight(choice))}
    <small>Shading identifies the model chosen before January scoring. Each shopper can contribute one forecast per action type per UTC day, at the first occurrence. Inactive means no further recorded core event in seven days.</small>
    <h2>Which outcomes did each system recognize?</h2>
    {table(["System", "View F1", "Cart F1", "Purchase F1", "Inactive F1", "Cart recall"], classes, highlight(choice))}
    <p>Views were {pct(cur["support"][0] / cur["n"])} of all recorded outcomes. Each class contributes one quarter of macro F1, including classes with few predictions. Cart recall measures how many actual additions the model caught.</p>
    <h2>How reliable is the change?</h2>
    {table(["Change from V3", "Accuracy · 95% interval", "Macro F1 · 95% interval"], [[NAMES[k], *[f"{pp(r['intervals_vs_v3'][metric][0])} to {pp(r['intervals_vs_v3'][metric][1])}" for metric in ["accuracy", "f1"]]] for k, r in models.items() if k != "V3"])}
    <small>Percentage points from 2,000 paired resamples of 64 shopper groups. This quantifies within-week variation. The benchmark had already informed the research question, so a later, unused month is needed to assess future generalization.</small>""",
    )


def groups(data):
    key = data["selected"]
    models = data["models"]
    m = models[key]
    before = models["V3"]
    rows = []
    for k, r in models.items():
        g = r["groups"]
        rows.append(
            [
                NAMES[k],
                pct(g["cold"]["accuracy"]),
                pct(g["cold"]["f1"]),
                pct(g["after_cart"]["f1"]),
                pct(g["after_purchase"]["f1"]),
            ]
        )
    cart = m["confusion"][1]
    alerted = sum(q[1] for q in m["confusion"])
    conf = m["confusion"]
    mistakes = m["n"] - sum(conf[i][i] for i in range(4))
    prior = before["confusion"]

    def mix(c):
        return c[0][3] + c[3][0]

    impacts = []
    for name, r in models.items():
        c = r["confusion"]
        impacts.append(
            [
                NAMES[name],
                num(c[0][3]),
                num(c[3][0]),
                num(c[1][0]),
                num(sum(c[j][1] for j in [0, 2, 3])),
            ]
        )
    return page(
        2,
        "Where the errors remain",
        f"""
    <p class="lead">There were {num(m["groups"]["cold"]["n"])} decisions with no earlier activity in December or in January before the forecast. {NAMES[key]} reached {pct(m["groups"]["cold"]["accuracy"])} accuracy on these decisions and {pct(m["groups"]["history"]["accuracy"])} with earlier activity.</p>
    {table(["System", "Cold accuracy", "Cold F1", "After cart F1", "After purchase F1"], rows, highlight(key))}
    <small>All F1 scores in this table are macro averages. There were {num(m["groups"]["after_cart"]["n"])} forecasts immediately after a cart addition and {num(m["groups"]["after_purchase"]["n"])} after a purchase. All are part of the primary test.</small>
    <h2>Actual action → predicted action</h2>
    {table(["System", "View → inactive", "Inactive → view", "Cart → view", "False carts"], impacts, highlight(key))}
    <p>For {NAMES[key]}, confusion between views and inactivity accounted for {pct(mix(conf) / mistakes)} of errors. The count changed from {num(mix(prior))} with V3 to {num(mix(conf))}. Inactive recall fell from {pct(before["class_recall"][3])} to {pct(m["class_recall"][3])}. A missing follow-up can reflect a tracking gap or a shopper who did not return.</p>
    <h2>{NAMES[key]} · full confusion matrix</h2>
    {table(["Actual ↓ &nbsp; Predicted →", *ACTIONS], [[a, *map(num, row)] for a, row in zip(ACTIONS, conf)], [1])}
    <div class="callout"><b>Cart intervention risk.</b> Of {num(alerted)} cart alerts, {num(cart[1])} were correct and {num(alerted - cart[1])} were false. Compared with V3, that meant {num(cart[1] - prior[1][1])} extra carts caught and {num(alerted - cart[1] - sum(prior[j][1] for j in (0, 2, 3)))} extra false alerts. Precision fell from {pct(before["class_precision"][1])} to {pct(m["class_precision"][1])}. Check the cost of false offers before automating discounts.</div>""",
    )


def coverage(data):
    rows = []
    marks = []
    for name, points in data["curves"].items():
        for i, r in enumerate(points):
            if r["n"] and r["accuracy"] >= 0.85 and r["f1"] >= 0.80:
                marks.append(len(rows))
            rows.append(
                [
                    NAMES[name] if not i else " ",
                    f"{r['threshold']:.2f}",
                    cover(r["coverage"]),
                    num(r["n"]),
                    fmt(r["accuracy"]),
                    fmt(r["f1"]),
                    fmt(r["cart_recall"]),
                ]
            )
    grid = [(k, p) for k, pts in data["curves"].items() for p in pts if p["n"]]
    hits = [(k, p) for k, p in grid if p["accuracy"] >= 0.85 and p["f1"] >= 0.8]
    text = (
        "Across the tested thresholds, no nonempty subset met both 85% accuracy and 80% macro F1."
        if not hits
        else f"{len(hits)} settings met both targets on the accepted subset."
    )
    caveat = "High accuracy among accepted decisions can come from repeatedly predicting views. Check how many carts and purchases are covered before selecting a policy on fresh validation data."
    if len(hits) == 1:
        key, point = hits[0]
        with Path("reports/hybrid_uncertainty.csv").open() as f:
            ci = next(
                r
                for r in csv.DictReader(f)
                if r["Model"] == key and float(r["Threshold"]) == point["threshold"]
            )
        text = f"Only {NAMES[key]} at {point['threshold']:.2f} reached both 85% accuracy and 80% macro F1. It kept {num(point['n'])} decisions and deferred {num(data['models'][key]['n'] - point['n'])}."
        caveat = f"The 95% interval for macro F1 at this cutoff was {pct(float(ci['Macro F1 low']))} to {pct(float(ci['Macro F1 high']))} across shopper resamples. The rule correctly identified {num(point['confusion'][1][1])} of all {num(data['models'][key]['support'][1])} carts ({pct(float(ci['All carts retained and correct']))}). Validate on another month before deployment."
    return page(
        3,
        "How much traffic can we cover?",
        f"""
    <p>{text} Coverage is the retained share of the full week. Cart recall here is among retained cases.</p>
    <div class="tight">{table(["System", "Minimum", "Coverage", "Retained", "Accuracy", "Macro F1", "Cart recall"], rows, marks)}</div>
    <small>Confidence is the chosen class’s probability before the decision multiplier. The new models use December temperature calibration. Frozen V3 uses its original raw softmax probability. These scales differ across systems. Macro F1 always includes all four classes, with zero for undefined class scores.</small>
    <div class="callout"><b>Deployment limit.</b> {caveat}</div>""",
    )


def methods(data, spec):
    test = read(HOME / "audit-test.json")["test"]
    dev = read(HOME / "audit-development.json")
    prior = read(HOME / "priors.json")
    pilots = read(HOME / "pilots.json")
    tree = read(HOME / "gbdt.json")
    mix = spec["policies"]["Hybrid"]["mix"]
    loss = pilots["selected"]
    lossname = {"focal": "Focal loss", "multi": "The two-stage loss"}[loss]
    rows = []
    for name, entry in spec["policies"].items():
        q = entry["selection"]
        rows.append(
            [
                NAMES[name],
                pct(q["accuracy"]),
                pct(q["macro_f1"]),
                pct(q["cart_recall"]),
                pct(entry["calibration"]["cart_recall"]),
                f"{q['objective']:.6f}",
            ]
        )
    return page(
        4,
        "How the comparison was run",
        f"""
    <p><b>Chronology.</b> V4 and LightGBM used {num(dev["train"]["n"])} decisions from November 24 through December 14, 2019. The original V3 checkpoint retained its six training days. Training windows therefore contribute to the observed differences. December 22–23 provided disjoint shopper groups for calibration (475,884) and selection (475,339). January 8–14, 2020 was scored with follow-up through January 21.</p>
    <h2>December selection scores</h2>
    {table(["Model", "Accuracy", "Macro F1", "Cart recall", "Cart recall · fit", "Score"], rows)}
    <p>We fitted temperatures by log loss for each current action. We selected the highest accuracy plus macro F1, subtracting twice any cart recall shortfall below 31%. The hybrid and LightGBM were virtually tied. The 31% floor applied only to the calibration rows (fit). V4 contributed {pct(mix[0])} after views, {pct(mix[1])} after carts and {pct(mix[2])} after purchases. LightGBM supplied the remainder.</p>
    <h2>Which training loss worked better?</h2>
    {table(["V4 pilot · same 104,889 rows", "Accuracy", "Macro F1", "Cart recall"], [[name, *[pct(pilots["candidates"][key]["selection"][v]) for v in ("accuracy", "macro_f1", "cart_recall")]] for name, key in [("Two-stage BCE and conditional CE", "multi"), ("Focal loss · γ = 1.75", "focal")]])}
    <p>{lossname} won the penalized pilot score on a December subset. The full V4 run used one pass, AdamW, BF16, warmup and cosine decay, gradient clipping, 128 dimensions, three pre-normalized layers, four heads and up to 32 events. LightGBM selected {tree["best_iteration"]} boosting rounds.</p>
    <h2>What changed in the inputs?</h2>
    <p>V4 assigned {num(test["distinct_products"])} distinct January products to {num(test["v4_unique_pairs"])} unique pairs of embedding codes. V3 used {num(test["v3_slots"])} slots. An earlier count of 429,019 concerned forecast rows affected by half-precision rounding. V3 already corrected that rounding.</p>
    <p>We added session pace, repeated views, price context, visit intervals and fully observed returns. Product, category and brand rates used {num(prior["train"]["rows"])} mature earlier decisions for training and {num(prior["refresh"]["rows"])} for validation and test.</p>
    <small>Every label was independently recounted. We replayed {num(test["history_checks"] + sum(a["history_checks"] for a in dev.values()))} truncated histories. Same-second peers were excluded. Source order resolves ties at the next strictly later timestamp. Arrival times are unavailable. All outcomes refer to online marketplace events.</small>""",
    )


def diagnostics():
    loss = read(HOME / "development-loss.json")
    test = read(HOME / "matched-shuffle.json")
    run = read(HOME / f"main-{loss['loss']}.json")
    training = loss["train"]
    val = loss["valid"]
    name = "Focal loss" if loss["loss"] == "focal" else "Two-stage loss"
    dev = []
    for label, r in [("Training", training), ("December", val)]:
        dev.append(
            [
                label,
                num(r["n"]),
                f"{r['objective']:.4f}",
                f"{r['raw_cross_entropy']:.4f}",
                f"{r['calibrated_cross_entropy']:.4f}",
            ]
        )
    groups = sorted(test["groups"].items(), key=lambda pair: -pair[1]["delta_nll"][0])
    ranked = [
        [key, *[f"{v:+.4f}" if abs(v) > 5e-5 else "0.0000" for v in group["delta_nll"]]]
        for key, group in groups
    ]
    cold = max(groups, key=lambda r: r[1]["delta_nll"][1])
    return page(
        5,
        "What helps the forecast?",
        f"""
    <p class="lead">A shopper with no recorded history leaves few clues. The December checks help separate the value of past activity from the value of item context.</p>
    <h2>V4 with fixed weights and dropout off</h2>
    {table(["Period", "Decisions", name, "Raw log loss", "Calibrated log loss"], dev)}
    <p>Lower loss means the model assigned more probability to the correct outcome on average. We used the same checkpoint for both rows. The mean training objective during {num(run["history"][-1]["updates"])} updates was {loss["average_during_updates"]:.4f}. Class multipliers affect predictions only.</p>
    <small>December includes calibration and selection data. Its calibrated loss reflects that reuse. A gap between months can reflect changing traffic. Parameter count and product collisions alone cannot establish underfitting.</small>
    <h2>Which signals did LightGBM rely on?</h2>
    <p>We shuffled related fields together across {num(test["n"])} December selection decisions, keeping current action and prior-history status fixed. The table shows the mean change in uncalibrated log loss over three shuffles. Larger increases indicate greater reliance.</p>
    {table(["Shuffled group", "All", "Cold starts", "Actual carts"], ranked)}
    <p>For cold starts, the largest increase was for <b>{cold[0].lower()}</b> ({cold[1]["delta_nll"][1]:+.4f}). A shuffle can break relationships between fields. These numbers measure sensitivity and cannot establish that changing a feature will change shopper behavior.</p>
    <div class="callout"><b>What to collect next.</b> Record search refinements, visible stock, delivery estimates and checkout starts with timestamps for when each signal became available. Test them on a new month. Keep later payment confirmations and final session length out of the forecast.</div>""",
    )


def write():
    from evaluation.v4_freeze import check

    spec = check()
    data = read("reports/hybrid.json")
    assert spec["selected"] == data["selected"]
    artifacts = {
        key: base64.b64encode(Path(f"reports/{file}.csv").read_bytes()).decode()
        for key, file in [("results", "hybrid"), ("coverage", "hybrid_coverage")]
    }
    folder = Path(__file__).parent
    prefix = (folder / "v3_visual.html").read_text().split("</style>")[0]
    prefix = prefix.replace("Transformer V3", "January benchmark | V4 and LightGBM")
    body = (folder / "v4_panel.html").read_text()
    body = body.replace("<!-- SUMMARY -->", summary(data, spec))
    body = body.replace(
        "<!-- OTHER -->",
        groups(data) + coverage(data) + methods(data, spec) + diagnostics(),
    )
    body = body.replace("/* FILES */", json.dumps(artifacts)).replace(
        "/* DATA */", json.dumps(data, allow_nan=False)
    )
    html = (prefix + body).replace('class="block" id=""', 'class="block"')
    for directory in [Path("docs"), Path("frontend/public")]:
        directory.mkdir(exist_ok=True, parents=True)
        (directory / "hybrid-study.html").write_text(html)


if __name__ == "__main__":
    write()
