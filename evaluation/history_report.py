"""Generate the four-page January evidence note directly from the saved decisions."""

from common import ACTIONS, Path, read


def pct(v):
    return f"{v:.2%}"


def pt(v):
    return f"{100 * v:+.2f}" if abs(v) >= 0.00005 else "0.00"


def table(cols, rows):
    return (
        "<table><thead><tr>"
        + "".join(f"<th>{v}</th>" for v in cols)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in rows)
        + "</tbody></table>"
    )


def page(num, title, body):
    return f"<section><header>JOURNEY LAB &nbsp; / &nbsp; OBSERVED ACTIONS <span>JANUARY 2020 &nbsp; · &nbsp; {num:02d} / 04</span></header><h1>{title}</h1>{body}<footer>Context-Aware Omnichannel Retail Customer Journey Prediction<span>Mohan Babu University</span></footer></section>"


def group_length(g):
    return sum(c["support"] for c in g["classes"])


def correct(d):
    return sum(r["tp"] for r in d["classes"])


def name(key):
    return {
        "Control": "Without extra history",
        "Control raw": "Without extra history · raw",
        "Expanded": "With extra history",
        "Expanded raw": "With extra history · raw",
        "Previous Transformer": "Earlier retrained Transformer",
        "Previous Transformer raw": "Earlier retrained Transformer · raw",
        "Previous GRU": "Earlier retrained GRU",
        "Previous GRU raw": "Earlier retrained GRU · raw",
        "A-majority": "Always View",
        "A-markov": "Markov chain",
        "A-linear": "Logistic regression",
        "A-gru": "Original GRU",
        "A-order": "Event-order Transformer",
        "A-full": "Original context Transformer",
        "A-v6": "Report standard · v6",
        "Joint": "v6 · joint rule",
        "Cart review": "v6 · cart review",
    }.get(
        key,
        key.replace("A-", "Transformer ") if "_gru" not in key else "GRU " + key[2:4],
    )


def write():
    d = read("reports/history.json")
    diag = read("reports/history_diagnostics.json")
    lock = read("experiments/history/lock.json")
    n = d["n"]
    models = d["models"]
    new = models["Expanded"]
    base = models["Control"]
    prev = models["Previous Transformer"]
    cls = new["classes"]
    mat = new["matrix"]
    need = max(0, 9 * n // 10 + 1 - correct(new))

    def interval(k):
        lo, hi = d["intervals"]["Control"][k]
        return f"{pt(lo)} to {pt(hi)}"

    keyrows = []
    for key, label in [
        ("accuracy", "Accuracy"),
        ("macro", "Macro F1"),
        ("cart", "Cart F1"),
    ]:
        keyrows.append(
            [
                label,
                pct(base[key]),
                pct(new[key]),
                pt(new[key] - base[key]),
                interval(key),
            ]
        )
    lead = (
        "Both scores cleared 90%."
        if new["passes"]
        else "The expanded model did not clear 90% on both measures."
    )
    primary = page(
        1,
        "Did more shopping history help?",
        f"""
    <p>We tested the retrained Context-Aware Transformer on <b>{n:,} decisions</b> from January 22–23, 2020. We counted all four outcomes and kept every eligible forecast. {lead}</p>
    <article>{"".join(f"<div><small>{label}</small><b>{pct(new[key])}</b><em>{pt(new[key] - prev[key])} pts vs earlier refit</em></div>" for key, label in [("accuracy", "Accuracy"), ("macro", "Macro F1"), ("cart", "Cart F1")])}</article>
    <h2>What the new inputs contributed</h2>
    <p>Both networks saw the same training examples and used the same architecture and starting weights. One received 40 additional signals covering the previous month and recent activity. The control received zeros in those positions. Each model chose its own score adjustments using December data.</p>
    {table(["Metric", "Control", "Expanded", "Change (pts)", "95% interval (pts)"], keyrows)}
    <small>Changes use unrounded values. Intervals come from 2,000 paired resamples of 64 shopper groups. They measure uncertainty in this window. They cannot predict a later change in shopping patterns.</small>
    <p style="margin-top:3mm">The added history improved macro F1. The accuracy interval includes zero, so we found no clear accuracy gain from the features alone. The expanded model identified {cls[1]["tp"] - base["classes"][1]["tp"]:,} more cart additions than the control and raised {cls[1]["fp"] - base["classes"][1]["fp"]:,} more false cart alerts.</p>
    <h2>How the time split worked</h2>
    {table(["Purpose", "Decisions in UTC", "Count", "Follow-up through"], [["Training", "Nov 13–14, Nov 22–23, Dec 13–14", f"{sum(lock['train']):,}", "Dec 21"], ["Calibration", "Dec 22–23", f"{sum(lock['validation']):,}", "Dec 30"], ["Final test", "Jan 22–23", f"{n:,}", "Jan 30"]])}
    <p>October supplied history for November. Earlier November and December test periods became development data. We froze the checkpoints and decision rules before scoring January. Earlier activity remains visible at each decision, including past actions by returning shoppers.</p>
    <small>We used the first event of each observed type per shopper per UTC day. The next view, cart addition or purchase within seven days supplies the label. No further event within that time means inactive. The study does not use simulated channel changes.</small>""",
    )
    groups = []
    for key, label in [
        ("previous month", "Seen in December"),
        ("no previous month", "Unseen in December"),
        ("same product", "Same item in December"),
        ("first event this month", "First January event"),
        ("previous events this month", "Earlier January events"),
    ]:
        g = d["groups"][key]
        e = g["Expanded"]
        groups.append(
            [
                label,
                f"{group_length(e):,}",
                pct(e["accuracy"]),
                pct(e["macro"]),
                pt(e["macro"] - g["Control"]["macro"]),
            ]
        )
    errors = page(
        2,
        "Where the model still makes mistakes",
        f"""
    <p>The model got {correct(new):,} decisions right and {n - correct(new):,} wrong. To exceed 90% accuracy on these rows, it would need {need:,} additional correct predictions with no additional errors.</p>
    {table(["Outcome", "Actual", "Precision", "Recall", "F1", "False alerts", "Missed"], [[c["label"], f"{c['support']:,}", pct(c["precision"]), pct(c["recall"]), pct(c["f1"]), f"{c['fp']:,}", f"{c['fn']:,}"] for c in cls])}
    <h2>Actual outcomes by prediction</h2>
    {table(["Actual ↓ / Predicted →", *ACTIONS], [[label, *[f"{k:,}" for k in row]] for label, row in zip(ACTIONS, mat)])}
    <p>The model predicted a view for {mat[1][0]:,} actual cart additions. In the other direction, {mat[0][1]:,} of {cls[1]["fp"]:,} false cart alerts were followed by a view. At the measured Cart F1, even setting the other three F1 scores to 100% would give {pct((3 + new["cart"]) / 4)} macro F1. Every class must exceed 60% F1 for the mean to exceed 90%.</p>
    <p><b>The biggest source of error was return activity.</b> Confusing a view with seven days of inactivity accounted for {mat[0][3] + mat[3][0]:,} mistakes ({pct((mat[0][3] + mat[3][0]) / (n - correct(new)))} of all errors). Test traffic source and earlier engagement first for accuracy. Test cart and checkout events for minority-class F1.</p>
    <h2>Who had useful history?</h2>
    {table(["Decision group", "Count", "Accuracy", "Macro F1", "vs control (pts)"], groups)}
    <small>“Seen” means the same user ID appeared in the preceding month. A missing match could mean a new identifier. Same-item decisions are a subset of the first row. The last two rows group forecasts separately by activity in January. Only the overall result is used for the target.</small>""",
    )
    diagrows = [
        [k, *[pt(r["mean"][i]) for i in (0, 1, 3, 5)]]
        for k, r in diag["deltas"].items()
    ]
    signals = page(
        3,
        "Which signals are worth collecting?",
        f"""
    <p>On the {diag["n"]:,} December calibration decisions we shuffled one group of inputs at a time among shoppers with the same starting action. The table gives the average drop over three shuffles in percentage points. A larger drop indicates stronger model reliance.</p>
    {table(["Inputs shuffled", "Accuracy", "Macro F1", "Cart F1", "Inactive F1"], diagrows)}
    <small>Shuffling can break real correlations. Effects overlap and cannot be added together. The separate control on page 1 is the direct test of the combined inputs. Neither analysis establishes causation.</small>
    <h2>1 &nbsp; Distinguish browsing from cart intent</h2>
    <p>Request earlier product-list clicks, variant selections, search counts, quantity edits and removals. Derive repeat selection and open basket state from changes already recorded. Measure missed additions and false cart alerts separately. An eventual basket total would reveal later behaviour.</p>
    <h2>2 &nbsp; Distinguish a cart from a likely purchase</h2>
    <p>Request earlier checkout starts, completed steps, delivery fees shown, stock status and the offer visible at that time. Compare purchase precision and recall after cart additions. Exclude later payment success, order confirmation and redeemed discounts.</p>
    <h2>3 &nbsp; Distinguish inactivity from a tracking gap</h2>
    <p>Request prior traffic source, broad device class and consented account continuity. Use service health records to audit missing follow-up separately. Never feed future outages, next login or eventual session length to the model.</p>
    <div class="note">Each new event needs a pseudonymous join key, event time and recorded time. Both times must precede the forecast. These proposed feeds were unavailable in the study. No measured evidence guarantees that adding them will achieve 90%.</div>
    <small>See <a href="https://developers.google.com/analytics/devguides/collection/ga4/ecommerce">Google’s ecommerce measurement guide</a> for event examples and the accompanying retail_signals.csv for the proposed fields and exclusions.</small>""",
    )
    rows = [
        [
            name(k),
            pct(m["accuracy"]),
            pct(m["macro"]),
            pct(m["cart"]),
            pct(m["classes"][2]["f1"]),
            f"{m['classes'][1]['fp']:,}",
        ]
        for k, m in models.items()
    ]
    comparison = page(
        4,
        "All models on the January holdout",
        f"""
    <p>Raw predictions take the highest model score. The expanded model and its control use adjustments fitted by starting action. The earlier refits use the November rules. All entries use exactly the same {n:,} labels.</p>
    <div class="dense">{table(["Model or rule", "Accuracy", "Macro F1", "Cart F1", "Buy F1", "False carts"], rows)}</div>
    <small>Earlier models had different training periods. Only the new control isolates the effect of extra history. Each new network trained for five epochs with weighted cross-entropy. We selected the epoch and score adjustments with the highest sum of accuracy and macro F1 in December.</small>
    <h2>Source and timing limits</h2>
    <small>The <a href="https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store">multi-category store dataset</a> from <a href="https://rees46.com/en/datasets">REES46</a> covers web activity. We read {d["source"]["raw"]:,} <a href="https://data.rees46.com/datasets/marketplace/2020-Jan.csv.gz">January events</a> and retained {d["source"]["valid"]:,}. We checked all labels and timestamps against the source rows. Equal timestamps follow file order. Arrival times are unavailable, so this replay assumes events were available when logged. A live system must check ingestion delays.</small>""",
    )
    css = (
        Path("docs/report.html").read_text().split("</style>")[0]
        + """
    header span{float:right}section{font-size:11pt;line-height:1.43;padding-top:16mm}header{margin-bottom:8mm}
    h1{font-size:23pt;margin:3mm 0 5mm}h2{font-size:13.6pt;margin:5mm 0 2mm}
    article{border-radius:3mm;display:flex;justify-content:space-between;gap:1mm;padding:5mm;background:#e6f5ef;margin:5mm 0}
    article div{width:32%}article b{display:block;font:bold 22pt Georgia;color:#075c54;line-height:1.45}
    em{font:9pt Arial;color:#285d57}table{font-size:9.5pt;margin:3mm 0 4mm}th,td{padding:1.5mm 1.1mm}
    small{font:9.7pt/1.38 Arial} .dense table{font-size:9pt}.dense td{padding:1.12mm .8mm}
    .dense tr:nth-child(2){background:#e3f4ee;font-weight:bold}.note{padding:4mm;background:#e8f4f2;margin:4mm 0;font-size:10.5pt}
    </style><title>January holdout | Journey Lab</title>"""
    )
    Path("docs/january.html").write_text(
        css + primary + errors + signals + comparison + "</html>"
    )


if __name__ == "__main__":
    write()
