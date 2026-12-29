"""Build the evidence note from the two locked studies and validation diagnostics."""

from common import Path, read

data = read("reports/retail.json")
diag = read("reports/retail_diagnostics.json")
available = read("reports/retail_availability.json")
names = {"ga4": "Google Merchandise Store", "cosmetics": "Cosmetics store"}
short = {"ga4": "Google", "cosmetics": "Cosmetics"}


def pct(x):
    return f"{x:.2%}"


def pt(x):
    return f"{100 * x:+.2f}" if abs(x) >= 0.00005 else "0.00"


def num(x):
    return f"{x:,}"


def table(headers, rows, marks=()):
    head = "".join(f"<th>{h}</th>" for h in headers)
    text = ""
    for i, row in enumerate(rows):
        cls = ' class="mark"' if i in marks else ""
        text += f"<tr{cls}>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{text}</tbody></table>"


def page(i, title, text, cls=""):
    return f"""<section class="{cls}"><header>JOURNEY LAB &nbsp; / &nbsp; NEXT CUSTOMER ACTION <span>RETAIL STUDY &nbsp; · &nbsp; {i:02d} / 05</span></header><h1>{title}</h1>{text}<footer>Context-Aware Transformer &nbsp; / &nbsp; Independent store tests<span>Mohan Babu University</span></footer></section>"""


def overview():
    rows, changes = [], []
    for s, d in data.items():
        full, core = [d["models"][k] for k in ["Context", "Core"]]
        assert not any(m["passes"] for m in d["models"].values())
        for model, r in [("Core", core), ("With context", full)]:
            rows.append(
                [
                    short[s] + " · " + model,
                    num(d["n"]),
                    pct(r["accuracy"]),
                    pct(r["macro"]),
                    pct(r["cart"]),
                ]
            )

        def change(f, d=d, full=full, core=core):
            a, b = d["intervals"]["Core"][f]
            return f"{pt(full[f] - core[f])} ({pt(a)} to {pt(b)})"

        changes.append(
            [
                short[s],
                change("accuracy"),
                change("macro"),
                pt(full["cart"] - core["cart"]),
            ]
        )
    g, c = data.values()
    return page(
        1,
        "Do richer interactions help?",
        f"""
    <p class="lead">Earlier browsing activity helped the Transformer distinguish views from inactivity in the Google sample. Cart removals added little overall at the cosmetics store. Both models still missed most purchases.</p>
    <div class="box"><b>Neither test reached the target.</b> Accuracy and macro F1 had to exceed 90% together across every eligible forecast. All four outcomes counted equally toward macro F1.</div>
    <h2>Results on later dates</h2>
    {table(["Store and inputs", "Forecasts", "Accuracy", "Macro F1", "Cart F1"], rows, [1, 3])}
    <p>We retrained the same Transformer twice per store. Both versions used the current action, recent sequence and prior shopping history. The core version masked the extra inputs. We chose both decision rules on earlier validation dates.</p>
    <h2>What changed with extra inputs?</h2>
    {table(["Store", "Accuracy (95% interval)", "Macro F1 (95% interval)", "Cart F1"], changes)}
    <small>Differences in percentage points from unrounded scores. Paired estimates use 2,000 resamples of 64 shopper groups. They describe variation within the test period for a single fitted model pair.</small>
    <p>To exceed 90% macro F1, every class must exceed 60% F1 even if the other three are perfect. Purchase is far below that minimum. Avoid automated offers based on these scores.</p><h2>Two separate experiments</h2>
    <p>Google supplied an obfuscated sample with {num(g["source"]["n"])} events. The cosmetics log contains {num(c["source"]["n"])} events from a separate retailer. No identities were matched across stores. The scores cannot establish an improvement over the earlier marketplace study.</p>
    <p>These experiments measure recorded online actions. Neither supplies linked physical store visits. The existing channel simulation remains separate.</p>""",
    )


def detail(s, i):
    d = data[s]
    g = s == "ga4"
    date = "January 1–23, 2021" if g else "February 1–21, 2020"
    r = d["models"]["Context"]
    labels = {
        "Context": "Context Transformer",
        "Core": "Core Transformer",
        "GRU": "GRU with context",
        "Order": "Event-order Transformer",
        "Logistic": "Logistic regression",
        "Majority": "Majority",
        "Markov": "Markov chain",
    }
    rows = []
    for k, v in labels.items():
        for suffix in ("", " raw"):
            if k + suffix not in d["models"]:
                continue
            m = d["models"][k + suffix]
            rows.append(
                [
                    v,
                    "Raw"
                    if suffix
                    else "Fixed"
                    if k in ("Majority", "Markov")
                    else "Adjusted",
                    pct(m["accuracy"]),
                    pct(m["macro"]),
                    pct(m["cart"]),
                    pct(m["classes"][2]["f1"]),
                ]
            )
    stats = [
        [
            b["label"],
            num(b["support"]),
            pct(b["precision"]),
            pct(b["recall"]),
            pct(b["f1"]),
            num(b["fp"]),
            num(b["fn"]),
        ]
        for b in r["classes"]
    ]
    mat = r["matrix"]
    context = (
        "Earlier page activity, search, product selections, promotions, checkout steps and cart units, plus device and acquisition data. The flattened file lacks individual item identifiers."
        if g
        else "Earlier cart removals, item and category matches, and net additions since purchase. The core model also used product, category and price. Net additions only approximate basket size."
    )
    comparison = (
        "Logistic regression led on accuracy. The raw Context Transformer had the highest macro F1. Validation adjustments improved accuracy and reduced cart recall relative to the raw Transformer."
        if g
        else "The GRU had slightly higher accuracy. The macro F1 gap between the adjusted Transformer and GRU was small, and its 95% interval included zero."
    )
    return page(
        i,
        names[s],
        f"""
    <p class="eyebrow">{date} &nbsp; · &nbsp; {num(d["n"])} forecasts &nbsp; · &nbsp; {num(d["users"])} shopper IDs</p>
    <p>{context}</p>
    {table(["Model", "Rule", "Accuracy", "Macro F1", "Cart F1", "Purchase F1"], rows, [0])}
    <small>Raw selects the largest model score. Adjusted adds class offsets chosen by current action on validation dates. Fixed rules use training frequencies. The shaded row was selected before testing.</small>
    <h2>Errors in the adjusted Context Transformer</h2>
    {table(["Outcome", "Actual", "Precision", "Recall", "F1", "False alerts", "Missed"], stats)}
    <p>Of {num(r["classes"][1]["fp"])} false cart alerts, {num(mat[0][1])} were views, {num(mat[3][1])} were inactive and {num(mat[2][1])} were purchases. The model predicted a view for {num(mat[1][0])} real cart additions.</p>
    <p>Only {num(r["classes"][2]["tp"])} of {num(r["classes"][2]["support"])} purchases were identified. Of the missed purchases, {num(mat[2][0])} were classified as views and {num(mat[2][1])} as carts.</p>
    <p>{comparison}</p>""",
        "detail",
    )


def timing():
    p = available["ga4"]["purchase"]
    rows = []
    for store, label in [("ga4", "Checkout"), ("cosmetics", "Removal")]:
        for outcome in ("purchase", "cart"):
            a = available[store][outcome]
            rows.append(
                [
                    label + " · next " + outcome,
                    num(a["n"]),
                    num(a["earlier"]),
                    num(a["recent"]),
                    num(a["later_only"]),
                ]
            )
    drows = []
    for s, labels in [
        (
            "ga4",
            [
                ("Engagement and page activity", "Pages and engagement"),
                (
                    "Selections, search and promotions",
                    "Search, selection and promotion",
                ),
                (
                    "Checkout and shipping or payment steps",
                    "Checkout, shipping and payment",
                ),
                ("Device and acquisition", "Device and acquisition"),
            ],
        ),
        (
            "cosmetics",
            [
                ("Removal counts", "Removal counts"),
                ("Timing and session", "Removal timing and session"),
                ("Net additions since purchase", "Net additions since purchase"),
            ],
        ),
    ]:
        for key, label in labels:
            drows.append([short[s] + " · " + label, *map(pt, diag[s][key]["mean"])])
    return page(
        4,
        "When did the signal arrive?",
        f"""
    <p class="lead">In Google’s validation period, {num(p["later_only"])} of {num(p["n"])} next purchases had their first recorded checkout, shipping or payment step after the forecast. The model could only see such a step for the other {num(p["earlier"])}.</p>
    <h2>Availability before the decision</h2>
    {table(["Signal · outcome", "Cases", "Earlier", "Last 30 min", "Later only"], rows)}
    <small>Counts use validation dates only. Checkout covers three Google checkout steps. Removal refers to cosmetics cart removals. Recent events are a subset of earlier events. “Later only” requires no previous record and a first signal strictly between forecast and outcome. Those later signals were excluded from training and prediction.</small>
    <h2>Which inputs did the model rely on?</h2>
    {table(["Inputs shuffled on validation", "Accuracy", "Macro F1", "Cart F1"], drows)}
    <small>Mean loss in percentage points across three shuffles among decisions with the same current action. Positive values indicate that disrupting these inputs hurt the fitted model. Correlated inputs can substitute for one another. This check cannot establish a causal effect.</small>
    <h2>What to collect next</h2>
    <p><b>For carts,</b> record variant selection, list position and the confirmed basket before the decision. Compare false cart alerts and missed additions at the same alert volume.</p>
    <p><b>For purchases,</b> record the price, stock status, delivery fee and promised date the shopper actually saw. Capture event time and receipt time. Test only values available by the forecast, with a fresh month reserved for evaluation.</p>
    """,
        "timing",
    )


def checks():
    rows = []
    for s, d in data.items():
        for name, r, n in [
            ("Strictly later", d["models"]["Context"], d["n"]),
            ("File order", d["timing"]["old_order"], d["n"]),
            ("No ties", d["timing"]["no_ties"], d["unambiguous"]),
        ]:
            rows.append(
                [short[s] + " · " + name, num(n), pct(r["accuracy"]), pct(r["macro"])]
            )
    return page(
        5,
        "How we protected the test",
        f"""
    <p>At the first view, cart addition and purchase per shopper per UTC day, predict the next one of these actions within seven days. Inactive means none appeared in that window. Only the current event and strictly earlier history enter the model. A returning shopper may appear in a later split.</p>
    <h2>Forecast dates and number of decisions</h2>
    {table(["Store", "Training", "Validation", "Test"], [[short[s], *[f"{date}<br>{num(data[s]['verified']['labels'][split])}" for date, split in zip(dates, ["train", "validation", "test"])]] for s, dates in [("ga4", ["Nov 2 – Dec 3, 2020", "Dec 11–22, 2020", "Jan 1–23, 2021"]), ("cosmetics", ["Nov 1 – Dec 15, 2019", "Dec 24, 2019 – Jan 14, 2020", "Feb 1–21, 2020"])]])}
    <p>Each split has seven days of follow-up before the next begins. We trained each neural model for five epochs with inverse square root class weights. We chose the epoch and class offsets by the sum of validation accuracy and macro F1. Both stores’ models were frozen before test scoring.</p>
    <p>We independently recomputed every target and replayed 1,152 truncated histories per store. The files lack receipt timestamps. The audit verifies event-time ordering only. Live delivery delays and gaps in tracking remain unknown.</p>
    <h2>What if two events share a timestamp?</h2>
    {table(["Rule", "Forecasts", "Accuracy", "Macro F1"], rows, [0, 3])}
    <p>The primary rule uses the first strictly later timestamp. File order resolves multiple labels at that future time. Allowing a simultaneous next event instead changes {num(data["ga4"]["changed"])} Google and {num(data["cosmetics"]["changed"])} cosmetics labels. “No ties” excludes ties at either end. Neither sensitivity check changes the primary result.</p>
    <h2>Sources and limitations</h2>
    <p><a href="https://developers.google.com/analytics/bigquery/web-ecommerce-demo-dataset">Google Analytics sample</a> · <a href="https://www.kaggle.com/datasets/hashiromer/ga4-merchandise-store-flattened-bigquery">Flattened download</a> · <a href="https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-cosmetics-shop">REES46 cosmetics log</a></p>
    <small>Google documents placeholders and consistency limits. Cosmetics covers October 2019 through February 2020 and lacks checkout detail. Neither file supplies live availability or shipping quotes. Archive hashes and fitted rules are recorded in experiments/retail/locked.json.</small>""",
        "checks",
    )


def write():
    css = Path("docs/report.html").read_text().split("</style>")[0]
    css += """body{font-size:11pt;line-height:1.39}header{margin-bottom:8mm}header span{float:right}h1{margin-bottom:5mm}h2{margin:5.5mm 0 2.5mm}p{margin-bottom:3.2mm}.box{padding:4mm 5mm;background:#e9f5f2;border-left:3px solid #147666;margin:5mm 0}.lead{font:14pt/1.36 Georgia;color:#174f4a}.eyebrow{color:#14665f;font-weight:bold}table{font-size:9.7pt;margin:2.5mm 0 4mm}td,th{padding:1.6mm 1mm}.mark td{font-weight:bold;background:#f2f7f5}.detail table{font-size:9.3pt}.detail td,.detail th{padding:1.8mm 1mm}.detail h2{margin-top:5mm}small{font:9.6pt/1.38 Arial}.timing table{font-size:9.65pt}.checks,.timing{font-size:10.7pt}.checks table{font-size:9.6pt}footer,header{font-size:8.6pt}</style><title>Journey Lab | Two independent retail tests</title>"""
    Path("docs/retail.html").write_text(
        css
        + overview()
        + detail("ga4", 2)
        + detail("cosmetics", 3)
        + timing()
        + checks()
    )


if __name__ == "__main__":
    write()
