"""Generate the local interactive presentation and printable research documents from the run."""

from common import *
import shutil

s = read("reports/audit.json")
config = read("reports/selection.json")
R = {r["name"]: r for r in read("reports/metrics.json")}
A = R[config["A"]]
B = R[config["B"]]
oldA = R["A-v3"]
oldB = R["B-v3"]
X = read("reports/explanation.json")
ci = read("reports/intervals.json")
S = B["switch"]["all"]
P = oldB["switch"]["all"]
O = B["switch"]["online_store"]
bal = S["at_balanced"]
prior = P["at_balanced"]
da = A["action"]["macro_f1"] - oldA["action"]["macro_f1"]
scenario = X["scenario"]
original = scenario["original"]
changed = scenario["modified"]
title = (
    "Context-Aware Omnichannel Retail Customer Journey Prediction Using Deep Learning"
)
team = "R. Srivalli, V. Vishnu Sai, M. SriLakshmi and B. Bhumika"
names = {
    "majority": "Majority",
    "markov": "Markov",
    "linear": "Logistic regression",
    "gru": "GRU",
    "order": "Event order only",
    "full": "Context Transformer",
}


def fmt(x):
    return f"{x:.4f}"


def table(cols, rows):
    return (
        "<table><thead><tr>"
        + "".join(f"<th>{i}</th>" for i in cols)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in rows)
        + "</tbody></table>"
    )


def comparison(exp, brief=False):
    rows = []
    for k, n in list(names.items()) + [
        ("v3", "Previous Transformer"),
        ("v3_gru", "Previous GRU"),
        (config[exp][2:] + "_gru", "Matched GRU"),
        (config[exp][2:], "New Transformer"),
    ]:
        m = R[exp + "-" + k]
        if k == "full":
            n = "Original Transformer"
        a = m["action"]
        if exp == "A":
            rows.append(
                [
                    n,
                    fmt(a["macro_f1"]),
                    fmt(a["accuracy"]),
                    fmt(m["action_policy"]["macro_f1"]),
                ]
            )
        else:
            rows.append(
                [
                    n,
                    fmt(m["channel"]["macro_f1"]),
                    fmt(m["switch"]["all"]["ap"]),
                    fmt(m["switch"]["online_store"]["f1"]),
                ]
            )
    return table(
        ["Method", "F1", "Accuracy", "Adjusted F1"]
        if exp == "A"
        else ["Method", "Channel F1", "Switch AP", "Store F1"],
        rows,
    )


def ablations():
    return table(
        ["B variant", "Action F1", "Channel F1", "Switch AP", "Store F1"],
        [
            [
                label,
                fmt(m["action"]["macro_f1"]),
                fmt(m["channel"]["macro_f1"]),
                fmt(m["switch"]["all"]["ap"]),
                fmt(m["switch"]["online_store"]["f1"]),
            ]
            for label, m in [("New model", B)]
            + [
                (
                    "No "
                    + {
                        "behavior": "customer counts",
                        "promo": "offers",
                        "profiles": "new history",
                    }.get(k, k),
                    R[config["B"] + "_" + k],
                )
                for k in [
                    "inventory",
                    "promo",
                    "time",
                    "behavior",
                    "channel",
                    "profiles",
                ]
            ]
        ],
    )


def cut_table():
    return table(
        ["Operating rule", "Alert rate", "Precision", "Recall", "F1"],
        [
            [
                label,
                f"{r['alert_rate']:.1%}",
                fmt(r["precision"]),
                fmt(r["recall"]),
                fmt(r["f1"]),
            ]
            for label, r in [
                ("Previous, F1", P),
                ("New, F1", S),
                ("Previous, balanced", prior),
                ("New, balanced", bal),
                ("New, 0.50", S["at_half"]),
            ]
        ],
    )


def interval(key, ref="v3"):
    q = ci[key][ref]
    return f"[{q[0]:+.4f}, {q[2]:+.4f}]"


diff = [
    A["action"]["confusion"][i][i] - oldA["action"]["confusion"][i][i] for i in range(4)
]
tradeoff = f"Compared with the previous model, we correctly identified {diff[1]:,} more cart additions, {diff[2]:,} more purchases and {diff[3]:,} more periods of inactivity. We missed {-diff[0]:,} more views."
uncertainty = f"The 95% interval for the change in switch F1 is {interval('B_all')}. It includes zero."


def movement(before, after, percent=False):
    fmtval = lambda x: f"{x:.2%}" if percent else fmt(x)
    if fmtval(after) == fmtval(before):
        return f"held at {fmtval(after)}"
    return (
        "rose" if after > before else "fell"
    ) + f" from {fmtval(before)} to {fmtval(after)}"


observed = f"Action macro F1 {movement(oldA['action']['macro_f1'], A['action']['macro_f1'])}. Accuracy {movement(oldA['action']['accuracy'], A['action']['accuracy'], True)}."
switching = f"Switch F1 {movement(P['f1'], S['f1'])}. Online-to-store F1 {movement(oldB['switch']['online_store']['f1'], O['f1'])}."
caution = "We used these same November dates to evaluate earlier models. We selected the new settings on validation data, then scored the test dates again. A later month would give us an independent check."
abtext = f"Without inventory, online-to-store F1 {movement(O['f1'], R[config['B'] + '_inventory']['switch']['online_store']['f1'])}. Without the current channel, channel F1 {movement(B['channel']['macro_f1'], R[config['B'] + '_channel']['channel']['macro_f1'])}."
case = (
    f"The chance of a store visit {movement(original['online_store'], changed['online_store'], True)}. "
    + (
        "The app remained the most likely channel."
        if not scenario["changed"]
        else "The most likely channel changed to "
        + changed["channel_label"].lower()
        + "."
    )
)
slices = read("reports/slices.json")


def errors():
    def row(i, word):
        cm = A["action"]["confusion"]
        count = sum(cm[i])
        hit = cm[i][i]
        return [
            word,
            f"{count:,}",
            f"{hit:,}",
            f"{sum(r[i] for r in cm) - hit:,}",
            fmt(oldA["action"]["per_class"][i]),
            fmt(A["action"]["per_class"][i]),
        ]

    return table(
        ["Action", "Actual", "Correct", "False calls", "Prior F1", "New F1"],
        [row(i, w) for i, w in enumerate(ACTIONS)],
    )


def cohorts():
    rows = []
    for word, stats in slices[config["A"]].items():
        rows.append(
            [
                word,
                f"{stats['count']:,}",
                f"{stats['inactive_rate']:.1%}",
                f"{slices['A-v3'][word]['accuracy']:.1%}",
                f"{stats['accuracy']:.1%}",
            ]
        )
    return table(
        [
            "History or last action",
            "Decisions",
            "Inactive",
            "Prior accuracy",
            "New accuracy",
        ],
        rows,
    )


def versions():
    out = []
    for label, key in [
        ("Original", "full"),
        ("Previous", "v3"),
        ("New", config["A"][2:]),
    ]:
        a = R["A-" + key]
        b = R["B-" + (config["B"][2:] if label == "New" else key)]
        out.append(
            [
                a["action"]["accuracy"],
                a["action"]["per_class"][2],
                a["action"]["macro_f1"],
                a["action_policy"]["macro_f1"],
                b["channel"]["macro_f1"],
                b["switch"]["all"]["f1"],
                b["switch"]["all"]["ap"],
                b["switch"]["online_store"]["f1"],
            ]
        )
    return table(
        ["Measure", "Original", "Previous", "New"],
        [
            [k] + [f"{v[i]:.2%}" if i == 0 else fmt(v[i]) for v in out]
            for i, k in enumerate(
                [
                    "Action accuracy",
                    "Purchase F1",
                    "Action macro F1",
                    "Adjusted macro F1",
                    "Channel macro F1",
                    "Switch F1",
                    "Switch average precision",
                    "Online-to-store F1",
                ]
            )
        ],
    )


best = max(
    [
        R["A-" + k]
        for k in list(names)
        + ["v3", "v3_gru", config["A"][2:] + "_gru", config["A"][2:]]
    ],
    key=lambda m: m["action"]["macro_f1"],
)
splits = table(
    ["Cohort", "Decision dates", "Follow through", "Examples"],
    [
        [k.title(), d, f, f"{sum(s['splits'][k]):,}"]
        for k, d, f in zip(
            SPLITS,
            ["Nov 1–5", "Nov 13–14", "Nov 22–23"],
            ["Nov 12", "Nov 21", "Nov 30"],
        )
    ],
)


cal = table(
    ["Head", "Temperature", "Raw ECE", "Scaled ECE"],
    [
        [n, fmt(m["temperature"]), fmt(m["before"]["ece"]), fmt(m["ece"])]
        for n, m in [
            ("A action", A["action"]),
            ("B action", B["action"]),
            ("B channel", B["channel"]),
        ]
    ],
)
sw = table(
    ["Transition", "Positives", "Precision", "Recall", "F1"],
    [
        [
            k.replace("_", " to ").title(),
            f"{r['positive']:,}",
            fmt(r["precision"]),
            fmt(r["recall"]),
            fmt(r["f1"]),
        ]
        for k, r in B["switch"].items()
    ],
)
refs = """[1] A. Vaswani et al., “Attention Is All You Need,” NeurIPS, 2017. <a href="https://arxiv.org/abs/1706.03762">arXiv 1706.03762</a>.<br>
[2] K. Cho et al., “Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation,” EMNLP, 2014. <a href="https://arxiv.org/abs/1406.1078">arXiv 1406.1078</a>.<br>
[3] M. Sundararajan, A. Taly and Q. Yan, “Axiomatic Attribution for Deep Networks,” ICML, pp. 3319–3328, 2017. <a href="https://proceedings.mlr.press/v70/sundararajan17a.html">PMLR 70</a>.<br>
[4] C. Guo et al., “On Calibration of Modern Neural Networks,” ICML, pp. 1321–1330, 2017. <a href="https://proceedings.mlr.press/v70/guo17a.html">PMLR 70</a>."""


def deck():
    slides = []

    def add(head, body, support, source, notes):
        slides.append(
            f"<section><h1>{head}</h1><div>{body}</div><p>{support}</p><footer>{source}</footer><aside>{notes}</aside></section>"
        )

    def pair(a, b, c, d):
        return (
            f"<article><div><h2>{a}</h2>{b}</div><div><h2>{c}</h2>{d}</div></article>"
        )

    add(
        title,
        "Mohan Babu University, Tirupati<br>Computer Science and Engineering (AI &amp; ML)",
        team,
        "Batch 4, Section B1 &nbsp; &nbsp; Academic year 2026–2027 &nbsp; &nbsp; Guide Dr. U. Pavan Kumar",
        "Ask whether an apparent cart abandonment could conceal an in-store purchase. The file cannot establish that outcome.",
    )
    add(
        "What can a November clickstream tell us?",
        pair(
            "Observed actions",
            "The file records 67,501,979 events for 3,696,117 customers. We predict the next view, cart addition, purchase or seven days of inactivity.",
            "Simulated channels",
            "We simulate the website, app and store. A shopper is more likely to visit a store when an item is in stock nearby.",
        ),
        "No event identifies a sales channel. An online cart without a purchase leaves the eventual store outcome unknown.",
        "November 2019 event audit and simulation specification",
        "The data covers 190,662 products. Explain that the channel exercise validates the implementation under stated assumptions.",
    )
    add(
        "Every prediction has seven days of follow-up",
        splits,
        "We score the first instance of each action per customer per UTC day. All events remain available as history and possible outcomes.",
        "November 2019 cohort audit",
        "A decision late on November 23 can mature late on November 30. The split protects each earlier cohort from labels that arrive in a later period.",
    )

    add(
        "What can earlier shoppers tell us?",
        pair(
            "Customer history",
            "A shopper has just added a product to the cart. Did they view it several times? Have similar visits ended in a purchase?",
            "Product history",
            "We look at how other shoppers responded to the same product, category or brand on earlier days. Each response has a full hour of follow-up.",
        ),
        "The model also sees product demand over the four most recent complete six-hour periods.",
        "Revised architecture and validation protocol",
        "Explain that future transaction logs and same-block purchases cannot inform a decision.",
    )
    add(
        "How the three versions compare",
        versions(),
        observed,
        "Actions come from the event log. The final four rows use simulated channels.",
        "Explain that the adjusted rule changes how the model chooses a class. Standard F1 uses the highest probability.",
    )
    add(
        "Which actions did the model miss?",
        errors(),
        tradeoff,
        "Observed actions. Prior F1 refers to the previous Transformer.",
        "Ask what a false purchase prediction might cost a retailer.",
    )
    add(
        "Observed action prediction",
        comparison("A"),
        observed,
        "Experiment A, 595,747 November decisions. Adjusted F1 uses validation offsets.",
        "The standard F1 column uses the highest-probability label. Offsets change the decision without changing probabilities.",
    )
    add(
        "Simulated channel and switch prediction",
        comparison("B"),
        f"Switch F1 {movement(P['f1'], S['f1'])}. {uncertainty}",
        "Experiment B, 487,375 active examples. AP means average precision. Store F1 measures online-to-store detection.",
        "A channel can stay the most likely destination even when store probability changes.",
    )
    add(
        "Switch alerts depend on the cutoff",
        cut_table(),
        f"At the balanced cutoff, the revised model flags {bal['predicted']:,} cases. Of these, {bal['predicted'] - round(bal['precision'] * bal['predicted']):,} are false alerts.",
        "Experiment B. The balanced rule maximises validation balanced accuracy.",
        "Compare like-for-like cutoffs separately from changes in the operating rule.",
    )
    add(
        "Which inputs help predict a switch?",
        ablations(),
        abtext,
        "Experiment B. Each model trained for four epochs with the same decision dates.",
        "Effects reflect the transition mechanism used to generate channels. Store F1 refers to an online start.",
    )
    add(
        "How reliable are the probabilities?",
        cal,
        "Lower expected calibration error (ECE) indicates closer agreement between confidence and accuracy. Temperature scaling preserves the winning label.",
        "Separate validation temperatures for each head and ten confidence bins on test.",
        "Check the change for each head. The validation activity spike can affect transfer.",
    )
    add(
        "A simulated pickup scenario",
        pair(
            "Original conditions",
            "The app shows five units in stock. Pickup is unavailable and the discount is zero.",
            "Modified conditions",
            "We set stock to 20 units, enable pickup and apply an eligible 30% discount while preserving the customer history.",
        ),
        case,
        "Model sensitivity only. This scenario cannot establish causal effects.",
        "Demonstrate this case with the first customer in the explanation report.",
    )
    add(
        "What a retailer would need to validate",
        pair(
            "Linked transactions",
            "Collect consented website, app and point-of-sale records with stock and offer snapshots as they existed at prediction time.",
            "A longer evaluation",
            "Repeat the test across months and locations. Measure the cost of false alerts and test any outreach policy in a controlled trial.",
        ),
        "The test dates were also used in the original study. A future month would give an independent check on these differences.",
        "Study limitations and proposed follow-up",
        "Close by comparing the GRU with the Transformer and asking which metric best matches the intended decision.",
    )
    html = (
        """<!doctype html><html lang="en"><meta charset="utf-8"><title>Retail journeys · Project defence</title><style>
    *{box-sizing:border-box}body{margin:0;background:#0b292f;display:grid;height:100vh;place-items:center;font-family:Arial,sans-serif}section{position:relative;display:none;background:#fffefa;color:#133139;width:min(100vw,177.77vh);aspect-ratio:16/9;padding:4% 5%;font-size:min(2.05vw,3.64vh);line-height:1.32}
    section.show{display:block}h1{margin:0 0 3%;font-size:1.72em;letter-spacing:-.035em;line-height:1.1}section:first-child{background:#10373b;color:white}section:first-child h1{margin:5% 0;width:92%;font-size:2.55em}section:first-child p{color:#ade9d7}section:first-child footer{color:#cff8f1}p{color:#126457;font-size:.94em;margin:3% 0}article{display:flex;gap:7%;padding:2% 0}article div{flex:1}h2{font-size:1.07em}footer{position:absolute;bottom:5%;font-size:.57em;color:#53696e}aside{display:none}aside.open{display:block;background:#102e33;color:white;position:absolute;bottom:12%;padding:2%;width:87%;font-size:.85em}
    table{width:100%;border-collapse:collapse;font-size:.72em}td,th{border-bottom:1px solid #cfdbd8;text-align:right;padding:.30em}td:first-child,th:first-child{text-align:left}th{color:#106759}nav{position:fixed;bottom:1%;right:1%;background:#10373b;padding:5px;color:white;font-size:14px}button{cursor:pointer;border:0;background:none;color:white;padding:5px 10px}
    @media print{@page{size:13.333in 7.5in;margin:0}body{display:block}section,section.show{display:block;break-after:page;width:100vw;height:100vh}nav,aside{display:none!important}}</style>"""
        + "".join(slides)
        + """<nav><button onclick="show(i-1)">←</button><span></span><button onclick="show(i+1)">→</button><button onclick="notes()">Notes</button><button onclick="document.documentElement.requestFullscreen()">Full screen</button></nav><script>
    let i=0,s=[...document.querySelectorAll('section')];function show(j){i=(j+s.length)%s.length;s.forEach((t,k)=>t.classList.toggle('show',k===i));document.querySelector('span').textContent=(i+1)+' / '+s.length}function notes(){s[i].querySelector('aside').classList.toggle('open')}onkeydown=e=>{if(['ArrowRight',' '].includes(e.key))show(i+1);if(e.key==='ArrowLeft')show(i-1);if(e.key==='n')notes()};show(0)</script></html>"""
    )
    for folder in ["docs", "frontend/public", "frontend/dist"]:
        Path(folder).mkdir(exist_ok=True, parents=True)
        Path(folder + "/presentation.html").write_text(html)


deck()


def reports():
    common = """<!doctype html><html lang="en"><meta charset="utf-8"><style>@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;font:11.5pt/1.45 Arial;color:#152f39}section{position:relative;width:210mm;height:296.8mm;padding:17mm 18mm 19mm;break-after:page}section:last-child{break-after:auto}header,footer{font:9pt Arial;color:#4e6b6c;letter-spacing:.5pt}header{margin-bottom:10mm}footer{position:absolute;bottom:10mm;left:18mm;right:18mm;border-top:1px solid #adc7c3;padding-top:3mm}footer span{float:right}h1{font: bold 25pt/1.12 Georgia;margin:4mm 0 6mm;letter-spacing:-.6pt}h2{font:bold 14pt Arial;color:#07665c;margin:6mm 0 2mm}p{margin:0 0 3.5mm}table{width:100%;border-collapse:collapse;font:10pt Arial;margin:4mm 0 5mm}td,th{text-align:right;border-bottom:1px solid #cddbdc;padding:2.2mm 1mm}th{color:#14665f;background:#edf6f4}td:first-child,th:first-child{text-align:left}a{color:#07665c}img{display:block;width:100%;object-fit:contain;max-height:98mm;margin:3mm auto}small{display:block;color:#496668;font-size:9.7pt}article{display:flex;gap:5mm}article img{width:48%} .cover{background:#10373b;color:white}.cover header,.cover footer,.cover h2{color:#a5e9d6}.cover h1{font-size:36pt;margin:35mm 0 14mm}.cover p{font-size:14pt;margin-bottom:10mm}
    .paper{font:10pt/1.21 'Times New Roman';color:#111;padding:16mm}.paper h1{font:21pt/1.1 'Times New Roman';text-align:center;margin-top:0;letter-spacing:0}.paper h2{font:small-caps 12pt 'Times New Roman';color:black;text-align:center;margin:3.5mm 0 2mm}.paper table{font:8pt 'Times New Roman';margin:2mm 0 3mm}.paper th,.paper td{padding:1.1mm .6mm;color:black;background:white}.paper p{text-align:justify;margin:0 0 2mm}.paper main{columns:2;column-gap:6mm}.paper main>*{break-inside:avoid}.paper small{font:9pt 'Times New Roman';color:#111}.paper footer{font:9pt 'Times New Roman'}</style>"""
    pages = []

    def add(name, text, kind=""):
        pages.append(
            f'<section class="{kind}"><header>MOHAN BABU UNIVERSITY &nbsp; / &nbsp; CSE (AI &amp; ML) &nbsp; / &nbsp; 2026–2027</header><h1>{name}</h1>{text}<footer>Retail customer journey prediction <span>{len(pages) + 1:02}</span></footer></section>'
        )

    def img(k):
        return f'<img src="../reports/figures/{k}.png">'

    add(
        title,
        f"<p>Final-year B.Tech project report</p><h2>Section B1, Batch 4</h2><p>{team}</p><h2>Project guide</h2><p>Dr. U. Pavan Kumar</p><p>Mohan Babu University, Tirupati</p>",
        "cover",
    )

    add(
        "What happens after a shopper adds an item?",
        f"""<p>A shopper puts a phone in their cart and leaves the site. They might return to compare prices, buy the phone in a shop or simply lose interest. The November event log can tell us what happened next on the platform. It cannot tell us whether a shop made the sale.</p>
        <h2>What we measured</h2><p>We made 595,747 seven-day forecasts. {observed} After adjusting class scores on validation data, macro F1 {movement(oldA["action_policy"]["macro_f1"], A["action_policy"]["macro_f1"])}.</p>
        {versions()}<small>The first four measures use observed actions. The other four come from the channel simulation. All three versions use the same decision dates.</small>
        <h2>What the comparison can tell us</h2><p>{switching} {uncertainty} We would need linked transactions to find out how often people actually switch.</p><p>{caution}</p>""",
    )
    add(
        "The November event log",
        """<p>PySpark read every CSV record under an explicit schema and wrote 64 Zstandard Parquet partitions. A separate line count matched all 67,501,979 records plus the header. The month spans November 1 at 00:00:00 through November 30 at 23:59:59 UTC.</p>"""
        + img("overview")
        + """<p>The log contains 63,556,110 views, 3,028,930 cart additions and 916,939 purchases. No removal action occurs. All rows passed the timestamp, identifier and nonnegative price checks. Category code is absent in 21,898,171 rows, brand in 9,218,235 and session ID in 10. The numerical category remains available.</p>
    <p>Hash comparison found 100,519 excess identical rows. We retained them because no event ID establishes which represent genuine repeat clicks. Source order resolves 174,897 adjacent same-second events within customers.</p>
    <small>Sessions restart at a session-ID change or a gap over 30 minutes. Cart abandonment means a cart session without any purchase. Retention means activity on multiple UTC dates. Repeat purchase counts buyers with at least two purchase events. None of these measures establishes a completed order.</small>""",
    )
    add(
        "Activity and class imbalance",
        img("activity")
        + """<p>Activity peaked at 6,502,957 events on November 16. This peak fell within validation follow-up. It may help explain differences between validation and test results, although the source does not identify a campaign or other cause.</p>"""
        + img("imbalance")
        + """<p>Customer reach counts distinct people at each stage irrespective of order. Among test outcomes, 438,342 are views, 28,494 are carts, 20,539 are purchases and 108,372 are inactive. Equal class weighting in macro F1 makes mistakes on the rarer classes visible.</p>""",
    )
    add(
        "Chronology and eligibility",
        splits
        + """<p>We score each customer’s first occurrence of each action on each eligible UTC date. This policy allows one decision at each observed stage per day and reduces repeated alerts. It changes the target population relative to scoring every click. We use every eligible example.</p>
    <p>At time t, the next record in that customer’s ordered stream supplies the label if it occurs no later than t + 604,800 seconds. Otherwise we record inactivity only after seven complete days. Even early positives outside the decision windows stay out of the cohorts. This prevents preferential inclusion of fast responses. A customer may return in later periods.</p>"""
        + img("distributions")
        + """<small>Rows of the transition matrix sum to one within rounding. The matrix uses all observed adjacent events, whereas the fitted Markov baseline uses training decision points only.</small>""",
    )
    add(
        "Simulation and model design",
        """<p>We draw the first channel with probabilities 0.55 website, 0.39 app and 0.06 store. At each next interaction, a persistence draw keeps an online channel with probability 0.52 or a store with probability 0.40. Otherwise the chance of drawing a store is 0.03 + 0.28 N + 0.17 P + 0.23 D E. Here N indicates nearby stock, P indicates pickup, D scales the previous discount by 30%, and E indicates eligibility. Remaining draws use a 54:46 web-to-app ratio. These design choices generate a noisy conditional task without looking at action labels.</p>
    <article><img src="data.svg"><img src="model.svg"></article>

    <p>The Transformer [1] uses one width-24 block with two attention heads and a 64-unit feed-forward layer. It combines learned positions with action, product, category and brand embeddings. We omit month progress, weekday, weekend and customer tenure to reduce reliance on the few dates in the training period.</p>
    <p>We combine the final representation with visit and item statistics. The channel head learns 18 distributions, one for each combination of starting channel, stock and pickup state, and discount endpoint. The eligible discount sets the blend between endpoints. A small correction comes from the shared history. A switch means any next channel other than the current one. Inactive examples contribute only to action prediction.</p>""",
    )
    add(
        "What the model knew at the time",
        """<p>Imagine a shopper adds a phone to their cart at 10:15 on 22 November. The model sees that addition and up to seven earlier events. It has no access to the next click. The phone is an example. The timing rules apply to every forecast.</p>
    <h2>Earlier visits by this shopper</h2><p>We track how many days the shopper has been active, when they last bought something and how often they viewed this product. For earlier events of the same type, we count what followed within an hour. A long pause can only enter the history once that hour has passed.</p>
    <h2>Recent demand for the item</h2><p>The 10:15 forecast uses the four complete six-hour periods ending at 06:00 that morning. We count how often the product appeared, how often it reached a cart and how often someone bought it. The current price is compared with earlier prices.</p>
    <h2>How shoppers responded</h2><p>We also look at similar actions involving the same product, brand or category on 19–21 November. We count the next cart addition, purchase or hour of inactivity. We omit starting events in the last hour of each date so that every response window closes before the next day.</p>
    <h2>Where the forecast ends</h2><p>These one-hour summaries describe past visits. The prediction itself still covers seven days. In the dashboard, the follow-up button makes a separate request for the recorded outcome. The prediction service never receives that result as input.</p>
    <small>We added 12 customer measures and 12 product, category and brand measures to the previous 16 summary features. Empty histories use fixed starting values. No later click is needed to fill a missing value.</small>""",
    )
    add(
        "Training and model selection",
        f"""<p>We trained each candidate for four passes over all 1,378,697 examples on an Apple M2. AdamW used batches of 4,096, weight decay 0.015 and gradient clipping at 1. The learning rate fell from 0.004 to 0.0006. We used six times the base learning rate for the channel table.</p>
    <p>The selected model gives a weight of 1 to views, 4.6 to cart additions, 3.4 to purchases and 3.75 to inactivity. The second candidate used weights of 1, 5.1, 3.15 and 3.35 and dropped several cumulative counts. We chose between them using the validation dates.</p>"""
        + img("learning")
        + f"""<p>For observed actions, macro F1 accounted for 75% of the selection score and accuracy for 25%. The model from epoch {config["A_candidates"][config["A"]]["epoch"]} scored highest. For the simulation, we used action F1 (45%), accuracy (15%), channel F1 (10%) and average precision for any switch and online-to-store switches (15% each). Epoch {config["B_candidates"][config["B"]]["epoch"]} won.</p>
    <p>We trained a GRU [2] with the same inputs and budget as a control. The earlier models retain their original weights. We fitted class offsets and switch thresholds on validation data before evaluating all models on the same test events.</p>""",
    )
    add(
        "Observed next actions",
        comparison("A")
        + f"""<p>{observed} The paired 95% interval for the F1 change from the previous model is {interval("A_action")}. Against the matched GRU [2] it is {interval("A_action", config["A"][2:] + "_gru")}.</p>"""
        + img(config["A"])
        + f"""<p>Class F1 for views, carts, purchases and inactivity respectively was {", ".join(map(fmt, A["action"]["per_class"]))}. The adjusted rule adds validation offsets without changing probabilities. Its paired F1 difference against the previous model has interval {interval("A_decision")}. Against the matched GRU it is {interval("A_decision", config["A"][2:] + "_gru")}.</p>""",
    )
    add(
        "Where the forecasts went wrong",
        errors()
        + f"""<p>{tradeoff} Purchase F1 {movement(oldA["action"]["per_class"][2], A["action"]["per_class"][2])}. Inactivity F1 {movement(oldA["action"]["per_class"][3], A["action"]["per_class"][3])}.</p>
    <h2>How much history was available?</h2>"""
        + cohorts()
        + """<p>The first three rows group decisions by the history available at the time. The last three group the same decisions by their starting action. The first recorded event may belong to a returning customer whose earlier activity predates November.</p>
    <p>These are descriptive comparisons. A higher score in one group could reflect a different mix of actions. It cannot tell us that collecting more history would improve an individual forecast.</p>""",
    )
    add(
        "Simulated channel results",
        comparison("B")
        + f"""<p>{switching} Channel scores cover 487,375 active examples. The store column measures detection of a move to a store among 406,823 online starts.</p>"""
        + sw
        + f"""<p>Each transition has a separate validation F1 threshold. The revised model estimates a mean online-to-store probability of {O["probability"]:.2%} against a simulated fraction of {O["positive"] / O["n"]:.2%}. The 95% interval for its F1 change versus the previous model is {interval("B_online_store")}.</p>""",
    )
    add(
        "The cost of switch alerts",
        cut_table()
        + f"""<p>A switch has probability one minus the probability of staying on the current channel. Validation F1 favours a broad rule. The balanced rule instead maximises the average of sensitivity and specificity. The app uses this second rule for its flag while keeping probabilities visible.</p>"""
        + img("ranking")
        + f"""<p>The dashboard uses a balanced cutoff of {bal["threshold"]:.2f}. It flags {bal["predicted"]:,} cases, including {bal["predicted"] - round(bal["precision"] * bal["predicted"]):,} false alerts. At the previous model’s own balanced cutoff, precision was {prior["precision"]:.3f} and recall was {prior["recall"]:.3f}. The trade-off depends on the costs of missing a switch and issuing an unnecessary alert.</p>
    <p>Average precision (AP) compares ranking across thresholds. Orange lines mark the simulated positive fraction. {uncertainty}</p>""",
    )
    add(
        "Ablations and calibration",
        ablations()
        + f"""<p>{abtext} These changes describe this synthetic mechanism. Timing removal masks the explicit temporal fields. Remaining session and item statistics still encode activity patterns.</p>"""
        + cal
        + """<p>Separate temperatures minimise validation negative log likelihood [4]. ECE averages absolute confidence–accuracy gaps over ten equal-width bins weighted by count. Temperature scaling leaves the most likely class unchanged.</p>
    <p>Each confidence gate uses the lowest tested threshold between 0.55 and 0.95 in steps of 0.02 that accepts at least 100 validation cases with at least 60% accuracy. These gates control simulated recommendations separately from switch alerts.</p>
    <p>Intervals use 2,000 paired resamples of the 64 customer partitions. They condition on these dates and fitted weights. They omit variation from new seeds, new months and model selection.</p>""",
    )
    add(
        "Explaining a simulated store visit",
        """<p>Captum integrates gradients over 64 quadrature steps [3]. Embedding outputs, continuous features and state indicators move jointly from zero with the observation mask fixed. Current-event contributions include the new visit and item features.</p>"""
        + img("explanations")
        + f"""<p>Across 256 online histories the three largest mean absolute contributions were {", ".join(sorted(X["global_mean_abs"], key=X["global_mean_abs"].get, reverse=True)[:3])}. The choice of a zero reference and the correlation between inputs can affect this ranking.</p>
    <h2>A single app history</h2><p>We moved from five units and no pickup or discount to 20 units, pickup and an eligible 30% offer. All earlier events remained fixed. {case} These changes describe model sensitivity. They cannot establish the effect of a real promotion.</p>""",
    )
    add(
        "Application and next steps",
        """<article><img src="system.svg"><img src="database.svg"></article><p>Parquet holds the full analytical dataset. PostgreSQL serves a separate gallery of 768 pseudonymous test histories with eight visible events each. The gallery favours customers with longer histories. It cannot represent population performance. FastAPI loads the two context models for CPU inference and supplies a React dashboard.</p>
    <p>Future validation needs verified point-of-sale links, more months, separate site tests and repeated training seeds. The current experiment cannot establish the cost of contacting a customer or whether an offer changes behaviour. Use a prospective controlled trial before acting on a predicted switch.</p>
    <h2>References</h2><small>"""
        + refs
        + """</small>""",
    )
    Path("docs/report.html").write_text(common + "".join(pages) + "</html>")
    return common


common_css = reports()


def paper():
    top = f"<h1>{title}</h1><center>{team}<br><i>Department of CSE (AI &amp; ML), Mohan Babu University, Tirupati, India</i></center><br>"

    p1 = f"""<p><b><i>Abstract—</i>We use 67.5 million retail events to study whether past shopping patterns help predict the next event within seven days. {observed} {switching} The small switch difference is inconclusive and applies only to simulated channels.</b></p>
    <p><b><i>Index Terms—</i>Retail, self-attention, customer journeys, calibration.</b></p>
    <h2>I. Introduction</h2>
    <p>Online logs cannot distinguish a lost purchase from a sale completed in a physical store. We evaluate two questions separately. Can an attention model [1] predict the next observed action better than simple baselines or a gated recurrent unit [2]? In a simulated environment, can it rank channel changes while limiting false alerts?</p>
    <h2>II. Data and design</h2>
    <p>PySpark partitions the supplied November log by customer. We count 3,696,117 customers and 190,662 products. The file contains views, cart additions and purchases but no channel, stock or promotion fields. We retain potential duplicate clicks because event identity is uncertain. Source order resolves ties within a second.</p>
    <p>We score the first occurrence of each action per customer per UTC day. The label is the next event within seven days. Inactivity requires a complete seven-day window. We use all eligible examples. Customers may return across periods. No label crosses a split boundary.</p>
    <center>TABLE I<br>November 2019 cohorts</center>{splits}
    <p>We retain the chronological splits of the original benchmark. Their previous use limits independent confirmation. We keep test outcomes out of retraining, epoch selection, calibration and threshold setting. Recent item demand uses four complete six-hour blocks. Response rates exclude the current date and the last hour of each source date. Customer statistics end at the current click. No fitted item vocabulary uses later records.</p>
    <h2>III. Architecture and training</h2>
    <p>The model encodes at most eight events with two attention heads, width 24 and a 64-unit feed-forward layer. The final token joins 40 summaries. These include one-hour responses to similar actions on up to three earlier dates. The resulting shared representation feeds an action head and, for B, a mixture of 18 learned channel distributions conditioned on stock, pickup and eligible discounts.</p>
    <p>Experiment A uses observed actions. B simulates website, app and store activity. A random persistence draw retains an online channel with probability 0.52 or a store with probability 0.40. Otherwise store redraw probability is 0.03 + 0.28N + 0.17P + 0.23DE. The prior snapshot supplies nearby stock N, pickup P, normalised discount D and eligibility E. Remaining probability splits 54:46 between website and app. This process never inspects the target action.</p>
    <p>The selected model uses weighted action cross-entropy. Views, carts, purchases and inactivity carry weights of 1, 4.6, 3.4 and 3.75. B adds cross-entropy for channel and half the binary loss for switching. Both terms exclude inactive targets. We derive switching probability as one minus the probability of staying in the current channel.</p>
    <p>Two configurations each trained for four epochs with AdamW and batches of 4,096. For A, validation macro F1 and accuracy carry weights of 0.75 and 0.25. For B we weight these at 0.45 and 0.15, channel F1 at 0.10 and average precision for each of the two switch tasks at 0.15. We retain earlier baseline weights and retrain a matched GRU control using the new features and losses.</p>"""
    p2 = f"""<h2>IV. Observed actions</h2>
    <p>All methods use the same 595,747 test examples. Macro F1 averages the four class scores. We fit class offsets on validation data. With this rule the new model scores {A["action_policy"]["macro_f1"]:.4f}. Our primary comparison uses the highest-probability prediction.</p>
    <center>TABLE II<br>Observed actions</center>{comparison("A")}
    <p>{observed} Paired resampling of whole customer partitions gives a 95% interval of {interval("A_action")} for the F1 difference against the previous model. We draw 2,000 replicates from 64 partitions with the trained models and dates fixed. {tradeoff}</p>
    <h2>V. Simulated transitions</h2>
    <center>TABLE III<br>Channel macro F1, switch AP and online-to-store F1</center>{comparison("B")}
    <p>{switching} We score 487,375 active cases, including 406,823 online starts. At its validation F1 cutoff the revised model flags {S["alert_rate"]:.1%} of cases, with precision {S["precision"]:.4f} and recall {S["recall"]:.4f}. Maximising balanced accuracy flags {bal["alert_rate"]:.1%} with precision {bal["precision"]:.4f} and recall {bal["recall"]:.4f}. {uncertainty}</p>
    <h2>VI. Feature removal and reliability</h2>
    <center>TABLE IV<br>Retrained variants in B</center>{ablations()}
    <p>{abtext} The simulator induces these associations. Integrated Gradients [3] measures the contributions of embedding outputs and numeric inputs along a path from zero. In one app history, increasing stock and enabling pickup with an eligible discount moved store probability from {original["online_store"]:.1%} to {changed["online_store"]:.1%}. This compares model outputs under two inputs and cannot establish causality.</p>
    <p>We minimise validation log loss with separate temperatures [4]. Ten-bin expected calibration error for A changed from {A["action"]["before"]["ece"]:.4f} to {A["action"]["ece"]:.4f}. For B the scaled errors were {B["action"]["ece"]:.4f} on actions and {B["channel"]["ece"]:.4f} on channels.</p>
    <h2>VII. Scope and conclusion</h2>
    <p>The gap in action macro F1 against the matched GRU was only {A["action"]["macro_f1"] - R[config["A"] + "_gru"]["action"]["macro_f1"]:.4f}. This comparison uses a single seed. A retailer needs to weigh the cost of a missed switch against the cost of contacting someone unnecessarily. Generalisation to other dates and real store activity requires linked records, more months and repeated training seeds.</p>
    <h2>References</h2><small>{refs}</small>"""
    html = common_css + "".join(
        f'<section class="paper">{top if i == 1 else ""}<main>{p}</main><footer>Research draft for academic review <span>{i}</span></footer></section>'
        for i, p in enumerate([p1, p2], 1)
    )
    Path("docs/paper.html").write_text(html + "</html>")


paper()
