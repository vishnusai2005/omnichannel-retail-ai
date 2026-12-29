"""Put the retraining study immediately after the original cover."""

from common import read, Path

data = read("reports/refit.json")
lock = read("experiments/refit/lock.json")
nov, mid, dec = data.values()


def score(d, k="Transformer"):
    return d["models"][k]


def pct(x):
    return f"{x:.2%}"


def points(x):
    return f"{100 * x:+.2f}"


def table(cols, rows):
    return (
        "<table><thead><tr>"
        + "".join(f"<th>{c}</th>" for c in cols)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows
        )
        + "</tbody></table>"
    )


def page(n, title, body):
    return f'<section class="update"><header>MOHAN BABU UNIVERSITY &nbsp; / &nbsp; ACTION PREDICTION &nbsp; / &nbsp; RETRAINING STUDY</header><h1>{title}</h1>{body}<footer>Retail customer journey prediction &nbsp; / &nbsp; Research update <span>R{n} &nbsp; / &nbsp; R3</span></footer></section>'


def pair(d, k):
    m = score(d, k)
    return [pct(m["accuracy"]), pct(m["macro"])]


def changes(d):
    m = score(d)
    a = score(d, "A-v6")
    return [points(m[k] - a[k]) for k in ["accuracy", "macro"]]


rows = []
for t, d in data.items():
    for k, label in [
        ("A-v6", "Report standard"),
        ("Joint", "Earlier joint rule"),
        ("Transformer", "Retrained"),
    ]:
        m = score(d, k)
        rows.append(
            [t, label, *pair(d, k), pct(m["cart"]), f"{m['classes'][1]['fp']:,}"]
        )
assert not any(m["met"] for d in data.values() for m in d["models"].values())
v = score(mid)
cart = v["classes"][1]
a = score(mid, "A-v6")["classes"][1]
assert all(min(float(i) for i in changes(d)) > 0 for d in data.values())
p1 = page(
    1,
    "How much did retraining help?",
    f"""
<p>We asked whether the Transformer could reach 90% accuracy and 90% macro F1 on the same set of next-action forecasts. <b>No model reached both targets.</b> The retrained Transformer improved both measures over the standard model in the original study across all three periods.</p>
<div class="focus"><b>December 13–14, 2019 &nbsp; · &nbsp; First evaluation of this window</b>
<article><div>{pct(v["accuracy"])}<small>Accuracy</small></div><div>{pct(v["macro"])}<small>Macro F1</small></div><div>{mid["n"]:,}<small>Decisions</small></div></article></div>
<p>We counted every eligible decision. A correct forecast identifies the next view, cart addition or purchase within seven days, or the absence of further activity. Macro F1 gives each of those four outcomes equal weight.</p>
{table(["Window", "Transformer rule", "Accuracy", "Macro F1", "Cart F1", "False cart alerts"], rows)}
<small>The two windows on the 22nd and 23rd are repeated benchmarks. November contains {nov["n"]:,} decisions and December contains {dec["n"]:,}. The earlier joint rule changes class scores on the original model. Retrained uses new weights and a separate score adjustment.</small>
<h2>Which model should a retailer use?</h2>
<p>The earlier joint rule got slightly more decisions right. The retrained model gave better macro F1 in each period. For cart review, track how many alerts lead to an actual addition before deciding whether to contact shoppers.</p>
<small>Pages R1–R3 cover the new experiment. The original study resumes on its numbered page 02. Its individual explanations and simulated channel results still refer to the earlier models.</small>""",
)
ci = []
for t, d in data.items():
    x = changes(d)

    def interval(k):
        lo, hi = d["intervals"]["A-v6"][k]
        return points(lo) + " to " + points(hi)

    ci.append([t, x[0], interval("accuracy"), x[1], interval("macro")])
names = [
    ("A-majority", "Always View"),
    ("A-v6", "Report standard"),
    ("cart_rule", "Report cart review"),
    ("Joint", "Earlier joint rule"),
    ("GRU raw", "GRU · raw"),
    ("GRU", "GRU · adjusted"),
    ("Transformer raw", "Transformer · raw"),
    ("Transformer", "Transformer · adjusted"),
]
p2 = page(
    2,
    "Testing on later decisions",
    f"""
<p>The share of decisions starting with a cart addition rose from about 4% on November 1–5 to 11% on November 13 and 17% on November 14. We included the later examples and trained the same Transformer and a matched GRU from scratch.</p>
<h2>How we separated fitting from scoring</h2>
<p>We trained on {sum(lock["train"]):,} decisions from 48 customer groups on November 1–5 and 13–14. We reserved the other 16 groups on November 13–14 for calibration ({sum(lock["calibration"]):,} decisions). This split separated shoppers within the same period. All development outcomes closed before November 22.</p>
<p>Each network trained for five passes. At each pass we adjusted scores separately after views, carts and purchases. We kept the pass with the highest sum of calibration accuracy and macro F1. We froze both models before evaluation. No December outcomes entered fitting or selection.</p>
{table(["Decision rule", "Nov 22–23", "Dec 13–14", "Dec 22–23"], [[label, *[" / ".join(pair(d, k)) for d in data.values()]] for k, label in names])}
<small>Each cell shows accuracy / macro F1. Raw uses the largest model score. The adjusted Transformer is the primary result. Always predicting View misses every cart, purchase and inactivity outcome.</small>
<h2>Change from the report standard in percentage points</h2>
{table(["Window", "Accuracy", "95% interval", "Macro F1", "95% interval"], ci)}
<small>We resampled 64 groups of shoppers 2,000 times, keeping predictions paired. These intervals describe sampling variation within each period. They do not measure future drift. Training data and fitting choices both changed, so we cannot attribute the gains to architecture alone.</small>
<p style="margin-top:4mm">The adjusted GRU was slightly more accurate in each period. The adjusted Transformer had slightly higher macro F1. The CSV includes all original baselines. We added the remaining baseline scores for December 13–14 after the main comparison.</p>""",
)
mat = v["matrix"]
classes = v["classes"]
p3 = page(
    3,
    "Why cart predictions remain difficult",
    f"""
<p>On December 13–14, the retrained Transformer correctly flagged {cart["tp"]:,} of {cart["support"]:,} cart additions. Its cart F1 rose from {pct(a["f1"])} to {pct(cart["f1"])}. The main improvement came from avoiding {a["fp"] - cart["fp"]:,} false alerts. The model also caught {a["tp"] - cart["tp"]:,} fewer true additions.</p>
{table(["Outcome", "Recorded", "Precision", "Recall", "F1", "False alerts", "Missed"], [[r["label"], f"{r['support']:,}", pct(r["precision"]), pct(r["recall"]), pct(r["f1"]), f"{r['fp']:,}", f"{r['fn']:,}"] for r in classes])}
<h2>What happened after each prediction?</h2>
{table(["Actual ↓ / Predicted →", "View", "Cart", "Purchase", "Inactive"], [[r["label"], *[f"{n:,}" for n in row]] for r, row in zip(classes, mat)])}
<p>Of the {cart["fp"]:,} false cart alerts, {mat[0][1]:,} were followed by a view, {mat[2][1]:,} by a purchase and {mat[3][1]:,} by seven days without activity. In the other direction, the model predicted a view for {mat[1][0]:,} actual cart additions.</p>
<h2>What would 90% require?</h2>
<p>At the current cart F1 of {pct(cart["f1"])}, even perfect scores on all three other classes would give only {pct((3 + cart["f1"]) / 4)} macro F1. This calculation holds cart performance fixed. A future model would need at least 60% cart F1 even if it got perfect F1 on every other class.</p>
<h2>How to use these results</h2>
<p>About {round(cart["precision"] * 100)} in 100 cart alerts were correct in this window. Use the forecasts to estimate the size of a review queue. Test any outreach in a small controlled pilot and measure incremental purchases, contact costs and opt-outs before expanding it.</p>
<small>These results concern recorded website activity. Store visits, inventory and channel changes are simulated in the original study. The new experiment makes no claim about real channel switching or the effect of an offer.</small>""",
)
old = Path("docs/report.html").read_text()
css = """.update{font-size:11pt;line-height:1.4}.update h1{font-size:24pt}.update h2{margin-top:5mm}.update table{font-size:9.7pt;margin:3mm 0 4mm}.update td,.update th{padding:1.55mm 1mm}.update small{font:9.6pt/1.36 Arial}.focus{padding:4mm 5mm;background:#e9f5f2;color:#105c56;margin:5mm 0}.focus article{justify-content:space-between;margin-top:3mm;font:bold 23pt Georgia}.focus small{margin-top:1mm}.update tbody tr:has(td:nth-child(6)):nth-child(3n){background:#f1f7f6}.update td:nth-child(2){white-space:nowrap}"""
old = old.replace("</style>", css + "</style>", 1).replace(
    "Final-year B.Tech project report",
    "Final-year B.Tech project report · Retraining update",
    1,
)
Path("docs/updated.html").write_text(
    old.replace("</section>", "</section>" + p1 + p2 + p3, 1)
)
