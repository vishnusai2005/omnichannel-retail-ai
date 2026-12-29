"""Generate the local interactive presentation and printable research documents from the run."""

from common import *
import shutil

R = {r["name"]: r for r in read("reports/metrics.json")}
A = R["A-full"]
B = R["B-full"]
s = read("reports/audit.json")
X = read("reports/explanation.json")
aux = read("reports/auxiliary.json")
ci = read("reports/intervals.json")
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
    for k, n in names.items():
        m = R[exp + "-" + k]
        a = m["action"]
        if exp == "A":
            rows.append([n, fmt(a["macro_f1"]), fmt(a["accuracy"]), fmt(a["balanced"])])
        else:
            rows.append(
                [
                    n,
                    fmt(m["channel"]["macro_f1"]),
                    fmt(m["switch"]["all"]["f1"]),
                    fmt(m["switch"]["online_store"]["f1"]),
                ]
            )
    return table(
        ["Method", "Macro F1", "Accuracy", "Balanced acc."]
        if exp == "A"
        else ["Method", "Channel F1", "Switch F1", "To store F1"],
        rows,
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


def ablations():
    return table(
        ["B variant", "Action F1", "Channel F1", "To store F1"],
        [
            [
                label,
                fmt(m["action"]["macro_f1"]),
                fmt(m["channel"]["macro_f1"]),
                fmt(m["switch"]["online_store"]["f1"]),
            ]
            for label, m in [("Full", B)]
            + [
                ("No " + k[5:].replace("_", " "), r)
                for k, r in R.items()
                if k.startswith("B-no")
            ]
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
            "We assign website, app and store events through a stochastic process. Stock and offers affect that process by design.",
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
        "How the model uses customer history",
        pair(
            "Eight recent events",
            "A 24-dimensional encoder combines item and action embeddings with timing and customer activity. Two attention heads process the visible history.",
            "Two prediction tasks",
            "Both experiments predict actions. The simulated model also estimates the next channel, conditional on another interaction.",
        ),
        "We estimate switching as one minus the probability of staying on the current channel.",
        "Model specification and training logs",
        "Show the masking rule for inactivity. Longer histories still contribute through running aggregates.",
    )
    add(
        "The GRU leads on observed action macro F1",
        comparison("A"),
        "Context adds 0.0914 macro F1 over event order alone. The majority rule scores highest on accuracy because views dominate.",
        "Experiment A, November 22–23, 2019. The test cohort contains 595,747 predictions.",
        "The Markov rule predicts a view after every current action. Point out its low balanced accuracy.",
    )
    add(
        "Markov leads on simulated channel macro F1",
        comparison("B"),
        "The context model detects online-to-store switches better than Markov, even though Markov predicts the next channel more accurately.",
        "Experiment B. Channel scoring covers 487,375 active cases, including 406,823 online starts.",
        "Switch F1 uses validation thresholds. To store means an online start and a store destination.",
    )
    add(
        "Most general switch alerts are false positives",
        sw,
        "The F1 threshold flags 487,295 of 487,375 cases. A higher cutoff of 0.50 raises precision to 0.5300 and lowers recall to 0.1390.",
        "Experiment B, simulated channels. Each row uses its own validation threshold.",
        "These alerts would have little value for targeted outreach. Do not interpret a switch as a purchase.",
    )
    add(
        "Inventory helps identify simulated store visits",
        ablations(),
        "Removing inventory cuts online-to-store F1 by 0.1513. Channel history makes the largest contribution to next-channel macro F1.",
        "Experiment B, one training seed per variant",
        "Explain why the inventory effect reflects the simulator. Timing matters most for the action head among the five removals.",
    )
    add(
        "Calibration helps only the observed action task",
        cal,
        "Lower expected calibration error (ECE) indicates closer agreement between confidence and accuracy. Both simulated-model heads have higher test ECE after scaling.",
        "Validation temperatures and ten-bin test calibration",
        "Training and validation cover different days. Compare the activity peak in mid-November with the test period.",
    )
    add(
        "A simulated pickup scenario",
        pair(
            "Original conditions",
            "An app customer sees five units in stock, no pickup and no discount. The model assigns a 6.0% probability to a store visit.",
            "Modified conditions",
            "With 20 units, pickup and an eligible 30% offer, the store estimate rises to 29.5%. The app remains the most likely next channel.",
        ),
        "The customer history stays fixed. The 23.5 percentage point change describes the model’s response and cannot establish a causal effect.",
        "Experiment B, local scenario in the explanation report",
        "Open the what-if lab and vary only one input at a time. Explain the difference between a probability change and a class change.",
    )
    add(
        "What a retailer would need to validate",
        pair(
            "Linked transactions",
            "Collect consented website, app and point-of-sale records with stock and offer snapshots as they existed at prediction time.",
            "A longer evaluation",
            "Repeat the test across months and locations. Measure the cost of false alerts and test any outreach policy in a controlled trial.",
        ),
        "The observed results support using customer context over event order alone. Real store switching remains an open question.",
        "Study limitations and proposed follow-up",
        "Close by comparing the GRU with the Transformer and asking which metric best matches the intended decision.",
    )
    html = (
        """<!doctype html><html lang="en"><meta charset="utf-8"><title>Retail journeys · Project defence</title><style>
    *{box-sizing:border-box}body{margin:0;background:#0b292f;display:grid;height:100vh;place-items:center;font-family:Arial,sans-serif}section{position:relative;display:none;background:#fffefa;color:#133139;width:min(100vw,177.77vh);aspect-ratio:16/9;padding:4% 5%;font-size:min(2.05vw,3.64vh);line-height:1.32}
    section.show{display:block}h1{margin:0 0 3%;font-size:1.72em;letter-spacing:-.035em;line-height:1.1}section:first-child{background:#10373b;color:white}section:first-child h1{margin:5% 0;width:92%;font-size:2.55em}section:first-child p{color:#ade9d7}section:first-child footer{color:#cff8f1}p{color:#126457;font-size:.94em;margin:3% 0}article{display:flex;gap:7%;padding:2% 0}article div{flex:1}h2{font-size:1.07em}footer{position:absolute;bottom:5%;font-size:.57em;color:#53696e}aside{display:none}aside.open{display:block;background:#102e33;color:white;position:absolute;bottom:12%;padding:2%;width:87%;font-size:.85em}
    table{width:100%;border-collapse:collapse;font-size:.82em}td,th{border-bottom:1px solid #cfdbd8;text-align:right;padding:.36em}td:first-child,th:first-child{text-align:left}th{color:#106759}tr:last-child td{font-weight:bold}nav{position:fixed;bottom:1%;right:1%;background:#10373b;padding:5px;color:white;font-size:14px}button{cursor:pointer;border:0;background:none;color:white;padding:5px 10px}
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
    .paper{font:10.5pt/1.24 'Times New Roman';color:#111;padding:16mm}.paper h1{font:21pt/1.1 'Times New Roman';text-align:center;margin-top:0;letter-spacing:0}.paper h2{font:small-caps 12pt 'Times New Roman';color:black;text-align:center;margin:3.5mm 0 2mm}.paper table{font:8.4pt 'Times New Roman';margin:2mm 0 3mm}.paper th,.paper td{padding:1.1mm .6mm;color:black;background:white}.paper p{text-align:justify;margin:0 0 2mm}.paper main{columns:2;column-gap:6mm}.paper main>*{break-inside:avoid}.paper small{font:9pt 'Times New Roman';color:#111}.paper footer{font:9pt 'Times New Roman'}</style>"""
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
        "Research question and findings",
        """<p>Can retail history improve the prediction of a customer’s next action over a model that sees only action order? A related question is whether stock and offers might help identify a move from an online channel to a store.</p>
    <h2>Why separate the questions?</h2><p>A customer might place an item in an online cart and buy it in a shop. An online log alone cannot tell that story. The November file contains event actions and product attributes but no source channel, inventory snapshots or offer eligibility. Experiment A evaluates observed actions. Experiment B tests a simulated mechanism for assigning channels.</p>
    <h2>Observed result</h2><p>Across 595,747 test decisions, the context Transformer raised macro F1 from 0.3787 for event order alone to 0.4701. A gated recurrent unit (GRU) scored 0.4750. A rule that always predicts a view scored 73.58% accuracy but missed every other action class.</p>
    <h2>Simulated result</h2><p>The Markov chain led on channel macro F1 at 0.6588, ahead of 0.6480 for the context model. The context model performed better at identifying online-to-store transitions, with F1 of 0.3610 versus 0.1957. The general switch rule produced too many false alarms for targeted outreach.</p>
    <h2>Scope of the evidence</h2><p>The results describe nine decision days within one month. They cannot establish store behaviour or the causal effect of a discount. A real deployment would require linked, consented transaction records and prospective evaluation.</p>""",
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
    <p>The encoder [1] reads eight right-aligned events. Embeddings for actions, hashed product and category IDs, brands and optional channel combine with learned positions and a numerical projection. The latter includes log time gaps, session duration, periodic hour and behavioural aggregates. Two attention heads share one width-24 block with a 48-unit GELU feed-forward layer, residuals and layer normalization.</p>
    <p>The final token joins current numerical context before prediction. A uses four action logits. B adds three channel logits with no channel loss for inactivity. Switching probability equals one minus the probability of the current channel given another interaction.</p>""",
    )
    add(
        "Training and validation",
        """<p>The M2 laptop has 8 GB of unified memory. We stream batches of 4,096 from 64 shards and store feature arrays in half precision. Training uses float32 on Metal. A class weight of (largest training count / class count)<sup>0.40</sup> moderates action imbalance. B adds unweighted channel cross-entropy.</p>
    <p>Optuna compared 0.003 and 0.007 on the full B training cohort for one epoch. The mean validation macro F1 across heads was 0.5202 and 0.5252 respectively. We used 0.007 for sequence models, 0.025 for logistic regression and halved rates at epoch two. AdamW uses weight decay 0.003, dropout 0.10 and gradient norm clipping at 1.0.</p>"""
        + img("learning")
        + """<p>We retain the strongest validation macro F1 across two epochs, averaging heads for B. Validation loss rises in the second epoch despite some improvements in F1. The short schedule limits conclusions about convergence. The shared hyperparameter choice favours a low compute budget over separate searches for every baseline.</p>
    <p>The run took 170.5 seconds of training and 66.4 seconds of epoch validation across 27 passes, including the additional trial. The two context checkpoints contain 142,684 and 142,759 parameters. Single-example CPU forward passes exclude database and network time.</p>""",
    )
    add(
        "Observed next actions",
        comparison("A")
        + """<p>The GRU [2] performed best on macro F1 and log loss among the six A methods. The context Transformer gained 0.0914 macro F1 over event order alone and fell 0.0049 below the GRU. Both majority and Markov choose a view in every row, even though Markov assigns different probabilities to the other outcomes.</p>"""
        + img("A-full")
        + """<p>The context model’s class F1 values were 0.8070 for views, 0.2095 for cart additions, 0.5085 for purchases and 0.3553 for inactivity. It correctly identified 14,895 purchases but also called 18,118 views purchases. This distinction matters when outreach has a cost.</p><small>Paired 95% percentile intervals from 2,000 resamples of the 64 customer buckets put the macro F1 difference versus order at [0.0892, 0.0936] and versus GRU at [−0.0062, −0.0037]. They condition on fitted models and the dates observed.</small>""",
    )
    add(
        "Simulated channel results",
        comparison("B")
        + """<p>Channel macro F1 covers the 487,375 active test decisions. The last column evaluates moves to a store among 406,823 online starts. The event-order model has no channel input, so its task is harder than that of the channel Markov baseline. Simulated persistence gives the current channel predictive power.</p>"""
        + sw
        + """<p>A validation F1 search chose 0.17 for general switching. This flags 487,295 cases, just 80 fewer than predicting a switch for everyone. With a 0.50 cutoff, precision rises to 0.5300 while recall falls to 0.1390. For online-to-store detection, the model estimates a mean probability of 9.24% against a simulated rate of 10.85%.</p>
    <p>As a follow-up, we fitted an auxiliary logistic head to frozen B representations. Its test F1 was 0.4767 and average precision 0.3890 versus 0.4766 and 0.4000 for derived probabilities. The demonstration keeps the derived probabilities.</p>""",
    )
    add(
        "Ablations and confidence",
        ablations()
        + """<p>Removing channel history produces the largest reduction in channel macro F1, 0.3748. Removing time information produces the largest action reduction, 0.0461. Removing inventory improves channel macro F1 by 0.0091 but reduces online-to-store F1 by 0.1513. Omitting promotions produces little change. Simulated effects depend on the chosen transition rule.</p>"""
        + cal
        + """<p>We fit one positive temperature per head by minimising validation negative log likelihood [4]. Expected calibration error (ECE) averages the absolute accuracy–confidence difference across ten equal-width bins, weighted by support. Temperature scaling improves A and slightly worsens both B heads on test ECE. It preserves the predicted class.</p>
    <p>For each head the first tested threshold from 0.55 to 0.95 in 0.02 steps with at least 100 accepted decisions and 60% validation accuracy becomes the confidence gate. The context heads all select 0.55. The app withholds recommendations when either head misses the gate or inactivity leads. These thresholds do not guarantee a successful intervention.</p>""",
    )
    add(
        "Explaining a simulated store visit",
        """<p>Captum integrates the gradient of the calibrated probability over 48 quadrature steps [3]. We interpolate embedding-layer outputs jointly with continuous inputs from zero while holding the padding pattern constant. This avoids differentiating arbitrary integer category IDs.</p>"""
        + img("explanations")
        + """<p>We summarised 256 online test histories, four per bucket. Channel, pickup and nearby availability had the largest mean absolute contributions. The zero vector is an artificial reference. Attributions depend on that choice and correlated features may share credit.</p>
    <h2>What happens when the same history receives an offer?</h2><p>In one app history, five units were available one kilometre away without pickup or a discount. The model estimated a 6.0% store probability. Changing the last snapshot to 20 units, pickup and an eligible 30% discount raised the estimate to 29.5%. The app remained the leading channel. This difference measures model sensitivity, not the causal effect of stocking a product.</p>
    <p>When the confidence gate passes, the rules check simulated stock, nearby access and eligibility. Alternative outlets belong only to the demonstration. No offer is sent.</p>""",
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
    p1 = (
        """<p><b><i>Abstract—</i>We evaluate customer action prediction from 67.5 million November 2019 retail events. We separate observed actions from a simulated channel experiment because the records contain no channel field. On 595,747 chronological test decisions a lightweight Transformer achieves 0.4701 macro F1 for actions, compared with 0.3787 for event order alone and 0.4750 for a GRU. On simulated channels a Markov chain leads with 0.6588 macro F1. Inventory helps identify simulated online-to-store transitions but its benefit does not extend to overall channel macro F1. These findings support an action prediction comparison and a simulation study. They do not validate physical store behaviour.</b></p>
    <p><b><i>Index Terms—</i>Retail analytics, Transformers, multitask learning, calibration, simulation.</b></p>
    <h2>I. Introduction</h2>
    <p>An online cart can appear abandoned when its owner purchases elsewhere. A retail clickstream can establish the next event it captures but cannot resolve transactions outside its coverage. We ask whether elapsed time, prior activity and product attributes improve prediction over action order. Separately we ask how a shared encoder performs when a known simulator supplies the missing channel context.</p>
    <p>Our architecture adapts self-attention [1] to short customer prefixes and compares it with a gated recurrent model [2]. We use Integrated Gradients [3] to inspect individual model outputs and temperature scaling [4] to study calibration across periods.</p>
    <h2>II. Data and temporal design</h2>
    <p>PySpark partitions the supplied November log by customer. The resulting 3,696,117 customers generate 63,556,110 views, 3,028,930 cart additions and 916,939 purchases. We retain 100,519 potential duplicate records because event identity is uncertain. Source order breaks within-second ties. We restart sessions after a session identifier change or an interval longer than 30 minutes.</p>
    <p>The prediction unit is the first event of each observed type for a customer on a UTC date. All later clicks remain possible outcomes. This policy limits repeated alerts during browsing bursts. We label the next event within seven days, assigning inactivity after a complete event-free horizon. Fixed follow-up periods avoid using outcomes from the subsequent evaluation cohort.</p>
    <center>TABLE I<br>November 2019 decision cohorts</center>"""
        + splits
        + """
    <p>Earlier events may inform later histories. We do not use customer identifiers as features. We compute counts, spending, conversion, session duration and item affinities only through the current event. Hashing and fixed log transforms require no future vocabulary or scale estimation.</p>
    <h2>III. Models and simulation</h2>
    <p>The context model encodes up to eight events with two attention heads, width 24 and a single residual block. A numerical projection and learned positions complement categorical embeddings. We concatenate the final encoded event with current numerical context and apply a GELU projection and layer normalization. Experiment A predicts four action classes. Experiment B adds a channel head whose loss excludes inactivity.</p>
    <p>The simulated website, app and store start probabilities are 0.55, 0.39 and 0.06. We first retain the current channel with probability 0.52 online or 0.40 in store. Otherwise the conditional probability of drawing a store is 0.03 + 0.28N + 0.17P + 0.23DE. The previous snapshot supplies nearby stock N, pickup P, discount fraction D normalised by 30% and eligibility E. Website and app split remaining probability 54:46. We generate all synthetic inputs before reading the next label.</p>
    <p>We minimise weighted action cross-entropy plus channel cross-entropy where applicable. The action weights scale with inverse training frequency to the power 0.40. We use AdamW for two epochs and retain the best validation macro F1, averaging across heads for B. A two-rate validation search for B selected 0.007. The learning rate halves after one epoch. The batch size is 4,096.</p>"""
    )
    p2 = (
        """<h2>IV. Evaluation and results</h2>
    <p>Each baseline uses the same test decisions as the full model. The majority and Markov predictors use training frequencies, with current state conditioning for Markov. Logistic regression sees current numeric features and state. The order-only Transformer receives action identities and positions. We report the unweighted mean of class F1 scores.</p>
    <center>TABLE II<br>Observed actions, 595,747 decisions</center>"""
        + comparison("A")
        + """
    <p>The full model exceeds event order alone by 0.0914 but trails the GRU by 0.0049. Paired resampling of 64 whole customer partitions with 2,000 bootstrap draws gives respective 95% percentile intervals of [0.0892, 0.0936] and [−0.0062, −0.0037]. These intervals condition on one month and one training seed. Both simple baselines predict views exclusively, explaining their high accuracy and low balanced accuracy.</p>
    <center>TABLE III<br>Simulated channel macro F1 and binary switch F1</center>"""
        + comparison("B")
        + """
    <p>For 487,375 active examples we derive switch probability as one minus the current channel’s predicted probability. The validation F1 cutoff of 0.17 gives precision 0.3128 and recall 0.9999. It flags nearly every case. A follow-up logistic head on the frozen representation changes F1 by only 0.0001. Among 406,823 online starts, a separate 0.13 store cutoff yields precision 0.2441 and recall 0.6930. This narrower task benefits from the simulator’s inventory dependence.</p>
    <h2>V. Feature removal and calibration</h2>
    <center>TABLE IV<br>Feature ablations in experiment B</center>"""
        + ablations()
        + """
    <p>Omitting channel history lowers channel macro F1 by 0.3748. Omitting inventory increases it by 0.0091 while reducing online-to-store F1 by 0.1513. The apparent contradiction reflects the difference between selecting a leading class and ranking a particular transition. Removing time features lowers action F1 by 0.0461.</p>
    <p>Separate temperatures minimise validation negative log likelihood. Ten-bin expected calibration error for A falls from 0.0506 to 0.0231. B action error rises from 0.0284 to 0.0392 and B channel error changes from 0.0143 to 0.0144. Validation scaling cannot guarantee calibration under temporal shift.</p>
    <p>We integrate gradients over embedding activations and continuous inputs from a zero reference. Among 256 online histories, channel and pickup contribute most by mean absolute attribution. In a fixed history, increasing inventory and enabling pickup with an eligible discount moves the store probability from 6.0% to 29.5%. The change describes model sensitivity under simulated conditions.</p>
    <h2>VI. Limitations and conclusion</h2>
    <p>Action context improves on order alone. A recurrent baseline remains competitive and a Markov chain leads on simulated channels. The single month limits follow-up, and decisions on repeated customers are dependent. The simulator encodes the direction of inventory effects. Real-world claims require linked point-of-sale histories, stock snapshots and evaluation on future periods. A controlled experiment would be necessary to estimate promotional effects.</p>
    <h2>References</h2><small>"""
        + refs
        + "</small>"
    )
    html = common_css + "".join(
        f'<section class="paper">{top if i == 1 else ""}<main>{p}</main><footer>Research draft for academic review <span>{i}</span></footer></section>'
        for i, p in enumerate([p1, p2], 1)
    )
    Path("docs/paper.html").write_text(html + "</html>")


paper()
