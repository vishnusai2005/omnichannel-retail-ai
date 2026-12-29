"""Tables for the forward evaluation, shared by the report, slides and paper."""

from common import read

study = read("reports/transfer.json")
cases = read("reports/cases.json")
N, D = study["November"], study["December"]
base = "A-v6"
rule = "cart_rule"
src = study["source"]
month_text = f"""The frozen cart rule raised cart F1 from {N["models"][base]["cart"]:.4f} to {N["models"][rule]["cart"]:.4f} in November and from {D["models"][base]["cart"]:.4f} to {D["models"][rule]["cart"]:.4f} in December. Overall accuracy fell in both windows."""
protocol = f"""We used November 13–14 to fit three logistic curves, one for each starting action. Each curve rescales the cart logit minus the log of the sum of the other exponentiated logits. A score of {study["rule"]["cutoff"]:.1%} or higher selects Cart. Below it, we take the highest of the remaining three scores. The Transformer weights stay fixed."""


def scoreboard(table):
    rows = []
    for name, m in [("Nov", N), ("Dec", D)]:
        for title, key in [("Standard", base), ("Review", rule)]:
            v = m["models"][key]
            c = v["classes"][1]
            rows.append(
                [
                    name + " · " + title,
                    f"{v['accuracy']:.2%}",
                    f"{v['macro']:.4f}",
                    f"{c['precision']:.2%}",
                    f"{c['recall']:.2%}",
                    f"{c['f1']:.4f}",
                    f"{c['fp']:,}",
                ]
            )
    return table(
        [
            "Rule",
            "Accuracy",
            "Macro F1",
            "Precision",
            "Recall",
            "Cart F1",
            "False alerts",
        ],
        rows,
    )


def starts(table, compact=False):
    rows = []
    for label, m in [("Nov", N), ("Dec", D)]:
        for key in ["View", "Cart", "Purchase"]:
            if compact and key == "Purchase":
                continue
            v = m["by_start_or_day"][key]
            a, b = [v[k]["classes"][1] for k in ["raw", "rule"]]
            rows.append(
                [
                    label + " · " + key,
                    f"{a['support']:,}",
                    f"{a['tp']:,}",
                    f"{b['tp']:,}",
                    f"{a['fp']:,}",
                    f"{b['fp']:,}",
                ]
            )
    return table(
        ["Start", "Actual carts", "Usual hits", "Review hits", "Usual FP", "Review FP"],
        rows,
    )


def classes(table):
    rows = []
    for label, m in [("Nov", N), ("Dec", D)]:
        for a, b in zip(m["models"][base]["classes"], m["models"][rule]["classes"]):
            rows.append(
                [
                    label + " · " + a["label"],
                    f"{a['support']:,}",
                    f"{a['f1']:.4f}",
                    f"{b['f1']:.4f}",
                    f"{b['precision']:.1%}",
                    f"{b['recall']:.1%}",
                    f"{b['fp']:,}",
                    f"{b['fn']:,}",
                ]
            )
    return table(
        [
            "Outcome",
            "Cases",
            "Base F1",
            "New F1",
            "Precision",
            "Recall",
            "FP",
            "Misses",
        ],
        rows,
    )


def comparisons(table):
    labels = [
        "Majority",
        "Markov chain",
        "Logistic regression",
        "Original GRU",
        "Event order only",
        "Original Transformer",
        "Transformer v3",
        "GRU v3",
        "Transformer v4",
        "GRU v4",
        "Matched GRU",
        "Transformer v6",
        "v6 with cart review",
    ]
    rows = []
    for name, key in zip(labels, N["models"], strict=True):
        a, b = N["models"][key], D["models"][key]
        rows.append(
            [
                name,
                f"{a['cart']:.4f}",
                f"{b['cart']:.4f}",
                f"{a['macro']:.4f}",
                f"{b['macro']:.4f}",
                f"{a['accuracy']:.2%}",
                f"{b['accuracy']:.2%}",
            ]
        )
    return table(
        ["Model", "Nov cart", "Dec cart", "Nov F1", "Dec F1", "Nov acc.", "Dec acc."],
        rows,
    )


def examples(table):
    return table(
        ["Case", "Top action", "Cart score", "Main contribution", "Recorded next"],
        [
            [
                v["type"],
                f"{v['label']} · {v['top']:.1%}",
                f"{v['review']['score']:.2%}",
                f"{v['drivers'][0]['name']} {v['drivers'][0]['contribution'] * 100:+.2f} pp",
                v["actual"],
            ]
            for v in cases
        ],
    )


def band_table(table):
    return table(
        [
            "Cart score",
            "Nov cases",
            "Nov actual",
            "Dec cases",
            "Dec mean",
            "Dec actual",
        ],
        [
            [
                f"{a['lo']:.1%}–{a['hi']:.1%}",
                f"{a['n']:,}",
                f"{a['rate']:.1%}",
                f"{b['n']:,}",
                f"{b['mean']:.1%}",
                f"{b['rate']:.1%}",
            ]
            for a, b in zip(N["cart_bands"], D["cart_bands"])
        ],
    )


def pages(add, table):
    add(
        "Will the model work a month later?",
        f"""<p>We replayed {src["raw"]:,} December events from the same public retail dataset [5]. All passed the input checks. We scored {D["n"]:,} decisions on December 22–23 and followed each for seven days. The model saw only the events available at the time. We froze all twelve November models and the cart rule before scoring December.</p>
    {comparisons(table)}
    <small>Cart columns give cart F1. F1 columns average all four classes. Only the last row uses the separate cart rule. Every other row takes the most likely action.</small>
    <h2>What changed between months?</h2><p>Cart additions accounted for {N["models"][base]["classes"][1]["support"] / N["n"]:.2%} of November outcomes and {D["models"][base]["classes"][1]["support"] / D["n"]:.2%} in December. The standard Transformer lost accuracy and gained macro F1. The matched GRU still led it on December macro F1. Only the Transformer received the extra cart rule, so the last row cannot establish an architecture advantage.</p>
    <p>Both histories start on the first of the month. Shoppers may appear in both, and the weekdays differ. The exercise tests later decisions on the same platform. It cannot establish performance across retailers, seasons or real channels.</p>""",
    )
    add(
        "Finding more cart additions",
        f"""<p>{protocol}</p>
    <p>We tried thresholds from 0.5% to 99.5% in half-point steps. We maximised cart F1 among rules that preserved validation accuracy and macro F1. Validation cart F1 rose from 0.2042 to 0.2529. Accuracy stayed near 74.68% on validation. Neither evaluation period entered the search.</p>
    {scoreboard(table)}<small>Precision, recall and false alerts refer to Cart. Standard uses the top action. Review replaces only the decision about Cart. The earlier four-class offset rule remains a separate benchmark.</small>
    <h2>How much of the gain could be sampling variation?</h2>
    <p>For November, the paired 95% interval for the change in cart F1 was [{N["interval"]["cart"][0]:+.4f}, {N["interval"]["cart"][1]:+.4f}]. In December it was [{D["interval"]["cart"][0]:+.4f}, {D["interval"]["cart"][1]:+.4f}]. We resampled 64 customer groups 2,000 times in each month. These ranges describe the fixed models and dates.</p>
    <p>November macro F1 changed by less than 0.001 and its interval includes zero. December macro F1 rose by 0.0087, with an interval of [{D["interval"]["macro"][0]:+.4f}, {D["interval"]["macro"][1]:+.4f}]. The validation accuracy constraint did not carry over. Accuracy fell by 1.65 percentage points in November and 0.62 points in December.</p>
    <h2>Does the score rank shoppers better?</h2><p>Cart average precision rose from {N["original_cart_ap"]:.4f} to {N["cart_ap"]:.4f} in November and from {D["original_cart_ap"]:.4f} to {D["cart_ap"]:.4f} in December. The December binary Brier score improved from {D["original_cart_brier"]:.4f} to {D["cart_brier"]:.4f}. Large errors remain in some score ranges.</p>""",
    )
    add(
        "Where cart alerts go wrong",
        f"""{classes(table)}
    <small>Base F1 uses the most likely class. New F1, precision, recall, false positives (FP) and misses use cart review. Cases count the actual class.</small>
    <h2>Most false alerts led to more browsing</h2>
    <p>In December, 33,366 of the 37,783 false cart alerts were product views. Another 4,164 had no event for a week and 253 led to a purchase. Of 34,676 missed carts, the rule predicted View for 26,406, Purchase for 6,385 and Inactive for 1,885.</p>
    {starts(table)}
    <p>After views, review found 6,093 more December additions but raised 27,460 more false alerts. After carts, it caught just 34 of 10,056 repeats. The fall in repeat alerts masks the increase after views. Neither rule caught the additions immediately following a purchase.</p>
    <small>The two tests tell a consistent story about recall after views. Precision is less stable. November false alerts increased by 9,487 overall. December false alerts fell by 150.</small>""",
    )
    add(
        "What should a retailer do?",
        f"""<p>Use the standard forecast to describe the most likely next action. Treat the cart score as a cue to test on-page help. In December only 29 of every 100 alerts led to a cart addition. That error rate makes automatic discounting difficult to justify.</p>
    {band_table(table)}
    <small>Each band includes its lower endpoint. Actual is the share whose next recorded event was a cart addition. December mean is the average score.</small>
    <h2>Three November decisions</h2>{examples(table)}
    <p>For shopper {cases[0]["id"]}, the action sequence contributed +17.99 percentage points to the cart score. Visit duration and visit count contributed −6.02 and −5.89 points. All factors together moved the score from 14.21% to 24.14%. A cart addition followed 47 seconds later.</p>
    <p>For {cases[1]["id"]}, spending history contributed +4.67 points, but other factors offset it. The 12.96% score barely cleared the cutoff and the next event was a view. For {cases[2]["id"]}, a second addition arrived three seconds later even though the score was only 9.75%.</p>
    <small>We chose these examples after scoring. Captum uses 128 steps from zero activations with padding and the calibration curve fixed. The three sums agree with the score changes within 0.001. Correlated features share credit. These are model explanations, with no causal interpretation.</small>
    <h2>A small test before rollout</h2><p>Below 55% confidence the standard model was right {D["confidence"][0]["rate"]:.1%} of the time in December. Wait for more evidence in those sessions. For eligible visits, randomise a clearer basket link against the usual page. Track completed orders per visitor, dismissals and margin. The logs cannot establish the effect of that change.</p>""",
    )


def slides(add, table):
    add(
        "Do the cart gains carry into December?",
        scoreboard(table),
        "The same rule caught 2,786 more carts in December. Accuracy fell by 0.62 percentage points.",
        "Observed events only · 595,747 November decisions and 951,223 December decisions",
        "The model is unchanged. We fit the rule on November 13–14 and locked it before scoring. Precision and recall in this table refer to carts.",
    )
    add(
        "The last action matters",
        starts(table, True),
        "The rule caught only 34 of 10,056 repeat additions in December. The standard forecast remains visible for every shopper.",
        "FP means a cart alert followed by another outcome. Each row groups decisions by the last observed action.",
        "False alerts after views rose sharply even though total false alerts fell slightly in December. Avoid automatic offers.",
    )
    add(
        "What would you do with a 13% score?",
        examples(table),
        "Spending history added 4.67 points in the false alert. The next event was another view. Test a clearer basket link before spending money on a coupon.",
        "Three retrospective November examples · Captum Integrated Gradients · pp means percentage points",
        "Open Cart review and select Explain score on the false alert. The 12.5% cutoff prioritises recall. No intervention was tested.",
    )


def paper(table):
    return f"""<h2>VIII. Forward evaluation of cart review</h2><p>{protocol} We selected the cutoff in increments of 0.005 to maximise validation cart F1 while preserving validation accuracy and macro F1. This changes the decision made from the original outputs. The earlier class offsets play no part in it.</p>
    <p>We streamed {src["raw"]:,} events from the December archive [5] and evaluated {D["n"]:,} eligible decisions on December 22–23. The first of each month starts a new history. Earlier observations update the rolling features. We froze every checkpoint and calibration setting before scoring. All observations have a full seven-day horizon. No December label was used for fitting.</p>
    <center>TABLE V<br>Observed cart decisions and overall accuracy</center>{scoreboard(table)}
    <p>In December the cart F1 gain had a paired 95% interval of +0.0445 to +0.0509 over 2,000 resamples of 64 customer groups. The macro F1 gain was +0.0087. The accuracy guard on validation did not hold in either evaluation month. Standard December macro F1 was 0.5163 for the matched GRU and 0.5099 for the Transformer. Only the latter received cart review. We cannot infer architectural superiority.</p>
    <h2>IX. Error distribution</h2>
    <center>TABLE VI<br>Cart outcomes grouped by starting action</center>{starts(table)}
    <p>After views, the review rule detected 6,093 additional carts in December at the cost of 27,460 extra false alerts. After a cart it detected 34 of 10,056 repeated additions. Total false alerts fell by 150. These opposing shifts show why aggregate F1 can conceal a sharp loss for returning cart users.</p>
    <p>The December rule misclassified 33,366 views, 253 purchases and 4,164 inactive outcomes as carts. Among missed carts, 26,406 were predicted as views. Cart average precision rose from 0.2461 to 0.2618 and binary Brier loss fell from 0.0520 to 0.0446. In the 25–50% band, the mean estimate was 33.9% and the recorded fraction was 49.0%.</p>
    <h2>X. Interpretation and use</h2>
    <center>TABLE VII<br>Selected examples from the November gallery</center>{examples(table)}
    <p>We applied 128-step integrated gradients to the cart score with the starting action’s calibration fixed. In the false alert, past spend added 4.67 percentage points and prior purchases added 4.37. Other terms reduced the final score to 12.96%. The shopper viewed another product. In the missed case a second addition occurred three seconds later. These examples illustrate model behaviour. Reference choice and correlated inputs limit interpretation.</p>
    <p>With 28.8% precision, automatic coupons would reach many shoppers whose next event was unrelated. A controlled test could compare a more visible basket link with the existing page, monitoring completion, margin and dismissals. Neither log records verified channel changes. The temporal check covers two days on one platform, with possible customer overlap. It provides no evidence of promotional lift or physical-store behaviour.</p>"""
