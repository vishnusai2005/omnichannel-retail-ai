"""Refresh the measured examples in the viva notes after the benchmark is locked."""

from common import Path, read


def main():
    rows = {r["name"]: r for r in read("reports/metrics.json")}
    chosen = read("reports/selection.json")
    a = rows[chosen["A"]]
    real = a["action"]
    b = rows[chosen["B"]]
    ch = b["channel"]
    sw = b["switch"]["all"]
    old = rows["A-v4"]["action"]
    prev = rows["B-v4"]["switch"]["all"]
    gru = rows[chosen["A"] + "_gru"]["action"]
    bal = sw["at_balanced"]
    case = read("reports/explanation.json")["scenario"]
    p = Path("docs/VIVA.md")
    s = p.read_text()
    lo, _, hi = read("reports/intervals.json")["B_all"]["v4"]

    def section(n, question, answer):
        nonlocal s
        left = s.index("**" + str(n) + ".")
        right = (
            s.index("**" + str(n + 1) + ".", left)
            if n < 21
            else s.index("## Five-minute demonstration", left)
        )
        s = s[:left] + f"**{n}. {question}**  \n{answer}\n\n" + s[right:]

    s = (
        s[: s.index("## Opening statement")]
        + f"""## Opening statement

When a shopper adds a phone to a cart, the next click could be another product view, another addition or a purchase. The shopper might also disappear for a week. Our model uses the last eight events and earlier shopping patterns to predict which is most likely.

We set two targets using the earlier models. We wanted to beat {rows["A-v3"]["action"]["accuracy"]:.2%} accuracy while retaining {old["macro_f1"]:.4f} macro F1. On 595,747 decisions, the new Transformer scored {real["accuracy"]:.2%} accuracy and {real["macro_f1"]:.4f} macro F1. Store visits are simulated because the file contains no channel records.

## Likely questions

"""
        + s[s.index("**1. ") :]
    )
    section(
        3,
        "How did you avoid future information?",
        "Each shopper history ends at the decision. Product counts use completed periods. We leave a four-hour gap before using recent one-hour responses from other decisions. For customer number bands, we use only maxima seen in earlier seconds. We froze weights, calibration and decision rules before scoring the later dates.",
    )
    section(
        7,
        "How does the Transformer compare with a GRU?",
        f"Attention compares events in a prefix. A GRU updates a state one event at a time. With identical features and training budgets the GRU reached {gru['accuracy']:.2%} accuracy and {gru['macro_f1']:.4f} macro F1. The Transformer reached {real['accuracy']:.2%} and {real['macro_f1']:.4f}. The channel probabilities are identical because we fitted the same independent channel component for each.",
    )
    section(
        9,
        "Why did you use customer number bands?",
        f"The numbers tend to increase in this file. We compare them with the highest number seen before that second. That helps us describe first appearances. We cannot infer a verified account age. Removing the bands and grouped rates gave {rows[chosen['B'] + '_identity']['action']['macro_f1']:.4f} action macro F1. A different numbering scheme would require a fresh test.",
    )
    section(
        12,
        "What changed in the switching model?",
        f"It learns the chance of staying and the destination probabilities when a new choice is made. We fitted it on 1,157,279 simulated training transitions. Switch F1 moved from {prev['f1']:.5f} to {sw['f1']:.5f}. The paired 95% interval for the change was [{lo:+.5f}, {hi:+.5f}]. We cannot extrapolate this to real store visits.",
    )
    section(
        13,
        "Why not choose the cutoff with the highest recall?",
        f"At the validation F1 cutoff we caught {sw['recall']:.1%} of switches but flagged {sw['alert_rate']:.1%} of active cases. The dashboard uses {bal['threshold']:.2f}, chosen for balanced accuracy. It flags {bal['alert_rate']:.1%} of active cases, with {bal['precision']:.1%} precision and {bal['recall']:.1%} recall.",
    )
    section(
        14,
        "What does calibration change?",
        f"Temperature scaling adjusts confidence while preserving the top class. Expected calibration error went from {real['before']['ece']:.4f} to {real['ece']:.4f} for observed actions and from {ch['before']['ece']:.4f} to {ch['ece']:.4f} for simulated channels.",
    )
    section(
        19,
        "Why look at accuracy and macro F1 together?",
        f"Views make up 73.58% of outcomes. A model that always predicts a view has high accuracy and misses every purchase. The current model correctly identified {real['confusion'][2][2]:,} of {sum(real['confusion'][2]):,} purchases. Macro F1 gives the four classes equal weight and penalises missed purchases and false purchase predictions.",
    )
    section(
        20,
        "What is the adjusted score?",
        f"The standard result of {real['macro_f1']:.4f} uses the highest probability. A separate class decision rule fitted on validation gave {a['action_policy']['macro_f1']:.4f}. The website keeps those two scores separate.",
    )
    section(
        2,
        "Why are there nine November decision days?",
        "Three disjoint periods each need seven follow-up days. We used five days for training, two for validation and two for testing. The extra December evaluation mirrors the day-of-month and follow-up rules.",
    )
    section(
        21,
        "What did December tell you?",
        "The November test was a repeated benchmark. We froze twelve action models and a separate cart rule before scoring December 22–23. We checked all 951,223 labels against the source. Cart F1 improved from 0.2493 to 0.2970. Overall accuracy fell from 69.83% to 69.21%. These two days cannot establish performance on a new platform or across seasons.",
    )
    s = (
        s[: s.index("## Five-minute demonstration")]
        + f"""**22. Why keep both rules?**

Cart review finds more additions after views but catches only 34 of 10,056 repeat additions in December. It also raises 37,783 false alerts. Keep the standard forecast visible. The 12.5% cutoff was selected to improve validation cart F1, with constraints on validation accuracy and macro F1. The accuracy constraint did not carry over.

**23. Can the model justify an offer?**

The false alert in Cart review scored 12.96%. Spending history added 4.67 percentage points relative to the reference, but a product view came next. A model contribution does not tell us what a discount would achieve. Test a low-cost basket link and measure order completion and margin against the usual page.

## Five-minute demonstration

1. Select 16 November. Describe the traffic peak and explain why the file cannot identify its cause.
2. In Journeys, read the prediction. Open **Compare earlier forecasts** and then **See what happened**. The recorded outcome comes from a separate lookup.
3. Find **{read("reports/explanation.json")["customer"]}**. Choose **B · Simulated** and open **Explanations**. Compare **Next action** with **Store visit**.
4. In What-if lab select **Pickup with 30% off** and compare. The chance of a store visit given a return changes from {case["original"]["online_store"]:.1%} to {case["modified"]["online_store"]:.1%}. This is a model response to an invented offer.
5. Open Cart review. Compare November with December. Choose the false alert, read the contributions and reveal the next action.
6. In Model results, check both goals and compare the GRU. Open Switches and change the alert rule. Describe how many simulated switches were missed and how many alerts were false.
"""
    )
    p.write_text(s)


if __name__ == "__main__":
    main()
