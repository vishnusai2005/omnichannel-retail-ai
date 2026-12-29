"""Keep the demo instructions, viva notes and performance table consistent with the run."""

from common import *
import re


def main():
    c = read("reports/selection.json")
    metrics = {v["name"]: v for v in read("reports/metrics.json")}
    ex = read("reports/explanation.json")
    history = [v for f in Path("experiments").glob("A-v[678]*.json") for v in read(f)]
    duration = sum(r["seconds"] for r in history)
    validation = sum(r["validation_seconds"] for r in history)
    a = metrics[c["A"]]
    b = metrics[c["B"]]
    s = b["switch"]["all"]
    op = s["at_balanced"]
    prev = metrics["A-v4"]
    old = metrics["B-v4"]["switch"]["all"]
    table = [
        "| Model | Accuracy | Action F1 | Adjusted F1 | Channel F1 | Switch AP | Switch F1 | Online to store F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in [
        ("majority", "Majority"),
        ("markov", "Markov chain"),
        ("linear", "Logistic regression"),
        ("gru", "Original GRU"),
        ("order", "Event order only"),
        ("full", "Original Transformer"),
        ("v3_gru", "GRU v3"),
        ("v3", "Transformer v3"),
        ("v4_gru", "GRU v4"),
        ("v4", "Transformer v4"),
        ("control", "Matched GRU"),
        ("current", "New Transformer"),
    ]:

        def get(e):
            if key == "current":
                return metrics[c[e]]
            if key == "control":
                return metrics[c[e] + "_gru"]
            return metrics[e + "-" + key]

        x = get("A")
        y = get("B")
        table.append(
            "| "
            + label
            + " | "
            + " | ".join(
                f"{v:.4f}"
                for v in [
                    x["action"]["accuracy"],
                    x["action"]["macro_f1"],
                    x["action_policy"]["macro_f1"],
                    y["channel"]["macro_f1"],
                    y["switch"]["all"]["ap"],
                    y["switch"]["all"]["f1"],
                    y["switch"]["online_store"]["f1"],
                ]
            )
            + " |"
        )
    case = ex["scenario"]
    tr = metrics["A-v3"]["action"]["accuracy"]
    ci = read("reports/intervals.json")
    lo, _, hi = ci["B_all"]["v4"]
    interval = f"The 95% interval for the change in switch F1 against v4 is [{lo:+.5f}, {hi:+.5f}]."
    if lo <= 0 <= hi:
        interval += " The difference is inconclusive on these dates."
    goals = f"Accuracy reached {a['action']['accuracy']:.2%} against v3’s {tr:.2%}. Standard action macro F1 reached {a['action']['macro_f1']:.4f} against v4’s {prev['action']['macro_f1']:.4f}."
    transition_seconds = sum(
        read(f)["seconds"] for f in Path("experiments/v6").glob("*.refit.json")
    )
    active = read("experiments/v6/" + c["B"] + ".refit.json")["training_rows"]
    recall = metrics["A-v6_gru"]["action"]
    ap = metrics[c["B"] + "_identity"]["action"]

    intro = (
        f"""Open **Journeys** and try shopper **{ex["customer"]}**. The eight events on the left are the history the model saw. Read the forecast and open **Compare earlier forecasts**. Then choose **See what happened**. The follow-up comes from a separate lookup. Only the action comes from the event log. In **Explanations**, choose **Next action** or **Store visit** in simulated mode to see what influenced each forecast.

To explore the simulation, open **What-if lab**, choose **Pickup with 30% off** and select **Compare predictions**. For the example above, the estimated store probability goes from {case["original"]["online_store"]:.1%} to {case["modified"]["online_store"]:.1%} if the shopper returns. Restoring the original snapshot undoes any saved change. The study scores remain fixed.

## What changed

A shopper who just opened a product page may behave differently from one who has already added it to a cart. The Transformer now has a separate classifier for each starting action. It looks at short gaps between events and recent responses to the same item, category or brand. A separate channel component estimates how often a shopper stays put and how pickup and discounts change the alternatives.

{goals} The matched GRU reached {recall["accuracy"]:.2%} accuracy and {recall["macro_f1"]:.4f} macro F1. We tested a coarse grouping based on previously seen customer numbers. Without those bands and their associated group statistics, accuracy was {ap["accuracy"]:.2%} and macro F1 was {ap["macro_f1"]:.4f}. This grouping could fail if customer numbers are random. See the [methodology](docs/METHODOLOGY.md) for the timing rules.

We used all 1,378,697 eligible examples in each training pass, followed by 727,175 validation decisions. The same 595,747 test decisions cover 22 and 23 November 2019. Of these, 487,375 have another event within a week. The original file contains 67,501,979 events for 3,696,117 customers and 190,662 products.

## How the models compare

The first three scores use observed actions. The other columns use simulated channels. Macro F1 weighs the classes equally. Adjusted F1 uses separate class offsets selected on validation data. Switch average precision (AP) measures how well a model ranks likely switches across cutoffs.

"""
        + "\n".join(table)
        + f"""

For observed actions, standard macro F1 changed by {a["action"]["macro_f1"] - prev["action"]["macro_f1"]:+.4f} against the previous Transformer. Purchase F1 went from {prev["action"]["per_class"][2]:.4f} to {a["action"]["per_class"][2]:.4f}. Inactivity F1 went from {prev["action"]["per_class"][3]:.4f} to {a["action"]["per_class"][3]:.4f}. Switch F1 went from {old["f1"]:.4f} to {s["f1"]:.4f}. {interval}

The F1 rule flagged {s["alert_rate"]:.1%} of active examples. The app uses the balanced cutoff of {op["threshold"]:.2f}, which flagged {op["alert_rate"]:.1%}. About {op["precision"]:.1%} of those alerts were correct. A store visit is simulated and can mean browsing. There is no evidence here that contacting a shopper will change their decision.

The original and previous studies used these November test dates. Model selection and thresholds used validation records. A later month would be needed for independent confirmation. The [evaluation rules](experiments/v6/locked.json), [paired intervals](reports/intervals.json) and [group results](reports/slices.json) document the comparison. Prior outputs remain in archive/v1, archive/v3 and archive/v4 on the original Mac.

"""
    )
    p = Path("README.md")
    t = p.read_text()
    t = (
        t[
            : t.index(
                "For a presentation,"
                if "For a presentation," in t
                else "Open **Journeys**"
            )
        ]
        + intro
        + t[t.index("## Project map") :]
    )
    t = (
        t.replace("data/v2 and data/v4", "data/v2, data/v4 and data/v6")
        .replace("A-v4.pt and B-v4.pt", c["A"] + ".pt and " + c["B"] + ".pt")
        .replace("35 current figures", "41 current figures")
        .replace("About 2.4 GiB combined", "Includes intermediate rolling counts")
    )
    t = re.sub(r"\d+ current figures", "41 current figures", t)
    p.write_text(t)
    Path("docs/RESUME.md").write_text(f"""# Retail journey prediction

**PySpark, PyTorch, PostgreSQL, FastAPI, React and TypeScript**

- Processed 67.5 million November retail events and trained a Transformer to predict the next shopping action within seven days.
- Evaluated the model on 595,747 later decisions. It achieved {a["action"]["accuracy"]:.2%} accuracy and {a["action"]["macro_f1"]:.4f} macro F1 on observed actions.
- Built a dashboard that compares each forecast with the next recorded event and lets users explore simulated pickup and discount scenarios.

Describe the work you personally completed when adapting these points for a team résumé.
""")
    Path("PROJECT_STATUS.md").write_text(f"""# Current study

The dashboard uses checkpoints/{c["A"]}.pt and checkpoints/{c["B"]}.pt. Start it with `bash scripts/restart.sh`. Prior releases are preserved under archive.

## Training record

All 64 customer partitions passed alignment checks. During preprocessing we corrected a cutoff that truncated recent history on the last test date. SHA-256 verification confirmed identical training and validation tensors for all 128 files. A direct recount test initially indexed only the first validation date. We corrected the test to use both dates in the stored order.

The M2 GPU completed {len(history)} full passes of 1,378,697 training decisions. Summed training time was {duration:.1f} seconds with another {validation:.1f} seconds for validation. Three candidates, a matched GRU and four action ablations have saved weights. Each channel fit uses {active:,} active training decisions aggregated by current channel and available context. The CPU spent {transition_seconds:.1f} seconds fitting and saving the channel combinations, excluding aggregation. Three additional removals test stock, promotions and starting channel.

The validation settings and SHA-256 checkpoint digests are in experiments/v6/locked.json. The previous results are available in archive/v4. {goals}

## Evaluation

All {len(metrics)} comparisons use the same decisions in the same order. Overall action F1 changed from {prev["action"]["macro_f1"]:.4f} to {a["action"]["macro_f1"]:.4f}. Simulated switch average precision went from {old["ap"]:.4f} to {s["ap"]:.4f}. See reports/comparison.csv for every model. {interval} The switch flag is a simulation. The same dates have been scored in prior studies.

## Verification

Run `python -m pytest -q`, `python -m scripts.verify` and `(cd frontend && node check.mjs)` from the project environment. Local deployment is the tested path. The Docker runtime has not been tested in this release.
""")


if __name__ == "__main__":
    main()
