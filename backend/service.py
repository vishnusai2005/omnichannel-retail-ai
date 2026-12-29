from common import *
from functools import lru_cache
from models.horizon import factory
import torch, numpy as np
from captum.attr import IntegratedGradients

torch.set_num_threads(2)


@lru_cache
def assets(exp):
    name = read("reports/selection.json")[exp]
    m = factory(name)
    m.load_state_dict(
        torch.load("checkpoints/" + name + ".pt", map_location="cpu", weights_only=True)
    )
    return m.eval(), read("reports/" + name + ".json")


def tensors(x, extra):
    # Match the feature precision of training and evaluation, including hashed IDs.
    return (
        torch.tensor([x], dtype=torch.float16).float(),
        torch.tensor([extra], dtype=torch.float16).float(),
    )


def ctx(x):
    h = x[-1]
    return dict(
        stock=round(h[12] * 20),
        near=bool(h[13]),
        pickup=bool(h[14]),
        km=round(h[15] * 20),
        discount=round(h[16] * 30),
        eligible=bool(h[17]),
    )


def adjust(x, change):
    z = np.array(x, dtype=np.float32, copy=True)
    h = z[-1]
    c = {**ctx(z), **change}
    h[12:15] = [
        c["stock"] / 20,
        c["near"],
        c["pickup"] and c["near"] and c["stock"] > 0,
    ]
    h[16:18] = [c["discount"] / 30, c["eligible"]]
    return z.tolist()


def recommend(p, c, other):
    if p["action_label"] == "Inactive":
        return "No follow-up suggested. Another interaction within seven days looks unlikely."
    if p["uncertain"]:
        return "Wait for another signal. The forecast is too uncertain to recommend an offer."
    reasons = []
    if c["near"] and c["stock"] and c["pickup"]:
        reasons.append(
            f"Pickup is available {c['km']} km away. The store has {c['stock']} units."
        )
    elif other and other["sim_stock"] > 0 and other["sim_pickup"] and other["sim_near"]:
        reasons.append(
            f"Check outlet {other['store']:02} at {other['sim_km']} km. The preferred store cannot offer pickup."
        )
    if c["eligible"] and c["discount"]:
        reasons.append(f"This shopper qualifies for a {c['discount']}% discount.")
    return " ".join(reasons) or "No pickup or discount is available for this shopper."


@lru_cache
def cart_rule():
    return read("experiments/transfer/frozen.json")


def calibrated_cart(logits, stage):
    w, b = cart_rule()["calibration"][stage]
    margin = logits[:, 1] - torch.logsumexp(logits[:, [0, 2, 3]], 1)
    return torch.sigmoid(w * margin + b)


def retail_note(label, uncertain, flag):
    if uncertain:
        return "Wait for another click before changing the page. The leading action score is below the review threshold."
    if flag:
        return "Consider testing a clearer basket link on the page. Most cart alerts are false, so avoid automatic coupons or messages."
    return {
        "View": "Keep product comparisons easy to find. Test whether visitors reach another relevant product without extra searching.",
        "Cart": "Keep the basket accessible and wait for a recorded addition before starting a reminder.",
        "Purchase": "Check that checkout and delivery details are easy to reach. Confirm an order before allocating stock.",
        "Inactive": "Hold off on outreach. A quiet week in this log does not tell us that the shopper has left permanently.",
    }[label]


def interpret(name):
    if name.startswith("ID "):
        return "The identifier range is a proxy for when an account appeared. Check it for drift and avoid using it for eligibility."
    if name in (
        "Action",
        "Views",
        "Carts",
        "Purchases",
        "Previous action was cart",
        "Visit carts",
        "Visit purchases",
    ):
        return "The actions already taken describe the shopping stage. A recorded cart addition and a completed order are different events."
    if name in (
        "Stock",
        "Nearby",
        "Pickup",
        "Eligible",
        "Discount",
        "Channel",
        "Distance",
    ):
        return "This input belongs to the simulation. Verify real availability and channel records before planning fulfilment."
    if (
        "cohort" in name
        or "tendency" in name
        or "rate" in name
        or "history" in name
        or "Past 24h" in name
    ):
        return "Recent activity across shoppers provides a comparison for this product or group. Check whether a promotion or a traffic spike changed that pattern."
    if any(
        w in name.lower()
        for w in [
            "gap",
            "session",
            "time",
            "hour",
            "minute",
            "visit",
            "day",
            "second",
            "recency",
            "frequency",
            "tenure",
        ]
    ):
        return "Timing separates a quick sequence of clicks from a return visit. Use it to decide when to offer help on the page."
    if any(
        w in name.lower() for w in ["item", "brand", "category", "product", "affinity"]
    ):
        return "The product history gives context for comparison shopping. Check whether related products are easy to compare."
    if "price" in name.lower() or "spend" in name.lower():
        return "The price or spending history helps describe this visit. It cannot establish how the shopper would respond to a discount."
    return "This summary describes earlier activity. Review the event sequence before acting on it."


def predict(x, extra, exp="B", other=None):
    model, m = assets(exp)
    with torch.no_grad():
        l = model(*tensors(x, extra))[0]
    p = dict(experiment=exp, model=m["name"], simulated=exp == "B", uncertain=False)
    for key, names, z in [("action", ACTIONS, l[:4]), ("channel", CHANNELS, l[4:])]:
        if not len(z):
            continue
        prob = (z / m[key]["temperature"]).softmax(0).tolist()
        p[key] = dict(zip(names, prob))
        p[key + "_label"] = names[int(np.argmax(prob))]
        p[key + "_uncertain"] = max(prob) < m[key]["threshold"]
        p["uncertain"] |= p[key + "_uncertain"]
    p["action_policy_label"] = ACTIONS[
        int((l[:4] + torch.tensor(m["action_policy"]["offset"])).argmax())
    ]
    stage = int(x[-1][0]) - 1
    score = calibrated_cart(l[None, :4].double(), stage).item()
    cutoff = cart_rule()["cutoff"]
    flag = score >= cutoff
    alternative = [0, 2, 3][int(l[[0, 2, 3]].argmax())]
    p["cart_review"] = dict(
        score=score,
        cutoff=cutoff,
        flag=flag,
        label="Cart" if flag else ACTIONS[alternative],
        stage=ACTIONS[stage],
    )
    p["guidance"] = retail_note(p["action_label"], p["action_uncertain"], flag)
    p["action_basis"] = "Observed events only"
    p["channel_basis"] = "Simulation only" if exp == "B" else None
    if exp == "B":
        channel = CHANNELS[int(x[-1][4]) - 1]
        q = 1 - p["channel"][channel]
        cut = m["switch"]["all"]["at_balanced"]["threshold"]
        p.update(
            current=channel,
            switch=q,
            switch_cutoff=cut,
            switch_flag=q >= cut,
            online_store=p["channel"]["Store"] if channel != "Store" else None,
            context=ctx(x),
        )
        p["recommendation"] = recommend(p, p["context"], other)
    return p


def explain(x, extra, exp="B", focus=None):
    model, m = assets(exp)
    x, aux = tensors(x, extra)
    cart = focus == "cart"
    stage = int(x[0, -1, 0]) - 1
    channel = exp == "B" and focus not in ("action", "cart")
    head = "channel" if channel else "action"
    target = 2 if channel else int(model(x, aux)[0, :4].argmax())

    def fn(*inputs):
        logits = model.encode(*inputs)
        z = logits[:, 4:] if channel else logits[:, :4]
        if cart:
            return calibrated_cart(z, stage)
        return (z / m[head]["temperature"]).softmax(1)[:, target]

    args, pad = model.components(x, aux)
    # Experiment A has no channel or stock path. Keep those inputs fixed.
    k = len(args) if channel else 4
    with torch.no_grad():
        reference = fn(*(torch.zeros_like(v) for v in args[:k]), *args[k:], pad).item()
        estimate = fn(*args, pad).item()
    attrs, delta = IntegratedGradients(fn).attribute(
        tuple(v.detach() for v in args[:k]),
        additional_forward_args=(*args[k:], pad),
        n_steps=128,
        return_convergence_delta=True,
    )
    emb, num, additional, act, cur, stock = (
        *attrs,
        *(torch.zeros_like(v) for v in args[k:]),
    )
    vals = (
        torch.cat([emb.sum(-1), num, torch.zeros(1, K, additional.shape[-1])], -1)[0]
        .detach()
        .numpy()
    )
    vals[-1, 35:] = additional[0].detach().numpy()
    for i, source in [(0, act), (4, cur), (12, stock)]:
        vals[-1, i] += source.detach().sum().item()
    fields = FIELDS + read("reports/selection.json")["fields"]
    totals = dict(zip(fields, vals.sum(0).tolist()))
    factors = [
        dict(name=name, contribution=v, meaning=interpret(name))
        for name, v in sorted(totals.items(), key=lambda e: -abs(e[1]))
        if abs(v) > 1e-6
    ][:3]
    return dict(
        reference=reference,
        score=estimate,
        drivers=factors,
        net=sum(totals.values()),
        steps=128,
        target="Store given another interaction"
        if channel
        else "Cart review"
        if cart
        else ACTIONS[target],
        model=m["name"],
        features=totals,
        events=vals.sum(1).tolist(),
        matrix=vals.tolist(),
        residual=float(delta.item()),
        simulated=channel,
        head="cart" if cart else head,
    )


def scenario(x, extra, change, other=None):
    p = predict(x, extra, "B", other)
    q = predict(adjust(x, change), extra, "B", other)
    d = q["channel"]["Store"] - p["channel"]["Store"]
    return dict(
        original=p,
        modified=q,
        difference=d,
        absolute=abs(d),
        changed=q["channel_label"] != p["channel_label"],
        notice="Synthetic model scenario only. No causal effect is established.",
    )


@lru_cache
def observed_version(name):
    model = factory(name)
    model.load_state_dict(
        torch.load("checkpoints/" + name + ".pt", map_location="cpu", weights_only=True)
    )
    return model.eval(), read("reports/" + name + ".json")["action"]["temperature"]


@torch.no_grad()
def compare_actions(x, extra):
    """Use the same observed prefix for each generation and its original temperature."""
    chosen = read("reports/selection.json")["A"]
    out = []
    for key in ["A-v3", "A-v4", chosen]:
        model, t = observed_version(key)
        logits = model(*tensors(x, extra[: len(model.extra)]))[0]
        probs = (logits / t).softmax(0)
        out.append(
            dict(
                model=key,
                action=dict(zip(ACTIONS, probs.tolist())),
                prediction=ACTIONS[probs.argmax().item()],
            )
        )
    return out
