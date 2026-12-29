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
    channel = exp == "B" and focus != "action"
    head = "channel" if channel else "action"
    target = 2 if channel else int(model(x, aux)[0, :4].argmax())

    def fn(*inputs):
        logits = model.encode(*inputs)
        z = logits[:, 4:] if channel else logits[:, :4]
        return (z / m[head]["temperature"]).softmax(1)[:, target]

    args, pad = model.components(x, aux)
    # Experiment A has no channel or stock path. Keep those inputs fixed.
    k = len(args) if channel else 4
    attrs, delta = IntegratedGradients(fn).attribute(
        tuple(v.detach() for v in args[:k]),
        additional_forward_args=(*args[k:], pad),
        n_steps=64,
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
    return dict(
        target="Store given another interaction" if channel else ACTIONS[target],
        model=m["name"],
        features=dict(zip(fields, vals.sum(0).tolist())),
        events=vals.sum(1).tolist(),
        matrix=vals.tolist(),
        residual=float(delta.item()),
        simulated=exp == "B",
        head=head,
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
