from common import *
from functools import lru_cache
from models.network import load
import torch, numpy as np
from captum.attr import IntegratedGradients

torch.set_num_threads(2)


@lru_cache
def assets(exp):
    return load(exp + "-full"), read(f"reports/{exp}-full.json")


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
    if p["uncertain"] or p["action_label"] == "Inactive":
        return "Hold outreach. Confidence is below the validation threshold or inactivity leads."
    reasons = []
    if c["near"] and c["stock"] and c["pickup"]:
        reasons.append(
            f"Offer pickup {c['km']} km away. The store has {c['stock']} units."
        )
    elif other and other["sim_stock"] > 0 and other["sim_pickup"] and other["sim_near"]:
        reasons.append(
            f"Check outlet {other['store']:02} at {other['sim_km']} km. The preferred store cannot offer pickup."
        )
    if c["eligible"] and c["discount"]:
        reasons.append(f"Show the eligible {c['discount']}% discount.")
    return (
        " ".join(reasons) or "Hold outreach. No matching stock or eligible promotion."
    )


def predict(x, exp="B", other=None):
    model, m = assets(exp)
    with torch.no_grad():
        l = model(torch.tensor([x], dtype=torch.float32))[0]
    p = {"experiment": exp, "simulated": exp == "B", "uncertain": False}
    for key, names, z in [("action", ACTIONS, l[:4]), ("channel", CHANNELS, l[4:])]:
        if not len(z):
            continue
        prob = (z / m[key]["temperature"]).softmax(0).tolist()
        p[key] = dict(zip(names, prob))
        p[key + "_label"] = names[int(np.argmax(prob))]
        p[key + "_uncertain"] = max(prob) < m[key]["threshold"]
        p["uncertain"] |= p[key + "_uncertain"]
    if exp == "B":
        channel = CHANNELS[int(x[-1][4]) - 1]
        p.update(
            current=channel,
            switch=1 - p["channel"][channel],
            online_store=p["channel"]["Store"] if channel != "Store" else None,
            context=ctx(x),
        )
        p["recommendation"] = recommend(p, p["context"], other)
    return p


def explain(x, exp="B"):
    model, metrics = assets(exp)
    x = torch.tensor([x], dtype=torch.float32)
    channel = exp == "B"
    head = "channel" if channel else "action"
    target = 2 if channel else int(model(x)[0, :4].argmax())

    def fn(emb, num, pad):
        z = model.encode(emb, num, pad)
        z = z[:, 4:] if channel else z[:, :4]
        return (z / metrics[head]["temperature"]).softmax(1)[:, target]

    emb, num, pad = model.components(x)
    # Joint path in embedding-output and numerical space with the observed mask fixed.
    (a, b), delta = IntegratedGradients(fn).attribute(
        (emb.detach(), num),
        additional_forward_args=pad,
        n_steps=48,
        return_convergence_delta=True,
    )
    vals = torch.cat([a.sum(-1), b], -1)[0].detach().numpy()
    return dict(
        target="Store given another interaction" if channel else ACTIONS[target],
        features=dict(zip(FIELDS, vals.sum(0).tolist())),
        events=vals.sum(1).tolist(),
        matrix=vals.tolist(),
        residual=float(delta.item()),
        simulated=channel,
    )


def scenario(x, change, other=None):
    p = predict(x, "B", other)
    q = predict(adjust(x, change), "B", other)
    d = q["channel"]["Store"] - p["channel"]["Store"]
    return dict(
        original=p,
        modified=q,
        difference=d,
        absolute=abs(d),
        changed=q["channel_label"] != p["channel_label"],
        notice="Synthetic model scenario only. No causal effect is established.",
    )
