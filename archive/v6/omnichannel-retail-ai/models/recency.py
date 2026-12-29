"""Stage-specific action heads and a pooled stay/redraw channel model."""

from models.horizon import Horizon
import torch
from torch import nn


class Recency(Horizon):
    def __init__(self, sim, exclude="", variant=6):
        super().__init__(sim, exclude, variant)
        self.extra = torch.cat((self.extra, torch.ones(24)))
        if exclude == "behavior":
            self.extra[40:] = 0
        if exclude == "profiles":
            self.extra[40:] = 0
        if exclude == "time":
            self.extra[45:52] = 0
        if exclude == "identity":
            self.extra[40:44] = 0
            self.extra[52:] = 0
        self.item_weight[0, 0, :, 0] = torch.tensor([2.0, 0.04, 0.18, 0.12, 0.0])
        self.shared = nn.Sequential(
            nn.Linear(24 + 30 + 64 + 3, 128),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(128, 64),
            nn.GELU(),
        )
        self.action = nn.Linear(64, 12)
        if sim:
            del self.channel
            self.transitions = nn.Parameter(torch.zeros(8))

    def encode(self, emb, num, extra, act, cur, stock, pad):
        observed = num * self.observed
        z = (emb * self.item_weight).sum(2) + self.proj(observed) + self.pos
        z = (
            self.encoder(z.masked_fill(pad.unsqueeze(-1), 0))[0]
            if self.exclude == "gru"
            else self.encoder(z, src_key_padding_mask=pad)
        )
        h = self.shared(
            torch.cat([self.norm(z[:, -1]), observed[:, -1], extra, act], 1)
        )
        actions = self.action(h).reshape(-1, 3, 4)
        a = (actions * (act + (1 - act.sum(1, keepdim=True)) / 3).unsqueeze(-1)).sum(1)
        if not self.sim:
            return a
        ctx = num[:, -1, 7:13]
        near = stock * ctx[:, 1:2]
        pickup = near * ctx[:, 2:3]
        promo = ctx[:, 4:5] * ctx[:, 5:6]
        # Estimate the pooled probabilities from training, with simplex-constrained
        # increments so even the combination of all offers stays in [0,1].
        w = self.transitions
        q = w[:5].softmax(0)
        store = q[0] + q[1] * near + q[2] * pickup + q[3] * promo
        web = w[5].sigmoid()
        draw = torch.cat([(1 - store) * web, (1 - store) * (1 - web), store], 1)
        origin = cur + (1 - cur.sum(1, keepdim=True)) / 3
        persist = (1 - origin[:, 2:3]) * w[6].sigmoid() + origin[:, 2:3] * w[
            7
        ].sigmoid()
        return torch.cat(
            [a, (persist * origin + (1 - persist) * draw).clamp_min(1e-7).log()], 1
        )
