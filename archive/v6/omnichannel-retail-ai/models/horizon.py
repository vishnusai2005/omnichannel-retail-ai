"""Extended history with a learned mixture of transition distributions."""

import torch
from torch import nn
from models.revised import Revised


class Horizon(Revised):
    def __init__(self, sim, exclude="", variant=4):
        super().__init__(sim, exclude, True)
        self.variant = variant
        mask = torch.ones(40)
        mask[:16] = self.extra
        if exclude == "behavior":
            mask[:28] = 0
        if exclude == "time":
            mask[[16, 17, 18, 22]] = 0
        if exclude == "profiles":
            mask[16:] = 0
        self.extra = mask
        if variant == 5:
            # Limit dependence on total November exposure.
            self.mask[[18, 19, 20, 21, 22, 23]] = 0
            self.extra[[16, 17]] = 0
        self.item_weight[0, 0, :, 0] = torch.tensor([2.0, 0.08, 0.25, 0.2, 0.0])
        self.shared = nn.Sequential(
            nn.Linear(24 + 30 + 40 + 3, 96),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(96, 48),
            nn.GELU(),
        )
        self.action = nn.Linear(48, 4)
        if sim:
            self.channel = nn.Linear(48, 3, bias=False)
            self.transitions = nn.Parameter(torch.zeros(3, 3, 2, 3))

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
        a = self.action(h)
        if not self.sim:
            return a
        ctx = num[:, -1, 7:13]
        nearby = stock * ctx[:, 1:2]
        pickup = nearby * ctx[:, 2:3]
        promo = ctx[:, 4:5] * ctx[:, 5:6]
        states = torch.cat([1 - nearby, nearby - pickup, pickup], 1)
        prior = cur + (1 - cur.sum(1, keepdim=True)) / 3
        mix = (
            prior[:, :, None, None]
            * states[:, None, :, None]
            * torch.cat([1 - promo, promo], 1)[:, None, None, :]
        ).reshape(-1, 18)
        # Each row is learned from train labels via gradient descent.
        prob = mix @ self.transitions.softmax(-1).reshape(18, 3)
        dest = prob.clamp_min(1e-7).log() + 0.01 * self.channel(h)
        return torch.cat([a, dest], 1)


def factory(name):
    ex = name.partition("_")[2]
    if name[2:4] in ("v6", "v7", "v8"):
        from models.recency import Recency

        return Recency(name[0] == "B", ex, int(name[3]))
    if name[2:4] in ("v4", "v5"):
        return Horizon(name[0] == "B", ex, int(name[3]))
    return Revised(name[0] == "B", ex, "-v3" in name)
