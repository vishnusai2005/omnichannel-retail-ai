"""V2. Explicit last-event path and context-conditioned channel head."""

import torch
from torch import nn
from common import K


class Revised(nn.Module):
    def __init__(self, sim, exclude="", robust=False):
        super().__init__()
        self.sim = sim
        self.robust = robust
        self.exclude = exclude
        D = 24
        self.embedding = nn.Embedding(5643, D, padding_idx=0)
        nn.init.normal_(self.embedding.weight, std=0.08)
        self.register_buffer(
            "offset", torch.tensor([0, 4, 4101, 4614, 5639], dtype=torch.float32)
        )
        mask = torch.ones(35)
        mask[[9, 10, 33]] = 0  # avoid fitting the few training calendar dates
        if robust:
            mask[32] = 0
        if not sim or exclude == "channel":
            mask[[4, 34]] = 0
        if not sim or exclude == "inventory":
            mask[12:16] = 0
        if not sim or exclude == "promo":
            mask[16:18] = 0
        extra = torch.ones(16)
        if exclude == "time":
            mask[6:12] = 0
            mask[32] = 0
            extra[[9, 11]] = 0
        if exclude == "behavior":
            mask[18:33] = 0
            extra[:12] = 0
        self.register_buffer("mask", mask)
        self.register_buffer("extra", extra)
        self.register_buffer("levels", torch.arange(1, 4))
        self.register_buffer(
            "item_weight", torch.tensor([2.0, 0.2, 0.4, 0.4, 0.0]).view(1, 1, 5, 1)
        )
        self.register_buffer(
            "observed",
            torch.tensor(
                [
                    0.0 if j in [12, 13, 14, 15, 16, 17, 34] else 1.0
                    for j in range(5, 35)
                ]
            ),
        )
        self.pos = nn.Parameter(torch.randn(K, D) * 0.05)
        self.proj = nn.Linear(30, D)
        self.encoder = (
            nn.GRU(D, D, batch_first=True)
            if exclude == "gru"
            else nn.TransformerEncoderLayer(
                D, 2, 64, 0.12, "gelu", batch_first=True, norm_first=True
            )
        )
        self.norm = nn.LayerNorm(D)
        self.shared = nn.Sequential(
            nn.Linear(D + 30 + 16 + 3, 64),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(64, 32),
            nn.GELU(),
        )
        self.action = nn.Linear(32, 4)
        if sim:
            self.channel = nn.Sequential(
                nn.Linear(3 + 8 + 6 + 32, 32), nn.GELU(), nn.Linear(32, 3)
            )

    def components(self, x, extra):
        x = x * self.mask
        cats = x[:, :, :5]
        emb = self.embedding(((cats + self.offset) * (cats > 0)).long())
        # Treat discrete states as continuous activations along the attribution path.
        cur = (cats[:, -1, 4:5] == self.levels).float()
        act = (cats[:, -1, 0:1] == self.levels).float()
        stock = (x[:, -1, 12:13] > 0).float()
        return (emb, x[:, :, 5:], extra * self.extra, act, cur, stock), x[:, :, 0] == 0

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
        logits = self.action(h)
        if not self.sim:
            return logits
        context = num[:, -1, 7:13]
        near = stock * context[:, 1:2]
        offer = context[:, 4:5] * context[:, 5:6]
        cond = torch.cat([context, near, offer], 1)
        switched = self.channel(
            torch.cat([cur, cond, cur * near, cur * offer, h * 0.025], 1)
        )
        return torch.cat([logits, switched], 1)

    def forward(self, x, extra):
        args, pad = self.components(x, extra)
        return self.encode(*args, pad)
