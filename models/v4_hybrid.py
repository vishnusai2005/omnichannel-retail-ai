"""A larger pre-norm marketplace Transformer with optional conditional actions."""

import torch
from torch import nn
from torch.nn import functional as F


class TransformerV4(nn.Module):
    def __init__(
        self,
        features=80,
        width=128,
        depth=3,
        heads=4,
        length=32,
        dropout=0.10,
        conditional=True,
    ):
        super().__init__()
        self.conditional = conditional
        self.length = length
        self.product_lo = nn.Embedding(65536, 12)
        self.product_hi = nn.Embedding(65536, 12)
        self.category = nn.Embedding(8192, 12)
        self.brand = nn.Embedding(8192, 8)
        self.price = nn.Embedding(64, 8)
        self.action = nn.Embedding(4, 12, padding_idx=0)
        self.token = nn.Linear(64, width)
        self.delta = nn.Linear(2, width, bias=False)
        self.position = nn.Parameter(torch.randn(1, length, width) * 0.04)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    width,
                    heads,
                    2 * width,
                    dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(width)
        self.context = nn.Sequential(
            nn.Linear(features, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 96),
            nn.GELU(),
        )
        self.combine = nn.Sequential(
            nn.Linear(width + 96 + features, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
        )
        if conditional:
            self.active = nn.Linear(64, 1)
            self.core = nn.Linear(64, 3)
        else:
            self.four = nn.Linear(64, 4)

    def forward(self, x, z):
        mask = x[:, :, 0] == 0
        cats = torch.cat(
            [
                emb(x[:, :, j])
                for j, emb in enumerate(
                    (
                        self.action,
                        self.product_lo,
                        self.product_hi,
                        self.category,
                        self.brand,
                        self.price,
                    )
                )
            ],
            -1,
        )
        h = self.token(cats)
        h = (
            h
            + self.delta(x[:, :, 6:8].float() / 16000.0)
            + self.position[:, -x.size(1) :].to(h.dtype)
        )
        for block in self.layers:
            h = block(h, src_key_padding_mask=mask)
        s = self.combine(torch.cat([self.norm(h[:, -1]), self.context(z), z], 1))
        if self.conditional:
            return torch.cat([self.active(s), self.core(s)], 1).float()
        return self.four(s).float()

    def log_probs(self, raw):
        if not self.conditional:
            return F.log_softmax(raw, dim=1)
        a = raw[:, :1]
        return torch.cat(
            (F.logsigmoid(a) + F.log_softmax(raw[:, 1:], dim=1), F.logsigmoid(-a)), 1
        )


def objective(model, raw, y, loss, w):
    active = (y < 3).float()
    if loss == "multi":
        binary = F.binary_cross_entropy_with_logits(raw[:, 0], active)
        cls = F.cross_entropy(raw[:, 1:], y, ignore_index=3, reduction="none")
        return binary + cls.sum() / active.sum().clamp_min(1)
    if loss == "focal":
        logp = model.log_probs(raw).gather(1, y[:, None]).flatten()
        return (-(1.0 - logp.exp()).clamp_min(0).pow(1.75) * logp * w[y]).mean()
    raise ValueError(loss)
