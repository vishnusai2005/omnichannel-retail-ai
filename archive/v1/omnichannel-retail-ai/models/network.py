import torch
from torch import nn
from common import K, FIELDS

D = 24


class Journey(nn.Module):
    """Right-aligned observed prefixes. Padding is masked at attention keys."""

    def __init__(self, variant="full", sim=True, drop=0.1):
        super().__init__()
        self.variant = variant
        self.sim = sim
        mask = torch.ones(len(FIELDS))
        if not sim or variant == "no_channel":
            mask[[4, 34]] = 0
        if not sim or variant == "no_inventory":
            mask[12:16] = 0
        if not sim or variant == "no_promo":
            mask[16:18] = 0
        if variant == "no_time":
            mask[6:12] = 0
            mask[32:34] = 0
        if variant == "no_behavior":
            mask[18:33] = 0
        if variant == "order":
            mask[1:] = 0
        self.register_buffer("mask", mask)
        self.register_buffer(
            "offset", torch.tensor([0, 4, 4101, 4614, 5639], dtype=torch.float32)
        )
        self.embedding = nn.Embedding(
            5643 if variant != "order" else 4, D, padding_idx=0
        )
        nn.init.normal_(self.embedding.weight, std=0.1)
        self.pos = nn.Parameter(torch.randn(K, D) * 0.05)
        self.proj = nn.Linear(len(FIELDS) - 5, D, bias=False)
        if variant == "gru":
            self.encoder = nn.GRU(D, D, batch_first=True)
        elif variant != "linear":
            self.encoder = nn.TransformerEncoderLayer(
                D, 2, 48, drop, "gelu", batch_first=True, norm_first=True
            )
        self.fusion = nn.Sequential(
            nn.Linear(D + len(FIELDS) - 5, D),
            nn.GELU(),
            nn.LayerNorm(D),
            nn.Dropout(drop),
        )
        self.action = nn.Linear(D, 4)
        if sim:
            self.channel = nn.Linear(D, 3)

    def components(self, x):
        x = x * self.mask
        pad = x[:, :, 0] == 0
        cats = x[:, :, :5]
        if self.variant == "order":
            ids = cats[:, :, :1]
        else:
            ids = (cats + self.offset) * (cats > 0)
        return self.embedding(ids.long()), x[:, :, 5:], pad

    def encode(self, emb, num, pad):
        z = emb.sum(2) + self.proj(num) + self.pos
        if self.variant == "gru":
            z = self.encoder(z.masked_fill(pad.unsqueeze(-1), 0))[0]
        else:
            z = self.encoder(z, src_key_padding_mask=pad)
        h = self.fusion(torch.cat([z[:, -1], num[:, -1]], 1))
        return (
            torch.cat([self.action(h), self.channel(h)], 1)
            if self.sim
            else self.action(h)
        )

    def forward(self, x):
        return self.encode(*self.components(x))


class Logistic(nn.Module):
    def __init__(self, sim):
        super().__init__()
        self.sim = sim
        self.layer = nn.Linear(len(FIELDS) - 5 + 3 + 3, 7 if sim else 4)
        self.register_buffer("levels", torch.arange(1, 4))

    def forward(self, x):
        v = x[:, -1]
        z = torch.cat(
            [
                (v[:, 0:1] == self.levels).float(),
                (v[:, 4:5] == self.levels).float(),
                v[:, 5:],
            ],
            1,
        )
        return self.layer(z)


def build(name):
    exp, v = name.split("-")
    return Logistic(exp == "B") if v == "linear" else Journey(v, exp == "B")


def load(name):
    m = build(name)
    m.load_state_dict(
        torch.load("checkpoints/" + name + ".pt", map_location="cpu", weights_only=True)
    )
    return m.eval()
