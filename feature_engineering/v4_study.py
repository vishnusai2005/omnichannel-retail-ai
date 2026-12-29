"""Build a packed 32-event history and one shared tabular row per frozen-policy decision."""

import sys
import numpy as np
import polars as pl
import numba as nb
from common import DAY, H, save, read
from feature_engineering.v4_source import DATA, RUN, RANGES, full
from feature_engineering.v4_prior import anchors, lookup, rates

NAMES = """stage price_log category brand hour_sin hour_cos weekday_sin weekday_cos elapsed session_count velocity gap1 gap2 gap3 acceleration visit_mean_days visit_median_days return7 mature_visits repeat_product repeat_category compared relative_user last_cart last_purchase no_history event_count visit_count active_days view_count cart_count purchase_count cart_share buy_share prev_action prev2_action prev3_action same_item same_category same_brand last_item_view prior_item_views prior_item_carts prior_item_buys session_carts session_purchases views60 views3600 carts3600 events24 events7 views_today quick_exit_rate next_cart_rate next_purchase_rate price_change log_tenure intervisit_gap previous_session_events session_boundary seen_category seen_brand""".split()
NAMES += [
    f"{k}_{q}"
    for k in ["product", "brand", "category"]
    for q in ["view_cart", "cart_purchase", "inactive", "view_exit", "volume"]
] + ["category_median", "relative_category", "median_known"]
TOKEN_FIELDS = [
    "action",
    "low",
    "mixed_high",
    "category",
    "brand",
    "price_bucket",
    "log_gap_x1000",
    "log_age_x1000",
]
FEATURES = ["u", "t", "a", "p", "c", "b", "price", "sid", "cat", "brand"]


def add_keys(d):
    return d.with_columns(
        (pl.col("c").hash(seed=61) % 8192).cast(pl.Int32).alias("cat"),
        pl.when(pl.col("b") == 0)
        .then(0)
        .otherwise(pl.col("b") % 8191 + 1)
        .cast(pl.Int32)
        .alias("brand"),
    )


@nb.njit(cache=True)
def encode(u, t, a, p, c, b, price, sid, cat, brand, idx):
    z = np.zeros((len(idx), 62), np.float32)
    lens = np.empty(len(idx), np.int32)
    tokens = np.zeros((len(idx) * 32, 8), np.uint16)
    token = 0
    for j, k in enumerate(idx):
        now = t[k]
        lo = k
        while lo > 0 and u[lo - 1] == u[k]:
            lo -= 1
        cut = k
        while cut > lo and t[cut - 1] == now:
            cut -= 1
        n = cut - lo
        row = z[j]
        row[0] = a[k]
        row[1] = np.log1p(price[k])
        row[2] = cat[k]
        row[3] = brand[k]
        angle = 2 * np.pi * (now % DAY) / DAY
        row[4] = np.sin(angle)
        row[5] = np.cos(angle)
        wd = 2 * np.pi * ((now // DAY + 3) % 7) / 7
        row[6] = np.sin(wd)
        row[7] = np.cos(wd)
        row[11:15] = -1.0
        for q in range(min(n, 3)):
            row[11 + q] = np.log1p(now - t[cut - q - 1])
            row[34 + q] = a[cut - q - 1] + 1
        if n >= 2:
            row[14] = np.log((1.0 + now - t[cut - 1]) / (1.0 + t[cut - 1] - t[cut - 2]))
        start = lo
        intervals = np.empty(n + 1, np.float32)
        gaps = 0
        prior_size = 0
        visits = 0
        returns = 0
        total = 0.0
        lastcart = lastbuy = lastview = -1
        actions = np.zeros(3, np.int32)
        nexts = np.zeros(4, np.int32)
        today = now // DAY
        for i in range(lo, cut):
            age = now - t[i]
            event = a[i]
            if i > lo:
                dt = t[i] - t[i - 1]
                if dt > 0 and a[i - 1] == a[k]:
                    nexts[event if dt <= 3600 else 3] += 1
                if dt > 1800 or sid[i] != sid[i - 1]:
                    intervals[gaps] = (t[i] - t[start]) / DAY
                    gaps += 1
                    prior_size = i - start
                    start = i
                    if t[i - 1] + H < now:
                        visits += 1
                        returns += int(dt <= H)
            if i == lo or t[i] // DAY != t[i - 1] // DAY:
                row[28] += 1
            actions[event] += 1
            if event == 0:
                total += price[i]
                row[46] += int(age <= 60)
                row[47] += int(age <= 3600)
                row[51] += int(t[i] // DAY == today)
            elif event == 1:
                lastcart = t[i]
                row[48] += int(age <= 3600)
            else:
                lastbuy = t[i]
            if p[i] == p[k]:
                row[41 + event] += 1
                if event == 0:
                    lastview = t[i]
                    row[55] = np.log((price[k] + 1.0) / (price[i] + 1.0))
            row[49] += int(age <= DAY)
            row[50] += int(age <= 7 * DAY)
            row[60] += int(c[k] == c[i])
            row[61] += int(b[k] != 0 and b[k] == b[i])
        if n:
            i = cut - 1
            row[37] = p[k] == p[i]
            row[38] = c[k] == c[i]
            row[39] = b[k] != 0 and b[k] == b[i]
            row[56] = np.log1p(now - t[lo])
            if now - t[i] > 1800 or sid[k] != sid[i]:
                prior_size = cut - start
                start = cut
                row[57] = np.log1p(now - t[i])
                if t[i] + H < now:
                    visits += 1
        row[58] = prior_size
        row[59] = start == cut
        row[15:18] = -1.0
        if gaps:
            row[15] = intervals[:gaps].mean()
            row[16] = np.median(intervals[:gaps])
        if visits:
            row[17] = returns / visits
        row[18] = visits
        row[22] = min(100.0, price[k] * actions[0] / total) if total > 0 else -1.0
        row[23] = np.log1p(now - lastcart) if lastcart >= 0 else -1.0
        row[24] = np.log1p(now - lastbuy) if lastbuy >= 0 else -1.0
        row[25] = n == 0
        row[26] = n
        row[27] = gaps + int(n > 0)
        for q in range(3):
            row[29 + q] = actions[q]
        row[32] = actions[1] / max(1, n)
        row[33] = actions[2] / max(1, n)
        row[40] = np.log1p(now - lastview) if lastview >= 0 else -1.0
        if n and now - t[cut - 1] > 3600 and a[cut - 1] == a[k]:
            nexts[3] += 1
        row[52] = nexts[3] / (nexts.sum() + 1.0)
        row[53] = nexts[1] / (nexts.sum() + 1.0)
        row[54] = nexts[2] / (nexts.sum() + 1.0)
        length = now - t[start] if start < cut else 0
        row[8] = np.log1p(length)
        row[9] = cut - start + 1
        compared = set()
        v = int(a[k] == 0)
        for i in range(start, cut):
            if a[i] == 0:
                v += 1
                row[19] += int(p[i] == p[k])
                if c[i] == c[k]:
                    row[20] += 1
                    compared.add(p[i])
            elif a[i] == 1:
                row[44] += 1
            else:
                row[45] += 1
        row[21] = len(compared)
        row[10] = 60.0 * v / (60.0 + length)
        lens[j] = min(n + 1, 32)
        for h in range(max(lo, cut - 31), cut + 1):
            i = h if h < cut else k
            out = tokens[token]
            out[0] = a[i] + 1
            out[1] = p[i] % 65536
            out[2] = (p[i] // 65536) ^ ((p[i] * 40503) % 65536)
            out[3] = cat[i]
            out[4] = brand[i]
            out[5] = min(63, int(np.log1p(price[i]) * 7.0))
            out[6] = int(1000 * np.log1p(t[i] - t[h - 1])) if h > lo else 0
            out[7] = int(1000 * np.log1p(now - t[i]))
            token += 1
    return z, tokens[:token], lens


def block(k, d, split, prior):
    lo, hi = RANGES[split]
    idx, y, end = anchors(d, lo, hi)
    q = d[idx]
    t = q["t"].to_numpy()
    z, seq, length = encode(*(d[c].to_numpy() for c in FEATURES), idx)
    ext = rates(q, prior)
    # Exact ratio for known positive category medians. Missingness has its own indicator.
    ext[:, -2] = np.divide(
        q["price"].to_numpy(),
        ext[:, -3],
        out=np.full(len(q), -1.0, dtype="f"),
        where=ext[:, -3] > 0,
    ).clip(-1, 100)
    z = np.column_stack([z, ext])
    assert z.shape == (len(q), len(NAMES)) and np.isfinite(z).all()
    assert length.sum() == len(seq) and np.array_equal(
        seq[length.cumsum() - 1, 0], q["a"].to_numpy() + 1
    )
    assert (end < hi + H).all()
    if split in ("valid", "test"):
        stem = "jan-7" if split == "test" else "dec-21"
        with np.load(f"data/v3_study/{stem}-{k:02}.npz") as old:
            for key, x in [("y", y), ("t", t), ("end", end)]:
                assert np.array_equal(x, old[key]), (key, k)
            assert np.array_equal(z[:, 0], old["x"][:, -1, 0] - 1)
            if split == "test":
                assert np.array_equal(
                    z[:, 25] > 0, (old["x"][:, -2, 0] == 0) & (old["z"][:, 8] == 0)
                )
    pre = DATA / f"{split}-{k:02}"
    np.save(str(pre) + "-z", z)
    np.save(str(pre) + "-tokens", seq)
    np.savez(
        str(pre) + ".npz",
        y=y,
        t=t,
        end=end,
        length=length.astype("u1"),
        p=q["p"].to_numpy(),
        seq=q["seq"].to_numpy(),
    )
    return len(y), len(seq), int((z[:, 25] > 0).sum())


def build(test=False):
    splits = ["test"] if test else ["train", "valid"]
    priors = {s: lookup("train" if s == "train" else "refresh") for s in splits}
    counts = {s: np.zeros(3, "i8") for s in splits}
    for k in range(64):
        d = add_keys(full(k, test))
        for s in splits:
            counts[s] += block(k, d, s, priors[s])
        if k % 4 == 3:
            print(k, counts, flush=True)
    save(
        RUN / ("test-inputs.json" if test else "development-inputs.json"),
        {
            "inputs": NAMES,
            "token": TOKEN_FIELDS,
            "counts": {s: v.tolist() for s, v in counts.items()},
        },
    )


if __name__ == "__main__":
    build("test" in sys.argv)
