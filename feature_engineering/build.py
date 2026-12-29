"""Chronological bucket processing. No state shared across customers."""

from common import *
import numpy as np, polars as pl, numba as nb, collections, time, hashlib


@nb.njit(cache=True)
def construct(u, t, a, p, c, b, price, sess, rand, first_weekday=4):
    n = len(t)
    ch = np.zeros(n, np.int32)
    # Pre-count eligible decision points for bounded allocations
    count = 0
    last = np.full(3, -1)
    for i in range(n):
        if i == 0 or u[i] != u[i - 1]:
            last[:] = -1
        d = t[i] // DAY
        if (d < 5 or 12 <= d < 14 or 21 <= d < 23) and last[a[i]] != d:
            count += 1
            last[a[i]] = d
    x = np.zeros((count, K, 35), np.float32)
    y = np.zeros((count, 7), np.int64)
    last[:] = -1
    m = 0
    ring = np.zeros((K, 35), np.float32)
    for i in range(n):
        h = ring[i % K]
        d = t[i] // DAY
        if i == 0 or u[i] != u[i - 1]:
            start = i
            begin = i
            visits = 1
            spend = 0.0
            total = 0.0
            aband = 0
            sw = 0
            cart = False
            bought = False
            freq = np.zeros(3, np.int64)
            last[:] = -1
            dist = 1 + int(rand[i, 0] * 18)
            prev = 0 if rand[i, 1] < 0.55 else (1 if rand[i, 1] < 0.94 else 2)
            gap = 0
        else:
            gap = t[i] - t[i - 1]
            if gap > 1800 or sess[i] != sess[i - 1]:
                begin = i
                visits += 1
                if cart and not bought:
                    aband += 1
                cart = False
                bought = False
            old = ring[(i - 1) % K]
            # No future or current action used to draw channel
            s = (
                0.03
                + 0.28 * old[13] * (old[12] > 0)
                + 0.17 * old[14]
                + 0.23 * old[16] * old[17]
            )
            stay = 0.52 if prev != 2 else 0.40
            r = rand[i, 1]
            nxt = (
                prev
                if r < stay
                else (2 if rand[i, 2] < s else (0 if rand[i, 3] < 0.54 else 1))
            )
            if nxt != prev:
                sw += 1
            prev = nxt
        ch[i] = prev
        total += price[i]
        freq[a[i]] += 1
        if a[i] == 1:
            cart = True
        if a[i] == 2:
            spend += price[i]
            bought = True
        size = i - start + 1
        h[0] = a[i] + 1
        h[1] = 1 + p[i] % 4096
        h[2] = 1 + c[i] % 512
        h[3] = 1 + b[i] % 1024
        h[4] = prev + 1
        h[5] = np.log1p(price[i]) / 8
        h[6] = np.log1p(gap) / 13
        h[7] = np.sin(t[i] * 2 * np.pi / DAY)
        h[8] = np.cos(t[i] * 2 * np.pi / DAY)
        h[9] = ((d + first_weekday) % 7) / 6
        h[10] = ((d + first_weekday) % 7) >= 5
        h[11] = np.log1p(t[i] - t[begin]) / 10
        h[12] = (1 + int(rand[i, 4] * 20)) / 20 if rand[i, 5] < 0.72 else 0.0
        h[13] = dist <= 12 and rand[i, 6] < 0.9
        h[14] = h[13] > 0 and h[12] > 0 and rand[i, 7] < 0.76
        h[15] = dist / 20
        h[16] = (1 + int(rand[i, 8] * 6)) / 6 if rand[i, 9] < 0.38 else 0.0
        h[17] = rand[i, 10] < 0.63
        h[18] = np.log1p(size) / 6
        for j in range(3):
            h[19 + j] = np.log1p(freq[j]) / 5
        h[22] = np.log1p(visits) / 4
        h[23] = np.log1p(spend) / 9
        h[24] = np.log1p(spend / max(1, freq[2])) / 8
        h[25] = freq[2] / size
        h[26] = aband / visits
        h[27:30] = 0.0
        h[31] = 0.0
        for j in range(max(start, i - 7), i):
            h[27] += (p[j] == p[i]) / 7
            h[28] += (c[j] == c[i]) / 7
            h[29] += (b[j] == b[i] and b[i] != 0) / 7
            h[31] += (a[j] == 1) / 7
        h[30] = min(4.0, price[i] * size / max(1.0, total)) / 4
        h[32] = np.log1p(t[i] - t[start]) / 15
        h[33] = d / 30
        h[34] = sw / size
        if (d < 5 or 12 <= d < 14 or 21 <= d < 23) and last[a[i]] != d:
            last[a[i]] = d
            split = 0 if d < 5 else (1 if d < 14 else 2)
            for j in range(min(size, K)):
                x[m, K - 1 - j] = ring[(i - j) % K]
            y[m, 0] = 3
            y[m, 1] = -1
            y[m, 2] = prev
            y[m, 3] = split
            y[m, 4] = i
            y[m, 5] = t[i]
            y[m, 6] = t[i] + H
            m += 1
    for j in range(m):
        i = y[j, 4]
        if i + 1 < n and u[i + 1] == u[i] and t[i + 1] - t[i] <= H:
            y[j, 0] = a[i + 1]
            y[j, 1] = ch[i + 1]
            y[j, 6] = t[i + 1]
        assert y[j, 6] < (12 if y[j, 3] == 0 else (21 if y[j, 3] == 1 else 30)) * DAY
    return x, y, ch


SIM = [4, 12, 13, 14, 15, 16, 17, 34]


def hist(v, bins):
    return np.histogram(v, bins)[0].tolist()


def counts(series):
    return {str(k or "Unknown"): v for k, v in series.value_counts().iter_rows()}


def process(k):
    out = Path(f"data/features/{k:02}")
    out.mkdir(exist_ok=True)
    if (out / "stats.json").exists():
        return
    df = pl.read_parquet(
        f"data/processed/nov/bucket={k}/*.parquet", hive_partitioning=False
    )
    stats = dict(
        raw=len(df),
        missing=df.null_count().row(0, named=True),
        types=counts(df["event_type"]),
    )
    assert set(stats["types"]) <= set(["view", "cart", "purchase"])
    df = df.filter(
        ~pl.col("corrupt"),
        pl.col("t").is_between(START, START + 30 * DAY - 1),
        pl.col("price").is_finite(),
        pl.col("price") >= 0,
        pl.col("user_id") > 0,
        pl.col("product_id") > 0,
        pl.col("category_id") > 0,
    )
    stats["valid"] = len(df)
    stats["duplicates"] = len(df) - df.drop("seq").hash_rows().n_unique()
    stats["brands"] = counts(df["brand"])
    stats["categories"] = counts(df["category_code"])
    np.save(out / "products", df["product_id"].unique().to_numpy())
    # Fixed hashing and log transforms need no fitted vocabulary or moments.
    u, t, p, c = [
        df[s].to_numpy() for s in ["user_id", "t", "product_id", "category_id"]
    ]
    t = t - START
    a = (
        df["event_type"]
        .replace_strict({"view": 0, "cart": 1, "purchase": 2}, return_dtype=pl.Int32)
        .to_numpy()
    )
    b = (df["brand"].hash(seed=71) % 2147483647).fill_null(0).to_numpy()
    b = np.where(df["brand"].is_null().to_numpy(), 0, b)
    price = df["price"].to_numpy()
    sess = df["user_session"].hash(seed=91).to_numpy()
    new = np.r_[True, u[1:] != u[:-1]]
    gap = np.diff(t, prepend=t[0])
    assert np.all(u[1:] >= u[:-1]) and np.all(gap[~new] >= 0)
    vs = new | (gap > 1800) | np.r_[False, sess[1:] != sess[:-1]]
    idx = np.flatnonzero(new)
    length = np.diff(np.r_[idx, len(t)])
    buys = np.add.reduceat((a == 2).astype(int), idx)
    carts = np.add.reduceat((a == 1).astype(int), idx)
    vi = np.flatnonzero(vs)
    vc = np.maximum.reduceat(a == 1, vi)
    vp = np.maximum.reduceat(a == 2, vi)
    stats.update(
        customers=len(idx),
        sessions=int(vs.sum()),
        sessions_cart=int(vc.sum()),
        abandoned=int((vc & ~vp).sum()),
        buyers=int((buys > 0).sum()),
        repeat=int((buys > 1).sum()),
        retained=int((t[idx + length - 1] // DAY > t[idx] // DAY).sum()),
        cart_users=int((carts > 0).sum()),
        views_users=int(np.maximum.reduceat(a == 0, idx).sum()),
        first=int(t.min()),
        last=int(t.max()),
        ties=int((gap[~new] == 0).sum()),
        daily=np.bincount(t // DAY, minlength=30).tolist(),
        hourly=np.bincount(t // 3600 % 24, minlength=24).tolist(),
        lengths=hist(length, [1, 2, 5, 10, 20, 50, 100, np.inf]),
        prices=hist(price, [0, 10, 50, 100, 250, 500, 1000, np.inf]),
        gaps=hist(gap[~new], [0, 1, 60, 600, 1800, 86400, 604800, np.inf]),
        transitions=np.bincount((a[:-1] * 3 + a[1:])[~new[1:]], minlength=9).tolist(),
    )
    r = np.random.default_rng(5800 + k).random((len(u), 11), dtype=np.float32)
    x, y, ch = construct(u, t, a, p, c, b, price, sess, r)
    stats["splits"] = {}
    demo = []
    for j, split in enumerate(SPLITS):
        mask = y[:, 3] == j
        z = x[mask]
        stats["splits"][split] = np.bincount(y[mask, 0], minlength=4).tolist()
        np.save(f"data/simulated/{k:02}-{split}", z[:, :, SIM].astype("f2"))
        z[:, :, SIM] = 0
        np.save(out / split, z.astype("f2"))
        np.save(out / (split + "-labels"), y[mask][:, [0, 5, 6]])
        np.save(f"data/simulated/{k:02}-{split}-labels", y[mask, 1:3].astype("i1"))
    # A bounded serving gallery only. No filtering of the training/evaluation cohorts.
    used = set()
    for m in np.flatnonzero((y[:, 3] == 2) & (x[:, 0, 0] > 0)):
        i = y[m, 4]
        if u[i] in used:
            continue
        used.add(u[i])
        key = hashlib.blake2b(
            str(u[i]).encode(), digest_size=6, person=b"Nov19"
        ).hexdigest()
        timeline = []
        for l in range(i - K + 1, i + 1):
            timeline.append(
                dict(
                    time=int(t[l] + START),
                    action=int(a[l]),
                    product=int(p[l]),
                    brand=df["brand"][int(l)],
                    category=df["category_code"][int(l)],
                    price=float(price[l]),
                    channel=int(ch[l]),
                    session=int(vs[i - K + 1 : l + 1].sum()),
                )
            )
        demo.append(
            dict(id=key, events=timeline, x=x[m].tolist(), store=1 + int(u[i] % 12))
        )
        if len(demo) == 12:
            break
    save(out / "gallery.json", demo)
    save(out / "stats.json", stats)


def aggregate():
    sums = collections.Counter()
    arrays = {}
    maps = collections.defaultdict(collections.Counter)
    products = set()
    times = []
    splits = np.zeros((3, 4), int)
    for out in sorted(Path("data/features").glob("[0-9][0-9]")):
        stats = read(out / "stats.json")
        for j, s in enumerate(SPLITS):
            splits[j] += stats["splits"][s]
        times.append((stats.pop("first"), stats.pop("last")))
        del stats["splits"]
        for key, val in stats.items():
            if isinstance(val, dict):
                maps[key].update(val)
            elif isinstance(val, list):
                arrays[key] = arrays.get(key, 0) + np.array(val)
            else:
                sums[key] += val
        products.update(np.load(out / "products.npy").tolist())
    assert (
        len(times) == 64
        and min(t[0] for t in times) == 0
        and max(t[1] for t in times) == 30 * DAY - 1
    )
    result = dict(
        **sums,
        **{k: v.tolist() for k, v in arrays.items()},
        **maps,
        products=len(products),
        splits=dict(zip(SPLITS, splits.tolist())),
        start=START,
        end=START + 30 * DAY - 1,
    )
    save("reports/audit.json", result)
    print(sums, splits, flush=True)


if __name__ == "__main__":
    for k in range(64):
        before = time.time()
        process(k)
        print(k, round(time.time() - before, 2), flush=True)
    aggregate()
