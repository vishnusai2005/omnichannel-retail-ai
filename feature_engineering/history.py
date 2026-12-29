"""Prefix-only activity across month boundaries. Ignore future outcomes entirely."""

from feature_engineering.prior_month import BASE, SOURCES
from common import DAY, START, Path, read, save
import polars as pl, numpy as np, numba as nb, sys

ROOTS = {
    "nov": Path("data"),
    "dec": Path("data/dec/replay/data"),
    "jan": Path("data/jan/replay/data"),
}
FIELDS = [
    "Seen last month",
    "Prior month days",
    "Prior month views",
    "Prior month carts",
    "Prior month purchases",
    "Gap to previous month visit",
    "Last month cart fraction",
    "Last month purchase fraction",
    "Last month short visits",
    "Prior month item views",
    "Prior month item carts",
    "Prior month item purchases",
    "Prior month category events",
    "Prior month category buys",
    "Prior month same stage",
    "Prior month next cart within hour",
    "Prior month next purchase within hour",
    "Prior month gap over hour",
    "Active days in last week",
    "Events in last week",
    "Carts in last week",
    "Buys in last week",
    "Earlier item views in last day",
    "Earlier item carts in last day",
    "Earlier category in last day",
    "Earlier views in last minute",
    "Earlier views in last hour",
    "Earlier carts in last hour",
    "Other items in last minute",
    "Seconds from last matching view",
    "Last matching view within 5s",
    "Last matching view within 30s",
    "Prior price change on item",
    "Most recent gap at most 2s",
    "Most recent gap at most 5s",
    "Most recent gap over a day",
    "Same visit and same item",
    "Most recent view of different item",
    "Same session after 30 minutes",
    "Previous cart for this item",
]


@nb.njit(cache=True)
def derive(pu, pt, pa, pp, pc, u, t, a, p, c, price, sess, anchor):
    out = np.zeros((len(anchor), 40), np.float32)
    left = 0
    start = 0
    for j, i in enumerate(anchor):
        h = out[j]
        if j == 0 or u[i] != u[anchor[j - 1]]:
            start = i
            while start > 0 and u[start - 1] == u[i]:
                start -= 1
            while left < len(pu) and pu[left] < u[i]:
                left += 1
            right = left
            while right < len(pu) and pu[right] == u[i]:
                right += 1
        if left < right:
            h[0] = 1
            h[5] = np.log1p(t[i] - pt[right - 1]) / 16
            for k in range(left, right):
                if k == left or pt[k] // DAY != pt[k - 1] // DAY:
                    h[1] += 1
                h[2 + pa[k]] += 1
                if pp[k] == p[i]:
                    h[9 + pa[k]] += 1
                if pc[k] == c[i]:
                    h[12] += 1
                    h[13] += int(pa[k] == 2)
                if pa[k] == a[i] and pt[k] < -3600:
                    h[14] += 1
                    if k + 1 == right or pt[k + 1] - pt[k] > 3600:
                        h[17] += 1
                    elif pa[k + 1] == 1:
                        h[15] += 1
                    elif pa[k + 1] == 2:
                        h[16] += 1
                if (k == left or pt[k] - pt[k - 1] > 1800) and (
                    k + 1 == right or pt[k + 1] - pt[k] > 1800
                ):
                    h[8] += 1
            h[6] = h[3] / (right - left)
            h[7] = h[4] / (right - left)
            h[8] /= right - left
            h[15:18] /= 1 + h[14]
            h[1:5] = np.log1p(h[1:5]) / 4
            h[9:15] = np.log1p(h[9:15]) / 3
        if i > start:
            gap = t[i] - t[i - 1]
            h[33] = gap <= 2
            h[34] = gap <= 5
            h[35] = gap > DAY
            h[36] = sess[i] == sess[i - 1] and p[i] == p[i - 1] and gap <= 1800
            h[37] = a[i - 1] == 0 and p[i - 1] != p[i]
            h[38] = sess[i] == sess[i - 1] and gap > 1800
            h[39] = a[i - 1] == 1 and p[i] == p[i - 1]
        h[29] = -1
        prevday = -1
        for k in range(i - 1, start - 1, -1):
            gap = t[i] - t[k]
            if gap > 7 * DAY:
                break
            day = t[k] // DAY
            if day != prevday:
                h[18] += 1
                prevday = day
            h[19] += 1
            h[20] += int(a[k] == 1)
            h[21] += int(a[k] == 2)
            if gap <= DAY:
                h[22] += int(p[i] == p[k] and a[k] == 0)
                h[23] += int(p[i] == p[k] and a[k] == 1)
                h[24] += int(c[i] == c[k])
            if gap <= 3600:
                h[26] += int(a[k] == 0)
                h[27] += int(a[k] == 1)
                if gap <= 60:
                    h[25] += int(a[k] == 0)
                    h[28] += int(p[i] != p[k])
            if h[29] < 0 and p[i] == p[k] and a[k] == 0:
                h[29] = np.log1p(gap) / 13
                h[30] = gap <= 5
                h[31] = gap <= 30
                h[32] = max(-1.0, min(1.0, np.log((price[i] + 1) / (price[k] + 1)) * 5))
        h[18:29] = np.log1p(h[18:29]) / 3
    return out


def build(month):
    root = ROOTS[month]
    folder = BASE / month
    if (folder / "fields.json").exists():
        return
    assert read(folder / "prior.json")["exclusive_end"] == SOURCES[month][1]
    totals = {}
    for k in range(64):
        q = pl.read_parquet(folder / f"prior{k}.parquet").sort(["u", "t", "seq"])
        assert q["t"].max() < 0
        d = (
            pl.read_parquet(
                root / f"processed/{month}/bucket={k}/*.parquet",
                columns=[
                    "user_id",
                    "t",
                    "seq",
                    "product_id",
                    "category_id",
                    "event_type",
                    "price",
                    "user_session",
                ],
            )
            .filter(pl.col("t") < START + 23 * DAY)
            .sort(["user_id", "t", "seq"])
        )
        u, t, p, c, price = [
            d[x].to_numpy()
            for x in ["user_id", "t", "product_id", "category_id", "price"]
        ]
        t = t - START
        a = (
            d["event_type"]
            .replace_strict(
                {"view": 0, "cart": 1, "purchase": 2}, return_dtype=pl.Int32
            )
            .to_numpy()
        )
        sess = d["user_session"].hash(seed=91).to_numpy()
        assert t.min() >= 0
        base = (
            d.select(
                "user_id", ((pl.col("t") - START) // DAY).alias("day"), "event_type"
            )
            .with_row_index()
            .filter(pl.col("day").is_in([12, 13, 21, 22]))
            .unique(["user_id", "day", "event_type"], keep="first", maintain_order=True)
        )
        for split, lo in [("val", 12), ("test", 21)]:
            if month == "jan" and split != "test":
                continue
            idx = (
                base.filter(pl.col("day").is_between(lo, lo + 1))["index"]
                .to_numpy()
                .astype("i8")
            )
            f = root / f"features/{k:02}"
            x = np.load(f / (split + ".npy"), mmap_mode="r")[:, -1]
            assert np.array_equal(x[:, 0], 1 + a[idx]) and np.array_equal(
                x[:, 1], (1 + p[idx] % 4096).astype("f2")
            )
            assert np.array_equal(
                t[idx], np.load(f / (split + "-labels.npy"), mmap_mode="r")[:, 1]
            )
            z = derive(
                *(q[key].to_numpy() for key in ["u", "t", "a", "p", "c"]),
                u,
                t,
                a,
                p,
                c,
                price,
                sess,
                idx,
            ).astype("f2")
            assert z.shape == (len(idx), len(FIELDS)) and np.isfinite(z).all()
            np.save(folder / f"{k:02}-{split}.npy", z)
            n = totals.setdefault(split, [0, 0, 0])
            n[0] += len(idx)
            n[1] += int((z[:, 0] > 0).sum())
            n[2] += int((z[:, 9:12].sum(1) > 0).sum())
        if k % 8 == 0:
            print(month, k, totals)
    save(folder / "fields.json", dict(fields=FIELDS, coverage=totals))


if __name__ == "__main__":
    for month in sys.argv[1:]:
        build(month)
