"""Strictly prior contexts. Core tokens stay compatible with the A-v6 input layout."""

import sys
from datetime import date

import numba as nb
import numpy as np
import polars as pl

from common import read, save
from feature_engineering.retail_import import ROOT, TYPES

DAY = 86_400_000_000
H = 7 * DAY


def utc(day):
    return (date.fromisoformat(day) - date(1970, 1, 1)).days * DAY


DATES = {
    "ga4": [
        ("2020-11-02", "2020-12-04"),
        ("2020-12-11", "2020-12-23"),
        ("2021-01-01", "2021-01-24"),
    ],
    "cosmetics": [
        ("2019-11-01", "2019-12-16"),
        ("2019-12-24", "2020-01-15"),
        ("2020-02-01", "2020-02-22"),
    ],
}
SPLIT = ["train", "validation", "test"]
COLUMNS = [
    "u",
    "t",
    "a",
    "sid",
    "item",
    "cat",
    "price",
    "device",
    "medium",
    "source",
    "ms",
    "qty",
]
BASIC = [
    "Prior " + s
    for s in [
        "views",
        "adds",
        "orders",
        "active days",
        "visits",
        "events",
        "time span",
        "last gap",
        "cart gap",
        "buy gap",
        "visit events",
        "visit carts",
        "visit purchases",
        "same item",
        "same category",
        "item views",
        "item carts",
        "item purchases",
        "events last minute",
        "events last hour",
        "events last day",
        "cart rate",
        "purchase rate",
        "same visit",
    ]
]
EXTENDED = [scope + " " + n for scope in ("Earlier", "Last 30 min") for n in TYPES[3:]]
SPECIAL = {
    "ga4": [
        "Desktop",
        "Mobile",
        "Tablet",
        "Organic",
        "Referral",
        "Paid search",
        "Direct source",
        "Google source",
        "Previous 30 min engagement",
        "Earlier added units in 30 min",
    ],
    "cosmetics": [
        "Prior removal gap",
        "Latest event removal",
        "Removal within minute",
        "Removals within hour",
        "Same item removed",
        "Same category removed",
        "Removed in session",
        "Adds minus removals since last purchase, clipped",
        "Removals since purchase",
        "Prior removed to added ratio",
    ],
}


def acquire(name, k):
    return pl.read_parquet(ROOT / name / f"raw{k}.parquet").sort(["u", "t", "seq"])


def anchors(df, dates):
    u, t, a = [df[c].to_numpy() for c in ["u", "t", "a"]]
    core = np.flatnonzero(a < 3)
    user, stamp, act = u[core], t[core], a[core]
    # day, type and shopper uniquely identify a decision
    go = (
        pl.DataFrame({"u": user, "day": stamp // DAY, "event": act})
        .with_row_index("i")
        .unique(["u", "day", "event"], keep="first", maintain_order=True)["i"]
        .to_numpy()
        .astype("i8")
    )
    permitted = np.zeros(len(go), bool)
    for lo, hi in dates:
        permitted |= (stamp[go] >= utc(lo)) & (stamp[go] < utc(hi))
    go = go[permitted]
    idx = core[go]
    first = np.flatnonzero(
        np.r_[True, (user[1:] != user[:-1]) | (stamp[1:] != stamp[:-1])]
    )
    next_group = np.r_[first[1:], len(core)]
    group = np.searchsorted(first, go, side="right") - 1
    later = next_group[group]

    def outcome(pos):
        safe = np.minimum(pos, len(core) - 1)
        ok = (
            (pos < len(core))
            & (user[safe] == user[go])
            & (stamp[safe] <= stamp[go] + H)
        )
        return np.where(ok, act[safe], 3), np.where(ok, stamp[safe], stamp[go] + H)

    y, end = outcome(later)
    orig, _ = outcome(go + 1)
    tied = later - go > 1
    next_ambiguous = (np.r_[np.diff(np.r_[first, len(core)]) > 1, False][group + 1]) & (
        y != 3
    )
    any_tie = (next_group[group] - first[group] > 1) | next_ambiguous
    assert np.all(end > stamp[go])
    return idx, y, end, orig, tied, any_tie


@nb.njit(cache=True)
def encode(u, t, a, sid, item, cat, price, device, medium, source, ms, qty, idx, ga):
    x = np.zeros((len(idx), 8, 35), np.float32)
    z = np.zeros((len(idx), 64), np.float32)
    ring = np.zeros((8, 35), np.float32)
    hist = np.zeros(18, np.int64)
    prev = np.zeros(18, np.int64)
    j = 0
    i = 0
    while i < len(u):
        if i == 0 or u[i] != u[i - 1]:
            start = i
            hist[:] = 0
            prev[:] = -1
            ring[:] = 0
            size = days = visits = 0
            last = -1
            first_core = -1
            carted = removed = 0
            vst = i
        end = i + 1
        while end < len(u) and u[end] == u[i] and t[end] == t[i]:
            end += 1
        # No peer event at the current timestamp contributes to the anchor.
        while j < len(idx) and idx[j] < end:
            k = idx[j]
            assert i <= k
            f = z[j]
            for r in range(min(7, size)):
                x[j, 6 - r] = ring[(size - r - 1) % 8]
            row = x[j, 7]
            row[0] = a[k] + 1
            if not ga:
                row[1] = item[k] % 4096 + 1
                row[2] = cat[k] % 512 + 1
                row[5] = np.log1p(max(0.0, price[k])) / 8
            phase = 2 * np.pi * (t[k] % DAY) / DAY
            row[7] = np.sin(phase)
            row[8] = np.cos(phase)
            same = last >= 0 and sid[last] == sid[k] and t[k] - t[last] <= 1800_000_000
            if last >= 0:
                row[6] = np.log1p((t[k] - t[last]) / 1e6) / 14
                if same:
                    row[11] = np.log1p((t[k] - t[vst]) / 1e6) / 10
            row[18] = np.log1p(size + 1) / 6
            for q in range(3):
                row[19 + q] = np.log1p(hist[q] + int(a[k] == q)) / 5
                f[q] = np.log1p(hist[q]) / 4
            f[3] = np.log1p(days) / 3
            f[4] = np.log1p(visits) / 4
            f[5] = np.log1p(size) / 5
            f[6] = (
                np.log1p((t[k] - t[first_core]) / 1e6) / 15 if first_core >= 0 else -1
            )
            f[7] = row[6] if last >= 0 else -1
            for q in range(1, 3):
                f[7 + q] = (
                    np.log1p((t[k] - t[prev[q]]) / 1e6) / 15 if prev[q] >= 0 else -1
                )
            f[13] = not ga and last >= 0 and item[k] == item[last]
            f[14] = not ga and last >= 0 and cat[k] == cat[last]
            f[21] = hist[1] / max(1, size)
            f[22] = hist[2] / max(1, size)
            f[23] = same
            for q in range(3, 18):
                f[21 + q] = np.log1p(hist[q]) / 4
            if ga:
                for q in range(1, 4):
                    f[53 + q] = device[k] == q
                    f[56 + q] = medium[k] == q
                f[60] = source[k] == 2
                f[61] = source[k] == 1
            else:
                f[54] = (
                    np.log1p((t[k] - t[prev[16]]) / 1e6) / 15 if prev[16] >= 0 else -1
                )
                f[55] = i > start and a[i - 1] == 16
                f[56] = prev[16] >= 0 and t[k] - t[prev[16]] <= 60_000_000
                f[61] = np.log1p(max(0, carted - removed)) / 4
                f[62] = np.log1p(removed) / 4
                f[63] = min(2.0, hist[16] / max(1, hist[1]))
            for r in range(i - 1, start - 1, -1):
                gap = t[k] - t[r]
                if gap > DAY:
                    break
                code = a[r]
                if gap <= 1800_000_000:
                    if code >= 3:
                        f[36 + code] += 1
                    if ga:
                        f[62] += max(0.0, ms[r]) / 1000
                        if code == 1:
                            f[63] += max(0.0, qty[r])
                if code < 3:
                    if same and r >= vst:
                        f[10] += 1
                        if code > 0:
                            f[10 + code] += 1
                    if not ga and item[k] == item[r]:
                        f[15 + code] += 1
                    f[18] += int(gap <= 60_000_000)
                    f[19] += int(gap <= 3600_000_000)
                    f[20] += 1
                elif code == 16:
                    f[57] += int(gap <= 3600_000_000)
                    f[58] += int(item[k] == item[r])
                    f[59] += int(cat[k] == cat[r])
                    f[60] += int(sid[k] == sid[r] and gap <= 1800_000_000)
            for r in range(10, 13):
                f[r] = np.log1p(f[r]) / 3
            for r in range(15, 21):
                f[r] = np.log1p(f[r]) / 3
            for r in range(39, 54):
                f[r] = np.log1p(f[r]) / 3
            if ga:
                f[62] = np.log1p(f[62]) / 7
                f[63] = np.log1p(f[63]) / 3
            else:
                for r in range(57, 61):
                    f[r] = np.log1p(f[r]) / 3
            j += 1
        for k in range(i, end):
            code = a[k]
            hist[code] += 1
            prev[code] = k
            if code == 1:
                carted += 1
            if code == 16:
                removed += 1
            if code == 2:
                carted = removed = 0
            if code >= 3:
                continue
            if first_core < 0:
                first_core = k
            row = ring[size % 8]
            row[:] = 0
            row[0] = code + 1
            if not ga:
                row[1] = item[k] % 4096 + 1
                row[2] = cat[k] % 512 + 1
                row[5] = np.log1p(max(0.0, price[k])) / 8
            if last < 0 or t[last] // DAY != t[k] // DAY:
                days += 1
            if last < 0 or sid[last] != sid[k] or t[k] - t[last] > 1800_000_000:
                visits += 1
                vst = k
            if last >= 0:
                row[6] = np.log1p((t[k] - t[last]) / 1e6) / 14
            phase = 2 * np.pi * (t[k] % DAY) / DAY
            row[7] = np.sin(phase)
            row[8] = np.cos(phase)
            row[11] = np.log1p((t[k] - t[vst]) / 1e6) / 10
            row[18] = np.log1p(size + 1) / 6
            for q in range(3):
                row[19 + q] = np.log1p(hist[q]) / 5
            last = k
            size += 1
        i = end
    assert j == len(idx)
    return x, z


def build(name):
    root = ROOT / name
    audit = read(root / "audit.json")
    dates = DATES[name]
    assert utc(dates[-1][1]) + H <= (audit["last"] + 1) * DAY
    assert all(utc(dates[i][1]) + H <= utc(dates[i + 1][0]) for i in range(2))
    counts = {s: 0 for s in SPLIT}
    users = 0
    for k in range(32):
        d = acquire(name, k)
        users += d["u"].n_unique()
        idx, y, end, orig, tied, amb = anchors(d, dates)
        args = [d[col].to_numpy() for col in COLUMNS]
        x, z = encode(*args, idx, name == "ga4")
        assert np.isfinite(x).all() and np.isfinite(z).all()
        t = args[1][idx]
        assert np.array_equal(x[:, -1, 0], args[2][idx] + 1)
        for s, (lo, hi) in zip(SPLIT, dates):
            m = (t >= utc(lo)) & (t < utc(hi))
            assert np.all(end[m] < utc(hi) + H)
            np.savez(
                root / f"{s}-{k}.npz",
                x=x[m].astype("f2"),
                z=z[m].astype("f2"),
                y=y[m],
                t=t[m],
                end=end[m],
                u=args[0][idx[m]],
                original=orig[m],
                same=tied[m],
                ambiguous=amb[m],
            )
            counts[s] += int(m.sum())
        if k % 8 == 0:
            print(name, k, counts)
    save(
        root / "features.json",
        dict(
            users=users,
            counts=counts,
            fields=BASIC + EXTENDED + SPECIAL[name],
            dates=dates,
        ),
    )
    print(name, counts, users)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        build(name)
