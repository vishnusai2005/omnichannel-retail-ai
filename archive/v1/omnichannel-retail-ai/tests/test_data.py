from feature_engineering.build import *


def test_windows():
    t = np.array(
        [0, 1, 2, DAY, 2 * DAY, 12 * DAY, 15 * DAY, 21 * DAY, 28 * DAY, 29 * DAY],
        np.int32,
    )
    n = len(t)
    a = np.arange(n, dtype=np.int32) % 3
    u = np.ones(n, np.int64)

    def go():
        return construct(
            u,
            t,
            a,
            u,
            u,
            u.astype("uint64"),
            np.ones(n),
            u.astype("uint64"),
            np.random.default_rng(7).random((n, 11), dtype=np.float32),
        )

    x, y, ch = go()
    assert y[:, 3].tolist() == [0] * 5 + [1, 2]
    assert y[4, 0] == 3 and y[4, 1] == -1 and y[-1, 0] == 2
    a[1] = 2
    xx, yy, cc = go()
    assert np.array_equal(x[0], xx[0]) and ch[1] == cc[1]
