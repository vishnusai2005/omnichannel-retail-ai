"""Exploratory paired uncertainty intervals across whole customer hash buckets."""

from evaluation.run import *


def grouped(name, task):
    m = load(name).to(DEV)
    z, y, _ = infer(m, "test")
    j = int(task == "channel")
    k = 3 if j else 4
    pred = (z[:, 4:] if j else z[:, :4]).argmax(1)
    n = [
        len(np.load(f"data/features/{i:02}/test-labels.npy", mmap_mode="r"))
        for i in range(64)
    ]
    bucket = np.repeat(np.arange(64), n)
    ok = y[:, j] >= 0
    return np.bincount(
        (bucket[ok] * k + y[ok, j]) * k + pred[ok], minlength=64 * k * k
    ).reshape(64, k, k)


def main():
    rng = np.random.default_rng(830)
    draws = rng.multinomial(64, [1 / 64] * 64, 2000)

    def f(c):
        m = np.einsum("db,bij->dij", draws, c)
        return (2 * np.diagonal(m, axis1=1, axis2=2) / (m.sum(1) + m.sum(2))).mean(1)

    out = {}
    for task, models in [
        ("action", ["A-full", "A-order", "A-gru"]),
        ("channel", ["B-full", "B-no_inventory", "B-no_channel"]),
    ]:
        scores = [f(grouped(m, task)) for m in models]
        for name, s in zip(models[1:], scores[1:]):
            out[models[0] + " minus " + name] = np.quantile(
                scores[0] - s, [0.025, 0.5, 0.975]
            ).tolist()
    save("reports/intervals.json", out)


if __name__ == "__main__":
    main()
