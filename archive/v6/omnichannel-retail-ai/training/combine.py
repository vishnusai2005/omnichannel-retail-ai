"""Combine a frozen action encoder with a training-only fitted transition component."""

from common import *
from models.horizon import factory
from training.pool import counts, refine
from training.revised import load_model, tensor_save
import time, torch, sys


def combine(source, name, tab):
    path = Path("experiments/v6/" + name + ".refit.json")
    if path.exists():
        return
    start = time.monotonic()
    m = factory(name)
    a = load_model(source)
    assert len(a.extra) == 64 and not a.sim
    state = {k: v for k, v in a.state_dict().items() if k != "mask"}
    missing = m.load_state_dict(state, strict=False)
    assert (
        set(missing.missing_keys) == {"mask", "transitions"}
        and not missing.unexpected_keys
    )
    tensor_save(m.state_dict(), "checkpoints/" + name + ".pt")
    r = refine(name, tab)
    save(path, dict(**r, source=source, seconds=time.monotonic() - start))


if __name__ == "__main__":
    chosen = sys.argv[1]
    tab = counts()
    for suffix in [
        "",
        "_gru",
        "_inventory",
        "_promo",
        "_channel",
        "_behavior",
        "_time",
        "_profiles",
        "_identity",
    ]:
        source = (
            "A-"
            + chosen
            + ("" if suffix in ["_inventory", "_promo", "_channel"] else suffix)
        )
        if Path("checkpoints/" + source + ".pt").exists():
            combine(source, "B-" + chosen + suffix, tab)
