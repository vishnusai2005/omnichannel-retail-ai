"""Score preprocessed eight-token V3 inputs using the frozen January-test rule."""

import numpy as np
import torch

from evaluation.v3_study import predict_labels, restore
from feature_engineering.v3_study import OUT
from training.v3_study import get_batch


@torch.no_grad()
def predict_action(tokens, context):
    x = np.asarray(tokens, dtype="f")
    z = np.asarray(context, dtype="f")
    if x.ndim != 3 or x.shape[1:] != (8, 35) or z.shape != (len(x), 16) or not len(x):
        raise ValueError("Expected N by 8 by 35 tokens and N by 16 context fields.")
    if not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError("Non-finite input")
    cat = x[:, :, :4]
    if (
        not np.all(cat == np.floor(cat))
        or np.any(cat < 0)
        or np.any(cat > [3, 4096, 512, 1024])
    ):
        raise ValueError("Invalid action, product, category or brand code")
    if not np.all(x[:, -1, 0] >= 1):
        raise ValueError("An observed current action is required")
    model, cfg, info = restore()
    d = {"x": x, "product": x[:, :, 1].astype("u2"), "z": z, "legacy": z}
    logits = np.concatenate(
        [
            model(*get_batch(d, slice(i, i + 8192), cfg)).cpu().numpy()
            for i in range(0, len(x), 8192)
        ]
    )
    raw, chosen = predict_labels(logits, x[:, -1, 0].astype(int) - 1, info)
    return logits, raw, chosen


if __name__ == "__main__":
    from common import ACTIONS

    with np.load(OUT / "jan-7-00.npz") as rows:
        x = rows["x"][:8].astype("f")
        x[:, :, 1] = rows["product"][:8]
        logits, raw, chosen = predict_action(x, rows["z"][:8])
        print([ACTIONS[i] for i in chosen])
