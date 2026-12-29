import lightgbm as lgb
import numpy as np
from feature_engineering.v4_study import NAMES
from training.v4_common import RUN, features, metadata, save


class Chunk(lgb.Sequence):
    batch_size = 16384

    def __init__(self, k):
        self.data = features("train", k)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return np.ascontiguousarray(self.data[i], dtype="f8")


def main():
    assert not (RUN / "locked.json").exists()
    config = dict(
        objective="multiclass",
        num_class=4,
        metric="multi_logloss",
        learning_rate=0.10,
        num_leaves=63,
        max_bin=63,
        min_data_in_leaf=220,
        feature_fraction=0.76,
        bagging_fraction=0.70,
        bagging_freq=1,
        lambda_l2=4.0,
        cat_smooth=35.0,
        cat_l2=8.0,
        max_cat_threshold=24,
        max_depth=10,
        num_threads=3,
        force_col_wise=True,
        verbosity=1,
        seed=193,
        deterministic=True,
    )
    cat = ["stage", "category", "brand", "prev_action", "prev2_action", "prev3_action"]
    y = np.concatenate([metadata("train", i)[0] for i in range(64)])
    val = np.vstack([features("valid", i) for i in range(1, 64, 2)])
    vy = np.concatenate([metadata("valid", i)[0] for i in range(1, 64, 2)])
    print("Samples", len(y), len(vy), lgb.__version__, flush=True)
    train = lgb.Dataset(
        [Chunk(k) for k in range(64)],
        label=y,
        feature_name=NAMES,
        categorical_feature=cat,
        params=config,
    )
    dev = lgb.Dataset(
        val, label=vy, reference=train, feature_name=NAMES, categorical_feature=cat
    )
    curve = {}

    def snapshot(env):
        if (env.iteration + 1) % 30 == 0:
            env.model.save_model(str(RUN / "gbdt-progress.txt"))

    model = lgb.train(
        config,
        train,
        num_boost_round=200,
        valid_sets=[dev],
        valid_names=["selection"],
        callbacks=[
            lgb.early_stopping(18),
            lgb.log_evaluation(10),
            lgb.record_evaluation(curve),
            snapshot,
        ],
    )
    model.save_model(str(RUN / "gbdt.txt"))
    save(
        RUN / "gbdt.json",
        {
            "params": config,
            "best_iteration": model.best_iteration,
            "history": curve,
            "gain": dict(zip(NAMES, model.feature_importance("gain").tolist())),
        },
    )
    np.save(
        RUN / "gbdt-valid",
        np.vstack(
            [
                model.predict(features("valid", i), num_threads=3).astype("f")
                for i in range(64)
            ]
        ),
    )
    print("GBDT complete", model.best_iteration, flush=True)


if __name__ == "__main__":
    main()
