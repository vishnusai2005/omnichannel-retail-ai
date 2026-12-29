"""Import the native JSON logs into a local-only MLflow experiment."""

from common import *
import os, hashlib

os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"
os.environ["MLFLOW_TRACKING_URI"] = "sqlite:///experiments/mlflow.db"
os.environ["MLFLOW_REGISTRY_URI"] = os.environ["MLFLOW_TRACKING_URI"]
import mlflow


def main():
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    if not mlflow.get_experiment_by_name("November history study"):
        mlflow.create_experiment(
            "November history study",
            artifact_location=Path("experiments/artifacts").resolve().as_uri(),
        )
    experiment = mlflow.set_experiment("November history study")
    ids = {}
    for item in read("reports/metrics.json"):
        name = item["name"]
        ck = Path(
            "checkpoints/"
            + name
            + (".pt" if Path("checkpoints/" + name + ".pt").exists() else ".json")
        )
        digest = hashlib.sha256(ck.read_bytes()).hexdigest()
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=f"tags.sha256 = '{digest}' AND tags.variant = '{name}'",
            output_format="list",
        )
        if runs:
            ids[name] = runs[0].info.run_id
            continue
        with mlflow.start_run(
            run_name=name,
            tags={
                "variant": name,
                "sha256": digest,
                "context": "simulated" if name[0] == "B" else "observed",
            },
        ) as run:
            ids[name] = run.info.run_id
            mlflow.log_params(
                dict(
                    seed=317 if "-v" in name else 21,
                    horizon_days=7,
                    training_rows=1378697,
                    history=K,
                )
            )
            path = Path("experiments/" + name + ".json")
            if path.exists():
                for epoch in read(path):
                    mlflow.log_metrics(
                        {k: v for k, v in epoch.items() if isinstance(v, (float, int))},
                        step=epoch["epoch"],
                    )
            for h in ["action", "channel"]:
                if h in item:
                    mlflow.log_metrics(
                        {
                            "test_" + h + "_" + k: v
                            for k, v in item[h].items()
                            if isinstance(v, (float, int))
                        }
                    )
            if "switch" in item:
                mlflow.log_metrics(
                    {"test_f1_" + k: v["f1"] for k, v in item["switch"].items()}
                )
            if "switch" in item:
                mlflow.log_metrics(
                    {
                        "switch_ap": item["switch"]["all"]["ap"],
                        "store_ap": item["switch"]["online_store"]["ap"],
                    }
                )
            mlflow.log_artifact(str(ck))
            mlflow.log_artifact("reports/" + name + ".json")
    save("experiments/run_ids.json", ids)


if __name__ == "__main__":
    main()
