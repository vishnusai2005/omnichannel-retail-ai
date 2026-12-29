"""Build a private, portable demonstration archive without the raw event file."""

from pathlib import Path
import json, hashlib
from zipfile import ZipFile, ZIP_DEFLATED

root = Path.cwd()
dest = root.parent / "Journey-Lab-demo.zip"
retail_weights = {
    f"experiments/retail/{store}/{model}.pt"
    for store in ["cosmetics", "ga4"]
    for model in ["Core", "Context", "GRU", "Order"]
}
with ZipFile(dest, "w", ZIP_DEFLATED, compresslevel=5) as z:
    for section in [
        "backend",
        "database",
        "docs",
        "evaluation",
        "feature_engineering",
        "models",
        "reports",
        "scripts",
        "spark_jobs",
        "tests",
        "training",
        "frontend",
        "checkpoints",
        "experiments",
        "data",
    ]:
        for f in Path(section).rglob("*"):
            if not f.is_file() or set(f.parts) & {
                "__pycache__",
                "node_modules",
                "dist",
                ".DS_Store",
                "artifacts",
                "__MACOSX",
            }:
                continue
            if section == "data" and f.parts[1] != "features":
                continue
            if section == "data" and f.name not in [
                "gallery.json",
                "gallery-v2.json",
                "gallery-v4.json",
                "gallery-v6.json",
            ]:
                continue
            if (
                section == "experiments"
                and f.as_posix()
                not in {
                    *retail_weights,
                    "experiments/refit/Transformer.pt",
                    "experiments/refit/GRU.pt",
                    "experiments/history/Control.pt",
                    "experiments/history/Expanded.pt",
                }
                and (
                    f.suffix != ".json"
                    and f.name not in ("training.log", "plan.md", "dec.sha256")
                    or f.name == "run_ids.json"
                )
            ):
                continue
            if section == "checkpoints" and f.suffix in {".state", ".npz"}:
                continue
            z.write(f, root.name + "/" + str(f))
    for f in root.iterdir():
        if f.is_file() and f.name not in [".env", ".DS_Store"]:
            z.write(f, root.name + "/" + f.name)
with ZipFile(dest) as z:
    assert z.testzip() is None
    assert len([n for n in z.namelist() if n.endswith("/gallery.json")]) == 64
    for entry in [
        "data/features/gallery-v4.json",
        "data/features/gallery-v6.json",
        "reports/outcomes.json",
        "reports/transfer.csv",
        "reports/transfer.json",
        "reports/cases.json",
        "experiments/transfer/frozen.json",
        "experiments/transfer/dec.sha256",
        "reports/verified.json",
        "experiments/v6/locked.json",
        "checkpoints/A-v4.pt",
        "checkpoints/B-v4.pt",
        "checkpoints/A-v6.pt",
        "checkpoints/B-v6.pt",
        *retail_weights,
        "experiments/retail/locked.json",
        "experiments/retail/plan.md",
        "reports/retail.json",
        "reports/retail_diagnostics.json",
        "reports/retail_availability.json",
        "reports/retail.csv",
        "docs/retail.pdf",
        "scripts/retail.sh",
        "experiments/history/lock.json",
        "experiments/history/Control.pt",
        "experiments/history/Expanded.pt",
        "reports/history.json",
        "reports/history_features.json",
        "reports/history.csv",
        "reports/history_diagnostics.json",
        "docs/history/retail_signals.csv",
        "docs/january.pdf",
        "docs/updated.pdf",
        "reports/refit.csv",
        "reports/refit.json",
        "experiments/refit/lock.json",
        "experiments/refit/Transformer.pt",
        "experiments/refit/GRU.pt",
        "docs/paper.pdf",
        "docs/report.pdf",
        "docs/presentation.pdf",
        "Start Journey Lab.command",
    ]:
        assert z.read(root.name + "/" + entry) == Path(entry).read_bytes()
    assert not any(
        n.endswith(
            (
                ".parquet",
                ".npy",
                ".npz",
                "2019-Nov.csv",
                "2019-Dec.csv.gz",
                ".env",
                ".state",
            )
        )
        for n in z.namelist()
    )
    for n, h in json.loads(z.read(root.name + "/reports/verified.json"))[
        "checkpoints"
    ].items():
        ck = Path("checkpoints", n + ".pt")
        if not ck.exists():
            ck = ck.with_suffix(".json")
        assert hashlib.sha256(z.read(root.name + "/" + str(ck))).hexdigest() == h
    lock = json.loads(z.read(root.name + "/experiments/retail/locked.json"))
    for name, expected in lock["files"].items():
        assert hashlib.sha256(z.read(root.name + "/" + name)).hexdigest() == expected
    for file in retail_weights:
        path = Path(file)
        record = lock["stores"][path.parent.name]["models"][path.stem]
        assert (
            hashlib.sha256(z.read(root.name + "/" + file)).hexdigest()
            == record["sha256"]
        )
    assert not any("events.zip" in n for n in z.namelist())
    print("Archive verified", len(z.namelist()), dest.stat().st_size)
