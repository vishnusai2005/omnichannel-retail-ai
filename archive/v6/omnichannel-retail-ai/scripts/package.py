"""Build a private, portable demonstration archive without the raw event file."""

from pathlib import Path
import json, hashlib
from zipfile import ZipFile, ZIP_DEFLATED

root = Path.cwd()
dest = root.parent / "Journey-Lab-demo.zip"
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
            if section == "data" and f.name not in [
                "gallery.json",
                "gallery-v2.json",
                "gallery-v4.json",
                "gallery-v6.json",
            ]:
                continue
            if section == "experiments" and (
                f.suffix != ".json"
                and f.name not in ("training.log", "plan.md")
                or f.name == "run_ids.json"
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
        "reports/verified.json",
        "experiments/v6/locked.json",
        "checkpoints/A-v4.pt",
        "checkpoints/B-v4.pt",
        "checkpoints/A-v6.pt",
        "checkpoints/B-v6.pt",
        "docs/paper.pdf",
        "docs/report.pdf",
        "docs/presentation.pdf",
        "Start Journey Lab.command",
    ]:
        assert z.read(root.name + "/" + entry) == Path(entry).read_bytes()
    assert not any(
        n.endswith((".parquet", ".npy", ".npz", "2019-Nov.csv", ".env", ".state"))
        for n in z.namelist()
    )
    for n, h in json.loads(z.read(root.name + "/reports/verified.json"))[
        "checkpoints"
    ].items():
        ck = Path("checkpoints", n + ".pt")
        if not ck.exists():
            ck = ck.with_suffix(".json")
        assert hashlib.sha256(z.read(root.name + "/" + str(ck))).hexdigest() == h
    print("Archive verified", len(z.namelist()), dest.stat().st_size)
