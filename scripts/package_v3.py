"""Build and check a study-only archive with no raw customer events."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

out = Path("../Transformer-V3-study.zip")
study = Path("experiments/v3_study")
files = [
    Path(p)
    for p in [
        "common.py",
        "checkpoints/A-v3.pt",
        "models/revised.py",
        "requirements.lock",
        "feature_engineering/v3_prior.py",
        "feature_engineering/v3_study.py",
        "training/v3_study.py",
        "scripts/fit_v3.sh",
        "scripts/score_v3.sh",
        "scripts/audit_v3.py",
        "scripts/predict_v3.py",
        "scripts/package_v3.py",
        "tests/test_v3_study.py",
        "evaluation/v3_reliance.py",
        "evaluation/v3_study.py",
        "evaluation/v3_report.py",
        "evaluation/v3_visual.html",
        "docs/transformer-v3.pdf",
        "docs/transformer-v3.html",
        "docs/TRANSFORMER_V3.md",
        "reports/transformer_v3.json",
        "reports/transformer_v3.csv",
        "reports/v3_training.csv",
        "frontend/package.json",
        "frontend/package-lock.json",
        "frontend/check-v3.mjs",
        "frontend/print.mjs",
    ]
]
files += (
    list(study.glob("*.json"))
    + list(study.glob("refit-*.pt"))
    + [study / "plan.md", study / "predictions.npz"]
)
lock = json.loads((study / "locked.json").read_text())
assert all(
    hashlib.sha256(Path(p).read_bytes()).hexdigest() == h
    for p, h in lock["hashes"].items()
)
assert (
    hashlib.sha256(Path(lock["checkpoint"]).read_bytes()).hexdigest() == lock["sha256"]
)
with ZipFile(out, "w", compression=ZIP_DEFLATED, compresslevel=5) as z:
    for file in files:
        z.write(file, "Transformer-V3/" + str(file))
    z.write("docs/TRANSFORMER_V3.md", "Transformer-V3/README.md")
    z.write("docs/transformer-v3.html", "Transformer-V3/Open results.html")
with ZipFile(out) as z:
    assert z.testzip() is None
    assert all(z.read("Transformer-V3/" + str(f)) == f.read_bytes() for f in files)
    assert not any(
        "/data/" in name or name.endswith((".parquet", ".gz", ".env"))
        for name in z.namelist()
    )
    print(out, len(z.namelist()), out.stat().st_size)
