"""Build an offline release with executable audits and de-identified score arrays."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT.parent / "Transformer-V4-hybrid.zip"
BASE = "Transformer-V4-hybrid"
V4 = ROOT / "experiments/v4_hybrid"
V3 = ROOT / "experiments/v3_study"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    files = set()
    for pat in [
        "common.py",
        "requirements.lock",
        "requirements-v4.txt",
        "pytest.ini",
        "models/revised.py",
        "models/v4_hybrid.py",
        "feature_engineering/v[34]_*.py",
        "training/v[34]_*.py",
        "evaluation/v[34]_*.py",
        "evaluation/v3_visual.html",
        "evaluation/v4_panel.html",
        "scripts/*v4*.sh",
        "scripts/audit_v[34].py",
        "scripts/predict_v3.py",
        "scripts/verify_hybrid.py",
        "scripts/package_hybrid.py",
        "scripts/score_v3.sh",
        "scripts/fit_v3.sh",
        "tests/test_v3_study.py",
        "tests/test_v4_hybrid.py",
        "experiments/v3_study/*",
        "experiments/v4_hybrid/*.json",
        "experiments/v4_hybrid/guard-*.log",
        "experiments/v4_hybrid/plan.md",
        "experiments/v4_hybrid/main-*.pt",
        "experiments/v4_hybrid/gbdt.txt",
        "experiments/v4_hybrid/*-test.npy",
        "experiments/v4_hybrid/*-valid.npy",
        "experiments/v4_hybrid/predictions.npz",
        "experiments/v4_hybrid/december.npz",
        "experiments/v4_hybrid/pilot-*.pt",
        "reports/transformer_v3.*",
        "reports/v3_training.csv",
        "reports/hybrid*.csv",
        "reports/hybrid.json",
        "docs/HYBRID.md",
        "docs/hybrid-study.pdf",
        "docs/hybrid-study.html",
        "docs/TRANSFORMER_V3.md",
        "docs/transformer-v3.html",
        "docs/transformer-v3.pdf",
        "frontend/print.mjs",
        "frontend/check-hybrid.mjs",
        "frontend/package*.json",
        "frontend/public/hybrid-study.html",
        "frontend/dist/hybrid-study.html",
        "checkpoints/A-v3.pt",
        "data/v4_hybrid/refresh-*.parquet",
        "data/v4_hybrid/train-*.parquet",
    ]:
        found = {p for p in ROOT.glob(pat) if p.is_file()}
        if not found:
            raise FileNotFoundError(pat)
        files.update(found)
    for directory in [V3, V4]:
        spec = json.loads((directory / "locked.json").read_text())
        for filename, sha in spec["hashes"].items():
            assert (ROOT / filename) in files and digest(ROOT / filename) == sha, (
                filename
            )
    for step in [
        "before",
        "features",
        "architecture",
        "models",
        "calibration",
        "final",
    ]:
        assert "5 passed" in (V4 / f"guard-{step}.log").read_text()
    assert len(list(V4.glob("*-test.npy"))) == 2
    notes = """# Transformer V4 and LightGBM

Open **Open results.html** locally for the January comparison and the confidence explorer. Use **docs/hybrid-study.pdf** for printing.

**docs/HYBRID.md** explains the model, dates, feature definitions, audit and limitations. **reports/hybrid.csv** includes every system. **reports/hybrid_coverage.csv** has all 24 selective results with class support.

With Python 3.12 and NumPy installed, run `python scripts/verify_hybrid.py` in this directory. The verifier checks both lock files and reconstructs every prediction and threshold result without needing the marketplace logs. The full feature pipeline and retraining require the original prepared research data. This archive contains the standalone report, study modules, trained weights and anonymous arrays for verification. Use the PDF or HTML for sharing aggregate results.
"""
    manifest = []
    pending = ARCHIVE.with_suffix(".pending.zip")
    with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=3) as out:
        for f in sorted(files):
            key = f.relative_to(ROOT).as_posix()
            manifest.append(f"{digest(f)}  {key}")
            out.write(f, f"{BASE}/{key}")
        out.write(ROOT / "docs/hybrid-study.html", f"{BASE}/Open results.html")
        out.writestr(f"{BASE}/README.md", notes)
        out.writestr(f"{BASE}/SHA256SUMS", "\n".join(manifest) + "\n")
    with ZipFile(pending) as z:
        assert z.testzip() is None
    pending.replace(ARCHIVE)
    print(ARCHIVE, len(files), ARCHIVE.stat().st_size, digest(ARCHIVE))


if __name__ == "__main__":
    main()
