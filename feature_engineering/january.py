"""Run in a separate process so the legacy month-relative builders remain isolated."""

import os
from pathlib import Path

from feature_engineering import december as replay
from scripts import verify_transfer as audit

if __name__ == "__main__":
    cwd = Path.cwd()
    replay.FILE = cwd / "data/jan/2020-Jan.csv.gz"
    replay.SOURCE = "https://data.rees46.com/datasets/marketplace/2020-Jan.csv.gz"
    replay.ROOT = audit.ROOT = replay.FILE.parent / "replay"
    replay.DIR = audit.DIR = Path("data/processed/jan")
    replay.DEC = audit.DEC = 1577836800
    replay.main(first_weekday=2)
    os.chdir(cwd)
    audit.recount(first_weekday=2, destination="experiments/history/recount.json")
