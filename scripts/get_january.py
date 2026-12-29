"""Resume a public REES46 download, checking each byte range before assembly."""

import hashlib
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

source = "https://data.rees46.com/datasets/marketplace/2020-Jan.csv.gz"
os.chdir("data/jan")
target = Path("2020-Jan.csv.gz")
total = 2390063923
step = 16 * 1024**2


def get(i):
    end = min(i + step, total)
    name = Path(f"range-{i}")
    if name.exists() and name.stat().st_size == end - i:
        return name
    for _ in range(15):
        off = name.stat().st_size if name.exists() else 0
        if off == end - i:
            break
        assert off < end - i
        with name.open("ab") as f:
            subprocess.run(
                [
                    "curl",
                    "--connect-timeout",
                    "15",
                    "--speed-limit",
                    "8192",
                    "--speed-time",
                    "20",
                    "--max-time",
                    "180",
                    "-fLsS",
                    "--range",
                    f"{i + off}-{end - 1}",
                    "--max-filesize",
                    str(end - i - off),
                    source,
                ],
                stdout=f,
            )
    assert name.stat().st_size == end - i
    print(i, flush=True)
    return name


if not target.exists():
    with ThreadPoolExecutor(8) as pool:
        files = list(pool.map(get, range(0, total, step)))
    with open("pending.gz", "wb") as out:
        for f in files:
            out.write(f.read_bytes())
    assert Path("pending.gz").stat().st_size == total
    Path("pending.gz").replace(target)
    for f in files:
        f.unlink()
with target.open("rb") as f:
    h = hashlib.file_digest(f, "sha256").hexdigest()
assert h == "5fa680c3c1951ab323b521392fa8413ac5440a21e629cc6df54d1889dd54d951"
Path("jan.sha256").write_text(h + "  " + target.name + "\n")
print(h)
