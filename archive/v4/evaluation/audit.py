"""Independent Parquet row-count audit and distinct source sessions, bounded batches."""

import pyarrow.parquet as pq
import polars as pl, numpy as np
from common import *


def main():
    files = sorted(Path("data/processed/nov").glob("bucket=*/*.parquet"))
    a = read("reports/audit.json")
    n = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    assert n == a["raw"]
    # Sort 64-bit digests in place. Null session IDs do not count.
    hashes = np.empty(n, dtype="u8")
    i = 0
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(131072, columns=["user_session"]):
            z = (
                pl.from_arrow(batch)["user_session"]
                .drop_nulls()
                .hash(seed=9)
                .to_numpy()
            )
            hashes[i : i + len(z)] = z
            i += len(z)
    assert n - i == a["missing"]["user_session"]
    hashes[:i].sort()
    save(
        "reports/parquet.json",
        dict(
            files=len(files),
            rows=n,
            non_null_sessions=i,
            distinct_session_hashes=int(
                1 + np.count_nonzero(hashes[1:i] != hashes[: i - 1])
            ),
            reconstructed_sessions=a["sessions"],
        ),
    )


if __name__ == "__main__":
    main()
