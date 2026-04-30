#!/usr/bin/env python
"""One-time download & cleanup of NYC TLC 2023 yellow-taxi data.

Produces:
    data/train.parquet       -- 11.5 months of 2023, ~37M trips after cleaning
    data/dev.parquet         -- last 2 weeks of 2023, ~1M trips (for local grading)
    data/sample_1M.parquet   -- 1M-row subset of train for fast iteration

The held-out Eval set (a 2024 slice) is kept by Gobblecube and never distributed.

Takes ~5 minutes on a fast connection, ~20 minutes on a slow one.
"""

from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"
MONTHS = [f"2023-{m:02d}" for m in range(1, 13)]

DATA_DIR = Path(__file__).parent
RAW_DIR = DATA_DIR / "raw"

CUTOFF = pd.Timestamp("2023-12-18")   # dev = last ~2 weeks of Dec
SAMPLE_SIZE = 1_000_000


def download_month(yyyymm: str) -> Path:
    RAW_DIR.mkdir(exist_ok=True)
    url = f"{BASE_URL}/yellow_tripdata_{yyyymm}.parquet"
    out = RAW_DIR / f"yellow_{yyyymm}.parquet"
    if out.exists():
        print(f"  cached   {out.name}")
        return out
    print(f"  fetching {url}")
    urlretrieve(url, out)
    return out


def clean_split_month(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_parquet(
        path,
        columns=[
            "tpep_pickup_datetime",
            "tpep_dropoff_datetime",
            "PULocationID",
            "DOLocationID",
            "passenger_count",
        ],
    )

    duration = (
        df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
    ).dt.total_seconds()

    clean_df = pd.DataFrame({
        "pickup_zone":      df["PULocationID"].astype("int32"),
        "dropoff_zone":     df["DOLocationID"].astype("int32"),
        "requested_at":     df["tpep_pickup_datetime"].dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "passenger_count":  df["passenger_count"].fillna(1).astype("int8"),
        "duration_seconds": duration.astype("float64"),
        "_ts":              df["tpep_pickup_datetime"],
    })

    mask = (
        (clean_df["duration_seconds"] >= 30)
        & (clean_df["duration_seconds"] <= 3 * 3600)
        & (clean_df["pickup_zone"].between(1, 265))
        & (clean_df["dropoff_zone"].between(1, 265))
        & (clean_df["_ts"].dt.year == 2023)
    )
    clean_df = clean_df.loc[mask].reset_index(drop=True)

    train = clean_df[clean_df["_ts"] < CUTOFF].drop(columns=["_ts"]).reset_index(drop=True)
    dev = clean_df[clean_df["_ts"] >= CUTOFF].drop(columns=["_ts"]).reset_index(drop=True)
    return train, dev


def main() -> None:
    print("Step 1: download monthly parquets")
    paths = [download_month(m) for m in MONTHS]

    print("\nStep 2: clean, split, and write")
    train_writer = None
    dev_writer = None
    train_rows = 0
    dev_rows = 0
    sample_parts: list[pd.DataFrame] = []
    sample_remaining = SAMPLE_SIZE

    train_path = DATA_DIR / "train.parquet"
    dev_path = DATA_DIR / "dev.parquet"
    if train_path.exists():
        train_path.unlink()
    if dev_path.exists():
        dev_path.unlink()

    for p in paths:
        train_chunk, dev_chunk = clean_split_month(p)

        if not train_chunk.empty:
            train_table = pa.Table.from_pandas(train_chunk, preserve_index=False)
            if train_writer is None:
                train_writer = pq.ParquetWriter(train_path, train_table.schema)
            train_writer.write_table(train_table)
            train_rows += len(train_chunk)

            if sample_remaining > 0:
                take = min(sample_remaining, len(train_chunk))
                sample_parts.append(train_chunk.sample(n=take, random_state=42))
                sample_remaining -= take

        if not dev_chunk.empty:
            dev_table = pa.Table.from_pandas(dev_chunk, preserve_index=False)
            if dev_writer is None:
                dev_writer = pq.ParquetWriter(dev_path, dev_table.schema)
            dev_writer.write_table(dev_table)
            dev_rows += len(dev_chunk)

    if train_writer is not None:
        train_writer.close()
    if dev_writer is not None:
        dev_writer.close()

    print(f"  train.parquet: {train_rows:,} rows")
    print(f"  dev.parquet:   {dev_rows:,} rows")

    print("\nStep 3: 1M-row training sample")
    if sample_parts:
        sample = pd.concat(sample_parts, ignore_index=True)
        sample.to_parquet(DATA_DIR / "sample_1M.parquet", index=False)
        print(f"  sample_1M.parquet: {len(sample):,} rows")
    else:
        print("  sample_1M.parquet: 0 rows")

    print("\nDone. Next: `python baseline.py`")


if __name__ == "__main__":
    main()
