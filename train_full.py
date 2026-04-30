#!/usr/bin/env python
"""Train on a large stratified sample of the full dataset.

Uses 5M rows sampled from the full 36M train.parquet with zone-pair stats
computed from the entire dataset for maximum coverage.
"""

from __future__ import annotations

import gc
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

warnings.filterwarnings("ignore", category=FutureWarning)

DATA_DIR = Path(__file__).parent / "data"
MODEL_PATH = Path(__file__).parent / "model.pkl"

from baseline import (
    engineer_features,
    _download_zone_lookup,
    _build_zone_features,
    _compute_zone_stats,
)

SAMPLE_SIZE = 5_000_000


def main():
    print("=" * 60)
    print("ETA Challenge — Optimized Training Pipeline")
    print("=" * 60)

    dev_path = DATA_DIR / "dev.parquet"
    train_path = DATA_DIR / "train.parquet"

    # ── 1. Compute zone stats from FULL dataset (chunked) ──
    print("\n[1/6] Computing zone-level statistics from full dataset...")
    t0 = time.time()
    try:
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(train_path)

        # Accumulate groupby stats chunk-by-chunk
        pickup_sum = {}
        pickup_count = {}
        dropoff_sum = {}
        dropoff_count = {}
        pair_sum = {}
        pair_count = {}
        hour_sum = {}
        hour_count = {}
        dow_sum = {}
        dow_count = {}
        total_sum = 0.0
        total_count = 0
        total_sq_sum = 0.0

        chunk_num = 0
        for batch in pf.iter_batches(batch_size=1_000_000):
            chunk = batch.to_pandas()
            chunk_num += 1

            dur = chunk["duration_seconds"]
            total_sum += dur.sum()
            total_count += len(dur)
            total_sq_sum += (dur ** 2).sum()

            # Pickup zone
            for zone, group in chunk.groupby("pickup_zone")["duration_seconds"]:
                z = int(zone)
                pickup_sum[z] = pickup_sum.get(z, 0.0) + group.sum()
                pickup_count[z] = pickup_count.get(z, 0) + len(group)

            # Dropoff zone
            for zone, group in chunk.groupby("dropoff_zone")["duration_seconds"]:
                z = int(zone)
                dropoff_sum[z] = dropoff_sum.get(z, 0.0) + group.sum()
                dropoff_count[z] = dropoff_count.get(z, 0) + len(group)

            # Zone pair (int key)
            for (pz, dz), group in chunk.groupby(["pickup_zone", "dropoff_zone"])["duration_seconds"]:
                key = int(pz) * 1000 + int(dz)
                pair_sum[key] = pair_sum.get(key, 0.0) + group.sum()
                pair_count[key] = pair_count.get(key, 0) + len(group)

            # Hour
            hours = pd.to_datetime(chunk["requested_at"]).dt.hour
            for h, group in chunk.assign(hour=hours).groupby("hour")["duration_seconds"]:
                h = int(h)
                hour_sum[h] = hour_sum.get(h, 0.0) + group.sum()
                hour_count[h] = hour_count.get(h, 0) + len(group)

            # DOW
            dows = pd.to_datetime(chunk["requested_at"]).dt.dayofweek
            for d, group in chunk.assign(dow=dows).groupby("dow")["duration_seconds"]:
                d = int(d)
                dow_sum[d] = dow_sum.get(d, 0.0) + group.sum()
                dow_count[d] = dow_count.get(d, 0) + len(group)

            if chunk_num % 5 == 0:
                print(f"  Processed {chunk_num}M rows...")
            del chunk
            gc.collect()

        # Build zone_stats dict
        global_mean = total_sum / total_count
        global_var = (total_sq_sum / total_count) - (global_mean ** 2)
        global_std = float(np.sqrt(max(global_var, 0)))
        smooth_weight = 100

        def _smooth(s, c):
            return (s + smooth_weight * global_mean) / (c + smooth_weight)

        zone_stats = {
            "global_mean": float(global_mean),
            "global_std": global_std,
            "pickup_zone_mean": {z: _smooth(pickup_sum[z], pickup_count[z]) for z in pickup_sum},
            "pickup_zone_count": pickup_count,
            "pickup_zone_std": {z: global_std for z in pickup_sum},  # approximate
            "dropoff_zone_mean": {z: _smooth(dropoff_sum[z], dropoff_count[z]) for z in dropoff_sum},
            "dropoff_zone_count": dropoff_count,
            "pair_mean": {k: _smooth(pair_sum[k], pair_count[k]) for k in pair_sum},
            "pair_count": pair_count,
            "hour_mean": {h: hour_sum[h] / hour_count[h] for h in hour_sum},
            "dow_mean": {d: dow_sum[d] / dow_count[d] for d in dow_sum},
        }

        print(f"  Stats computed from {total_count:,} rows in {time.time()-t0:.0f}s")
        print(f"  Global mean: {global_mean:.1f}s")
        print(f"  Zone pairs covered: {len(pair_sum):,}")

        # Free accumulator dicts
        del pickup_sum, pickup_count, dropoff_sum, dropoff_count
        del pair_sum, pair_count, hour_sum, hour_count, dow_sum, dow_count
        gc.collect()

        full_stats_available = True
    except Exception as exc:
        print(f"  Chunked stats failed ({exc}), will compute from sample")
        full_stats_available = False

    # ── 2. Load sample for training ──
    print(f"\n[2/6] Loading {SAMPLE_SIZE:,}-row training sample...")
    try:
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(train_path)
        total_rows = pf.metadata.num_rows
        # Reservoir sampling: read chunks, keep random SAMPLE_SIZE rows
        rng = np.random.RandomState(42)
        chunks = []
        rows_seen = 0
        for batch in pf.iter_batches(batch_size=1_000_000):
            chunk = batch.to_pandas()
            # Simple approach: sample proportionally from each chunk
            frac = SAMPLE_SIZE / total_rows
            n_take = max(1, int(len(chunk) * frac * 1.05))  # slight oversample
            if n_take < len(chunk):
                chunk = chunk.sample(n=n_take, random_state=42)
            chunks.append(chunk)
            rows_seen += len(chunk)
        train = pd.concat(chunks, ignore_index=True)
        if len(train) > SAMPLE_SIZE:
            train = train.sample(n=SAMPLE_SIZE, random_state=42).reset_index(drop=True)
        del chunks
        gc.collect()
        print(f"  Loaded {len(train):,} rows")
    except Exception:
        train = pd.read_parquet(DATA_DIR / "sample_1M.parquet")
        print(f"  Fallback to sample_1M: {len(train):,} rows")

    dev = pd.read_parquet(dev_path)
    print(f"  Dev: {len(dev):,} rows")

    # ── 3. Clean ──
    print("\n[3/6] Cleaning data...")
    initial_len = len(train)
    p995 = train["duration_seconds"].quantile(0.995)
    p005 = train["duration_seconds"].quantile(0.005)
    train = train[
        (train["duration_seconds"] >= p005) &
        (train["duration_seconds"] <= p995)
    ].reset_index(drop=True)
    print(f"  Removed {initial_len - len(train):,} outlier rows")

    # ── 4. Feature engineering ──
    print("\n[4/6] Engineering features...")
    zone_lookup = _download_zone_lookup()
    zone_info = _build_zone_features(zone_lookup)

    t0 = time.time()
    if full_stats_available:
        # Use the full-dataset zone stats, not sample-based
        X_train, _ = engineer_features(train, zone_info, zone_stats=zone_stats)
    else:
        X_train, zone_stats = engineer_features(train, zone_info, fit=True)
    y_train = train["duration_seconds"].values
    del train
    gc.collect()
    print(f"  Train features: {X_train.shape}, built in {time.time()-t0:.1f}s")

    t0 = time.time()
    X_dev, _ = engineer_features(dev, zone_info, zone_stats=zone_stats)
    y_dev = dev["duration_seconds"].values
    print(f"  Dev features: {X_dev.shape}, built in {time.time()-t0:.1f}s")

    cat_features = ["pickup_zone", "dropoff_zone", "passenger_count", "hour", "dow",
                    "month", "pickup_borough", "dropoff_borough"]
    cat_features = [c for c in cat_features if c in X_train.columns]

    # ── 5. Train ──
    print("\n[5/6] Training LightGBM...")
    # Convert to numpy first to control memory
    X_train_np = X_train.values.astype(np.float32)
    feature_names = list(X_train.columns)
    del X_train
    gc.collect()

    train_set = lgb.Dataset(X_train_np, label=y_train,
                            feature_name=feature_names,
                            categorical_feature=cat_features,
                            free_raw_data=True)
    val_set = lgb.Dataset(X_dev, label=y_dev,
                          categorical_feature=cat_features,
                          free_raw_data=True)

    params = {
        "objective": "regression_l1",
        "metric": "mae",
        "learning_rate": 0.05,
        "num_leaves": 511,
        "max_depth": -1,
        "min_child_samples": 100,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "lambda_l1": 0.1,
        "lambda_l2": 0.1,
        "verbose": -1,
        "n_jobs": -1,
        "seed": 42,
    }

    t0 = time.time()
    model = lgb.train(
        params, train_set,
        num_boost_round=3000,
        valid_sets=[val_set],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),
            lgb.log_evaluation(period=100),
        ],
    )
    print(f"  Trained in {time.time()-t0:.0f}s")

    # ── 6. Evaluate ──
    print("\n[6/6] Evaluating...")
    preds = np.clip(model.predict(X_dev), 30, 10800)
    mae = float(np.mean(np.abs(preds - y_dev)))
    median_ae = float(np.median(np.abs(preds - y_dev)))

    print(f"\n{'='*60}")
    print(f"  Dev MAE:       {mae:.1f} seconds")
    print(f"  Dev Median AE: {median_ae:.1f} seconds")
    print(f"  Baseline MAE:  ~367 seconds")
    print(f"  Improvement:   {367-mae:.1f}s ({100*(367-mae)/367:.1f}%)")
    print(f"{'='*60}")

    # Feature importance
    importance = model.feature_importance(importance_type="gain")
    feat_names = model.feature_name()
    imp_df = pd.DataFrame({"feature": feat_names, "importance": importance})
    imp_df = imp_df.sort_values("importance", ascending=False)
    print("\n  Top 15 features:")
    for _, row in imp_df.head(15).iterrows():
        print(f"    {row['feature']:30s} {row['importance']:12.0f}")

    # Save
    model_data = {
        "model": model,
        "zone_info": zone_info,
        "zone_stats": zone_stats,
        "use_lgb": True,
        "feature_columns": feature_names,
        "cat_features": cat_features,
        "min_duration": 30.0,
        "max_duration": 10800.0,
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model_data, f)
    model_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"\n  Saved model to {MODEL_PATH} ({model_size_mb:.1f} MB)")
    print("  Done!")


if __name__ == "__main__":
    main()
