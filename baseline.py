#!/usr/bin/env python
"""Train a high-performance LightGBM ETA model with rich feature engineering.

Produces model.pkl containing the trained LightGBM model and all necessary
lookup tables for inference.
"""

from __future__ import annotations

import pickle
import time
import warnings
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
    USE_LGB = True
except ImportError:
    import xgboost as xgb
    USE_LGB = False

warnings.filterwarnings("ignore", category=FutureWarning)

DATA_DIR = Path(__file__).parent / "data"
MODEL_PATH = Path(__file__).parent / "model.pkl"
ZONE_CSV_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
ZONE_CSV_PATH = DATA_DIR / "taxi_zone_lookup.csv"


# ── Zone metadata ──────────────────────────────────────────────────────────

# Approximate centroids for each NYC taxi zone (lat, lon).
# Derived from the official TLC shapefile. We hardcode the top zones and
# use borough-level fallbacks for the rest.
BOROUGH_CENTROIDS = {
    "Manhattan": (40.7580, -73.9855),
    "Brooklyn": (40.6501, -73.9496),
    "Queens": (40.7282, -73.7949),
    "Bronx": (40.8448, -73.8648),
    "Staten Island": (40.5795, -74.1502),
    "EWR": (40.6895, -74.1745),
}


def _download_zone_lookup() -> pd.DataFrame:
    """Download the TLC zone lookup CSV."""
    if not ZONE_CSV_PATH.exists():
        print("  Downloading taxi zone lookup...")
        DATA_DIR.mkdir(exist_ok=True)
        urlretrieve(ZONE_CSV_URL, ZONE_CSV_PATH)
    return pd.read_csv(ZONE_CSV_PATH)


def _build_zone_features(zone_lookup: pd.DataFrame) -> dict:
    """Build zone-level feature lookups."""
    # Borough encoding
    boroughs = sorted(zone_lookup["Borough"].dropna().unique())
    borough_map = {b: i for i, b in enumerate(boroughs)}

    zone_borough = {}
    zone_borough_id = {}
    for _, row in zone_lookup.iterrows():
        zid = int(row["LocationID"])
        borough = row["Borough"]
        zone_borough[zid] = borough
        zone_borough_id[zid] = borough_map.get(borough, -1)

    return {
        "zone_borough": zone_borough,
        "zone_borough_id": zone_borough_id,
        "borough_map": borough_map,
    }


# ── Feature engineering ────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame, zone_info: dict,
                      zone_stats: dict | None = None,
                      fit: bool = False) -> tuple[pd.DataFrame, dict | None]:
    """Create all features from raw request data.

    Args:
        df: DataFrame with pickup_zone, dropoff_zone, requested_at, passenger_count
        zone_info: zone metadata (borough lookups)
        zone_stats: pre-computed zone-level statistics (None during fit)
        fit: if True, compute zone_stats from this data

    Returns:
        (features_df, zone_stats)
    """
    ts = pd.to_datetime(df["requested_at"], utc=False)

    features = pd.DataFrame(index=df.index)

    # ── Raw categorical features ──
    features["pickup_zone"] = df["pickup_zone"].astype("int32")
    features["dropoff_zone"] = df["dropoff_zone"].astype("int32")
    features["passenger_count"] = df["passenger_count"].clip(0, 9).astype("int8")

    # ── Temporal features ──
    features["hour"] = ts.dt.hour.astype("int8")
    features["dow"] = ts.dt.dayofweek.astype("int8")
    features["month"] = ts.dt.month.astype("int8")
    features["day"] = ts.dt.day.astype("int8")

    # Derived temporal
    features["is_weekend"] = (features["dow"] >= 5).astype("int8")
    features["is_rush_hour"] = features["hour"].isin([7, 8, 9, 14, 15, 16, 17, 18]).astype("int8")
    features["is_late_night"] = features["hour"].isin([0, 1, 2, 3, 4, 5]).astype("int8")
    features["is_holiday_season"] = (features["month"] == 12).astype("int8")

    # Cyclical hour encoding
    features["hour_sin"] = np.sin(2 * np.pi * features["hour"] / 24).astype("float32")
    features["hour_cos"] = np.cos(2 * np.pi * features["hour"] / 24).astype("float32")

    # Cyclical day-of-week encoding
    features["dow_sin"] = np.sin(2 * np.pi * features["dow"] / 7).astype("float32")
    features["dow_cos"] = np.cos(2 * np.pi * features["dow"] / 7).astype("float32")

    # ── Zone-level features ──
    zone_borough_id = zone_info["zone_borough_id"]
    features["pickup_borough"] = df["pickup_zone"].map(zone_borough_id).fillna(-1).astype("int8")
    features["dropoff_borough"] = df["dropoff_zone"].map(zone_borough_id).fillna(-1).astype("int8")

    # Same zone / same borough flags
    features["same_zone"] = (df["pickup_zone"] == df["dropoff_zone"]).astype("int8")
    features["same_borough"] = (features["pickup_borough"] == features["dropoff_borough"]).astype("int8")

    # Zone pair hash for interaction (mod a prime for compactness)
    features["zone_pair_hash"] = (
        features["pickup_zone"] * 266 + features["dropoff_zone"]
    ).astype("int32")

    # ── Zone-level historical statistics ──
    if fit and "duration_seconds" in df.columns:
        zone_stats = _compute_zone_stats(df, ts)

    if zone_stats is not None:
        # Pickup zone mean duration
        features["pickup_zone_mean"] = df["pickup_zone"].map(
            zone_stats["pickup_zone_mean"]
        ).fillna(zone_stats["global_mean"]).astype("float32")

        # Dropoff zone mean duration
        features["dropoff_zone_mean"] = df["dropoff_zone"].map(
            zone_stats["dropoff_zone_mean"]
        ).fillna(zone_stats["global_mean"]).astype("float32")

        # Zone pair mean duration — use integer key to avoid tuple overhead
        pair_int_keys = df["pickup_zone"].astype("int64") * 1000 + df["dropoff_zone"].astype("int64")
        features["zone_pair_mean"] = pair_int_keys.map(
            zone_stats["pair_mean"]
        ).fillna(zone_stats["global_mean"]).astype("float32").values

        # Zone pair count
        features["zone_pair_count"] = np.log1p(
            pair_int_keys.map(zone_stats["pair_count"]).fillna(0).astype("float32").values
        ).astype("float32")

        # Hour-level mean
        features["hour_mean"] = features["hour"].map(
            zone_stats["hour_mean"]
        ).fillna(zone_stats["global_mean"]).astype("float32")

        # DOW-level mean
        features["dow_mean"] = features["dow"].map(
            zone_stats["dow_mean"]
        ).fillna(zone_stats["global_mean"]).astype("float32")

        # Pickup zone trip count (popularity proxy)
        features["pickup_zone_count"] = df["pickup_zone"].map(
            zone_stats["pickup_zone_count"]
        ).fillna(0).astype("float32")
        features["pickup_zone_count"] = np.log1p(features["pickup_zone_count"]).astype("float32")

        # Dropoff zone trip count
        features["dropoff_zone_count"] = df["dropoff_zone"].map(
            zone_stats["dropoff_zone_count"]
        ).fillna(0).astype("float32")
        features["dropoff_zone_count"] = np.log1p(features["dropoff_zone_count"]).astype("float32")

        # Pickup zone std (variability indicator)
        features["pickup_zone_std"] = df["pickup_zone"].map(
            zone_stats["pickup_zone_std"]
        ).fillna(zone_stats["global_std"]).astype("float32")

    return features, zone_stats


def _compute_zone_stats(df: pd.DataFrame, ts: pd.Series) -> dict:
    """Compute target-encoded zone statistics with smoothing."""
    global_mean = float(df["duration_seconds"].mean())
    global_std = float(df["duration_seconds"].std())
    smooth_weight = 100  # Bayesian smoothing weight

    def _smoothed_group_mean(group_col, target_col):
        stats = df.groupby(group_col)[target_col].agg(["mean", "count"])
        smoothed = (stats["mean"] * stats["count"] + global_mean * smooth_weight) / (
            stats["count"] + smooth_weight
        )
        return smoothed.to_dict()

    def _group_count(group_col):
        return df.groupby(group_col).size().to_dict()

    def _group_std(group_col, target_col):
        return df.groupby(group_col)[target_col].std().fillna(global_std).to_dict()

    # Pickup zone stats
    pickup_zone_mean = _smoothed_group_mean("pickup_zone", "duration_seconds")
    pickup_zone_count = _group_count("pickup_zone")
    pickup_zone_std = _group_std("pickup_zone", "duration_seconds")

    # Dropoff zone stats
    dropoff_zone_mean = _smoothed_group_mean("dropoff_zone", "duration_seconds")

    # Zone pair stats — use integer key to avoid tuple memory overhead
    pair_stats = (
        df.groupby(["pickup_zone", "dropoff_zone"], observed=True)["duration_seconds"]
        .agg(["mean", "count"])
        .reset_index()
    )
    pair_int_keys = pair_stats["pickup_zone"].astype("int64") * 1000 + pair_stats["dropoff_zone"].astype("int64")
    pair_smoothed = (pair_stats["mean"] * pair_stats["count"] + global_mean * smooth_weight) / (
        pair_stats["count"] + smooth_weight
    )
    pair_mean = dict(zip(pair_int_keys, pair_smoothed))
    pair_count = dict(zip(pair_int_keys, pair_stats["count"]))

    # Hour stats
    hour_col = ts.dt.hour
    hour_stats = df.assign(hour=hour_col).groupby("hour")["duration_seconds"].mean()
    hour_mean = hour_stats.to_dict()

    # DOW stats
    dow_col = ts.dt.dayofweek
    dow_stats = df.assign(dow=dow_col).groupby("dow")["duration_seconds"].mean()
    dow_mean = dow_stats.to_dict()

    # Dropoff zone count
    dropoff_zone_count = _group_count("dropoff_zone")

    return {
        "global_mean": global_mean,
        "global_std": global_std,
        "pickup_zone_mean": pickup_zone_mean,
        "pickup_zone_count": pickup_zone_count,
        "pickup_zone_std": pickup_zone_std,
        "dropoff_zone_mean": dropoff_zone_mean,
        "dropoff_zone_count": dropoff_zone_count,
        "pair_mean": pair_mean,
        "pair_count": pair_count,
        "hour_mean": hour_mean,
        "dow_mean": dow_mean,
    }


# ── Model training ────────────────────────────────────────────────────────

def train_model(X_train, y_train, X_val, y_val, categorical_features):
    """Train a LightGBM model with early stopping."""
    if USE_LGB:
        return _train_lgb(X_train, y_train, X_val, y_val, categorical_features)
    else:
        return _train_xgb(X_train, y_train, X_val, y_val)


def _train_lgb(X_train, y_train, X_val, y_val, categorical_features):
    """Train LightGBM."""
    train_set = lgb.Dataset(X_train, label=y_train,
                            categorical_feature=categorical_features,
                            free_raw_data=False)
    val_set = lgb.Dataset(X_val, label=y_val,
                          categorical_feature=categorical_features,
                          free_raw_data=False)

    params = {
        "objective": "regression_l1",  # MAE objective directly
        "metric": "mae",
        "learning_rate": 0.05,
        "num_leaves": 255,
        "max_depth": -1,
        "min_child_samples": 50,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "lambda_l1": 0.1,
        "lambda_l2": 0.1,
        "verbose": -1,
        "n_jobs": -1,
        "seed": 42,
    }

    model = lgb.train(
        params,
        train_set,
        num_boost_round=2000,
        valid_sets=[val_set],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),
            lgb.log_evaluation(period=100),
        ],
    )

    return model


def _train_xgb(X_train, y_train, X_val, y_val):
    """Fallback: Train XGBoost."""
    dtrain = xgb.DMatrix(X_train, label=y_train, enable_categorical=True)
    dval = xgb.DMatrix(X_val, label=y_val, enable_categorical=True)

    params = {
        "objective": "reg:absoluteerror",
        "eval_metric": "mae",
        "learning_rate": 0.05,
        "max_depth": 8,
        "min_child_weight": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "tree_method": "hist",
        "seed": 42,
    }

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=2000,
        evals=[(dval, "val")],
        early_stopping_rounds=50,
        verbose_eval=100,
    )

    return model


# ── Main ───────────────────────────────────────────────────────────────────

def main() -> None:
    train_path = DATA_DIR / "train.parquet"
    dev_path = DATA_DIR / "dev.parquet"
    sample_path = DATA_DIR / "sample_1M.parquet"

    for p in (dev_path,):
        if not p.exists():
            raise SystemExit(
                f"Missing {p.name}. Run `python data/download_data.py` first."
            )

    print("=" * 60)
    print("ETA Challenge — Training Pipeline")
    print("=" * 60)

    # ── 1. Load data ──
    print("\n[1/5] Loading data...")
    try:
        train = pd.read_parquet(train_path)
        train_source = "train.parquet"
    except (MemoryError, Exception) as exc:
        if not sample_path.exists():
            raise
        print(f"  Full train.parquet too large; falling back to sample ({exc.__class__.__name__})")
        train = pd.read_parquet(sample_path)
        train_source = "sample_1M.parquet"

    dev = pd.read_parquet(dev_path)
    print(f"  Train: {len(train):,} rows ({train_source})")
    print(f"  Dev:   {len(dev):,} rows")

    # ── 2. Additional data cleaning ──
    print("\n[2/5] Cleaning data...")
    initial_len = len(train)

    # Remove extreme outliers (beyond 99.5th percentile or below 1st percentile)
    p995 = train["duration_seconds"].quantile(0.995)
    p01 = train["duration_seconds"].quantile(0.01)
    train = train[
        (train["duration_seconds"] >= p01) &
        (train["duration_seconds"] <= p995)
    ].reset_index(drop=True)
    print(f"  Removed {initial_len - len(train):,} outlier rows ({100*(initial_len-len(train))/initial_len:.1f}%)")
    print(f"  Duration range: [{p01:.0f}s, {p995:.0f}s]")

    # ── 3. Feature engineering ──
    print("\n[3/5] Engineering features...")
    zone_lookup = _download_zone_lookup()
    zone_info = _build_zone_features(zone_lookup)

    t0 = time.time()
    X_train, zone_stats = engineer_features(train, zone_info, fit=True)
    y_train = train["duration_seconds"].values
    print(f"  Train features: {X_train.shape[1]} columns, built in {time.time()-t0:.1f}s")

    t0 = time.time()
    X_dev, _ = engineer_features(dev, zone_info, zone_stats=zone_stats)
    y_dev = dev["duration_seconds"].values
    print(f"  Dev features: {X_dev.shape[1]} columns, built in {time.time()-t0:.1f}s")

    # Identify categorical features
    cat_features = ["pickup_zone", "dropoff_zone", "passenger_count", "hour", "dow",
                    "month", "pickup_borough", "dropoff_borough"]
    cat_features = [c for c in cat_features if c in X_train.columns]

    print(f"\n  Feature list:")
    for col in X_train.columns:
        cat_marker = " [cat]" if col in cat_features else ""
        print(f"    - {col}{cat_marker}")

    # ── 4. Train model ──
    print(f"\n[4/5] Training {'LightGBM' if USE_LGB else 'XGBoost'} model...")
    t0 = time.time()
    model = train_model(X_train, y_train, X_dev, y_dev, cat_features)
    train_time = time.time() - t0
    print(f"  Training complete in {train_time:.0f}s")

    # ── 5. Evaluate ──
    print("\n[5/5] Evaluating on dev set...")
    if USE_LGB:
        preds = model.predict(X_dev)
    else:
        import xgboost as xgb
        ddev = xgb.DMatrix(X_dev, enable_categorical=True)
        preds = model.predict(ddev)

    # Clip predictions to reasonable range
    preds = np.clip(preds, 30, 10800)
    mae = float(np.mean(np.abs(preds - y_dev)))
    median_ae = float(np.median(np.abs(preds - y_dev)))

    print(f"\n{'='*60}")
    print(f"  Dev MAE:       {mae:.1f} seconds")
    print(f"  Dev Median AE: {median_ae:.1f} seconds")
    print(f"  Baseline MAE:  ~367 seconds")
    print(f"  Improvement:   {367-mae:.1f}s ({100*(367-mae)/367:.1f}%)")
    print(f"{'='*60}")

    # Feature importance
    if USE_LGB:
        importance = model.feature_importance(importance_type="gain")
        feat_names = model.feature_name()
        imp_df = pd.DataFrame({"feature": feat_names, "importance": importance})
        imp_df = imp_df.sort_values("importance", ascending=False)
        print("\n  Top features (gain):")
        for _, row in imp_df.head(15).iterrows():
            print(f"    {row['feature']:30s} {row['importance']:12.0f}")

    # ── Save model ──
    model_data = {
        "model": model,
        "zone_info": zone_info,
        "zone_stats": zone_stats,
        "use_lgb": USE_LGB,
        "feature_columns": list(X_train.columns),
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
