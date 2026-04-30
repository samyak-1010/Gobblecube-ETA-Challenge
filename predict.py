"""Submission interface — this is what Gobblecube's grader imports.

The grader will call `predict` once per held-out request. The signature below
is fixed; everything else (model type, preprocessing, etc.) is yours to change.
"""

from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path

import numpy as np

_MODEL_PATH = Path(__file__).parent / "model.pkl"

with open(_MODEL_PATH, "rb") as _f:
    _MODEL_DATA = pickle.load(_f)

_MODEL = _MODEL_DATA["model"]
_ZONE_INFO = _MODEL_DATA["zone_info"]
_ZONE_STATS = _MODEL_DATA["zone_stats"]
_USE_LGB = _MODEL_DATA["use_lgb"]
_FEATURE_COLS = _MODEL_DATA["feature_columns"]
_MIN_DURATION = _MODEL_DATA["min_duration"]
_MAX_DURATION = _MODEL_DATA["max_duration"]


def _build_features(request: dict) -> np.ndarray:
    """Extract the feature vector from a single request dict.

    Mirrors the feature engineering in baseline.py but for a single row,
    optimized for low-latency inference.
    """
    ts = datetime.fromisoformat(request["requested_at"])
    pickup_zone = int(request["pickup_zone"])
    dropoff_zone = int(request["dropoff_zone"])
    passenger_count = min(max(int(request["passenger_count"]), 0), 9)

    hour = ts.hour
    dow = ts.weekday()
    month = ts.month
    day = ts.day

    is_weekend = 1 if dow >= 5 else 0
    is_rush_hour = 1 if hour in (7, 8, 9, 14, 15, 16, 17, 18) else 0
    is_late_night = 1 if hour in (0, 1, 2, 3, 4, 5) else 0
    is_holiday_season = 1 if month == 12 else 0

    hour_sin = float(np.sin(2 * np.pi * hour / 24))
    hour_cos = float(np.cos(2 * np.pi * hour / 24))
    dow_sin = float(np.sin(2 * np.pi * dow / 7))
    dow_cos = float(np.cos(2 * np.pi * dow / 7))

    # Borough features
    zone_borough_id = _ZONE_INFO["zone_borough_id"]
    pickup_borough = zone_borough_id.get(pickup_zone, -1)
    dropoff_borough = zone_borough_id.get(dropoff_zone, -1)

    same_zone = 1 if pickup_zone == dropoff_zone else 0
    same_borough = 1 if pickup_borough == dropoff_borough else 0

    zone_pair_hash = pickup_zone * 266 + dropoff_zone

    # Zone-level statistical features
    global_mean = _ZONE_STATS["global_mean"]
    global_std = _ZONE_STATS["global_std"]

    pickup_zone_mean = _ZONE_STATS["pickup_zone_mean"].get(pickup_zone, global_mean)
    dropoff_zone_mean = _ZONE_STATS["dropoff_zone_mean"].get(dropoff_zone, global_mean)

    pair_key = pickup_zone * 1000 + dropoff_zone
    zone_pair_mean = _ZONE_STATS["pair_mean"].get(pair_key, global_mean)

    hour_mean = _ZONE_STATS["hour_mean"].get(hour, global_mean)
    dow_mean = _ZONE_STATS["dow_mean"].get(dow, global_mean)

    pickup_zone_count = float(np.log1p(_ZONE_STATS["pickup_zone_count"].get(pickup_zone, 0)))
    dropoff_zone_count = float(np.log1p(_ZONE_STATS["dropoff_zone_count"].get(dropoff_zone, 0)))
    zone_pair_count = float(np.log1p(_ZONE_STATS["pair_count"].get(pair_key, 0)))
    pickup_zone_std = _ZONE_STATS["pickup_zone_std"].get(pickup_zone, global_std)

    # Build feature vector in the same order as training
    features = {
        "pickup_zone": pickup_zone,
        "dropoff_zone": dropoff_zone,
        "passenger_count": passenger_count,
        "hour": hour,
        "dow": dow,
        "month": month,
        "day": day,
        "is_weekend": is_weekend,
        "is_rush_hour": is_rush_hour,
        "is_late_night": is_late_night,
        "is_holiday_season": is_holiday_season,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "dow_sin": dow_sin,
        "dow_cos": dow_cos,
        "pickup_borough": pickup_borough,
        "dropoff_borough": dropoff_borough,
        "same_zone": same_zone,
        "same_borough": same_borough,
        "zone_pair_hash": zone_pair_hash,
        "pickup_zone_mean": pickup_zone_mean,
        "dropoff_zone_mean": dropoff_zone_mean,
        "zone_pair_mean": zone_pair_mean,
        "hour_mean": hour_mean,
        "dow_mean": dow_mean,
        "pickup_zone_count": pickup_zone_count,
        "dropoff_zone_count": dropoff_zone_count,
        "zone_pair_count": zone_pair_count,
        "pickup_zone_std": pickup_zone_std,
    }

    return np.array([[features[col] for col in _FEATURE_COLS]], dtype=np.float32)


def predict(request: dict) -> float:
    """Predict trip duration in seconds.

    Input schema:
        {
            "pickup_zone":     int,   # NYC taxi zone, 1-265
            "dropoff_zone":    int,
            "requested_at":    str,   # ISO 8601 datetime
            "passenger_count": int,
        }
    """
    features = _build_features(request)

    if _USE_LGB:
        pred = _MODEL.predict(features)[0]
    else:
        import xgboost as xgb
        dpred = xgb.DMatrix(features, feature_names=_FEATURE_COLS)
        pred = _MODEL.predict(dpred)[0]

    return float(np.clip(pred, _MIN_DURATION, _MAX_DURATION))
