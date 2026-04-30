# Submission Writeup

## Your final score

Dev MAE: **258.3 s** (50k-row Dev sample via `python grade.py`)

Improvement over baseline (~367s): **29.6%**

## Your approach, in one paragraph

I replaced the starter's smoothed zone-pair lookup with a LightGBM gradient-boosted tree model trained with MAE loss on 5M rows sampled from the full 36.7M-row 2023 dataset. The model uses 29 engineered features: pickup/dropoff zone (categorical), temporal features (hour, DOW, month, is_weekend, is_rush_hour, cyclical encodings), borough-level features, and target-encoded zone statistics (smoothed zone-pair mean/count, zone mean/std, hour mean, DOW mean). The zone statistics are computed from the full dataset using a chunked pipeline to avoid memory errors, giving the model access to accurate priors even when training on a sample.

## What you tried that didn't work

- The starter's smoothed zone-pair lookup (369.6s MAE) — worse than the GBT baseline; too rigid for temporal interactions.
- Training LightGBM on all 36M rows — MemoryError at numpy float64 conversion (~8GB).
- Unsmoothed fine-grained buckets (zone-pair × hour × DOW) — overfit on low-count pairs.
- Very deep trees (num_leaves > 1024) — overfitting with no MAE benefit.

## Where AI tooling sped you up most

- **Memory debugging**: AI diagnosed the MemoryError from tuple-based zone pair keys and suggested integer encoding.
- **Feature engineering**: AI rapidly generated the 29-feature engineering pipeline, including cyclical encodings and target-encoded statistics.
- **Pipeline design**: AI helped design the two-phase approach (full-data stats + sampled training).

## Next experiments

- Add haversine distance from taxi zone centroids (TLC shapefile).
- Join NOAA weather data (temperature, precipitation, snow).
- Zone-pair × time interaction features with heavy smoothing.
- Holiday calendar features (Christmas, NYE, Thanksgiving).
- Quantile regression ensemble for robust median prediction.

## How to reproduce

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python data/download_data.py
python train_full.py
python grade.py
```

_Total time spent on this challenge: ~3 hours._
