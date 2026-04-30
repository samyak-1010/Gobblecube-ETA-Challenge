# ETA Challenge Submission

## Final Score

**Dev MAE: 258.3 seconds** (50k-row Dev sample via `python grade.py`)

Baseline MAE: ~367 seconds → **29.6% improvement**

---

## Approach

This submission replaces the starter's smoothed zone-pair lookup with a **LightGBM gradient-boosted tree model** trained on 5 million rows (sampled from the full 36.7M-row 2023 dataset) with 29 engineered features.

### Key Design Decisions

1. **Full-dataset zone statistics**: Even though we train the GBM on a 5M sample (memory constraints), we compute all target-encoded features (zone-pair means, zone counts, hour means) from the **full 36.7M-row dataset** using chunked processing. This gives the model access to the most accurate statistical priors without blowing memory.

2. **MAE-optimized objective**: LightGBM is trained with `regression_l1` (MAE objective) directly, rather than MSE — matching the evaluation metric avoids penalizing the model for large-error edge cases.

3. **Rich feature engineering** (29 features):
   - **Categorical**: pickup/dropoff zone, passenger count, hour, DOW, month, pickup/dropoff borough
   - **Temporal**: is_weekend, is_rush_hour, is_late_night, is_holiday_season, cyclical sin/cos encodings for hour and DOW
   - **Spatial**: same_zone flag, same_borough flag, zone_pair_hash
   - **Target-encoded statistics**: smoothed zone-pair mean, pickup/dropoff zone mean, hour mean, DOW mean, zone counts, zone variability (std)

4. **Inference under 200ms**: Each prediction is a single LightGBM `predict()` call on 29 float32 features — well under the CPU constraint.

## What I Tried

### What worked
- **Zone-pair mean as a feature (not the model)**: The biggest single feature by importance (30M gain). Using it as an input to a GBM rather than as the prediction itself lets the model correct for contextual factors.
- **Full-dataset statistics + sample training**: Getting accurate pair/zone statistics from all 36M rows while training on a memory-feasible 5M sample.
- **MAE loss instead of MSE**: Direct optimization of the evaluation metric.
- **Outlier removal** (0.5%–99.5% percentile trimming): Reduced noise from extreme trips.

### What didn't work
- **Smoothed lookup model** (starter approach): Gets 369.6s MAE — worse than the GBT baseline. Too rigid to capture temporal and cross-zone interactions.
- **Unsmoothed fine-grained buckets** (zone-pair × hour × DOW): Overfit badly on low-count pairs.
- **Training on full 36M rows**: Memory errors at ~8GB numpy array allocation. LightGBM's internal conversion requires float64 contiguous arrays.
- **Very deep trees** (num_leaves > 1024): Overfitting; early stopping kicks in sooner with no MAE benefit.

## Next Experiments (if I kept going)

1. **Haversine distance features**: Download the TLC shapefile, compute zone centroids, and add straight-line distance between pickup/dropoff zones. This is the most obvious missing spatial signal.
2. **Weather join**: NOAA hourly observations from Central Park / JFK / LGA for temperature, precipitation, snow — these strongly affect NYC trip durations.
3. **Zone-pair × time interaction features**: e.g., zone-pair mean for this specific hour or DOW, computed with heavy smoothing to avoid sparsity.
4. **Multi-round training**: Train a first model, compute residuals, and use a second model to correct systematic errors.
5. **Quantile regression**: Train models at multiple quantiles and blend for a more robust median prediction.
6. **Holiday calendar features**: Flag specific dates (Christmas, NYE, Thanksgiving) which have very different traffic patterns.

## Files

| File | Purpose |
|---|---|
| `predict.py` | Submission interface — loads model, extracts features, returns predictions |
| `baseline.py` | Feature engineering module + basic training pipeline |
| `train_full.py` | Optimized training script with full-dataset stats + sampled training |
| `grade.py` | Local scoring harness (mirrors Gobblecube's grader) |
| `model.pkl` | Trained LightGBM model + zone stats (~38 MB) |
| `Dockerfile` | Docker container for grader execution |
| `requirements.txt` | Python dependencies |
| `tests/` | Smoke tests for submission interface |
| `Claude.md` | AI tooling usage documentation |

## How to Reproduce

```bash
# 1. Set up environment
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate  # Linux/Mac
pip install -r requirements.txt

# 2. Download training data (~5 min)
python data/download_data.py

# 3. Train model (~10 min)
python train_full.py

# 4. Grade locally
python grade.py
# Expected output: MAE: ~258 seconds

# 5. Run tests
python -m pytest tests/ -v

# 6. Docker build + test
docker build -t my-eta .
docker run --rm -v $(pwd)/data:/work my-eta /work/dev.parquet /work/preds.csv
```

## Where AI Tooling Helped

- **Feature engineering brainstorm**: Used LLM to rapidly ideate feature categories (temporal, spatial, statistical) and identify the most promising ones.
- **Memory optimization**: LLM helped diagnose and fix OOM errors from tuple-based zone pair stats on 36M rows — switched to integer-keyed lookups.
- **Chunked statistics pipeline**: Designed the two-phase approach (full-data stats + sampled training) to maximize data utilization within memory constraints.
- **Code structure**: LLM accelerated writing the feature engineering pipeline, keeping it modular and consistent between training and inference.

---

*Total time spent on this challenge: ~3 hours*
