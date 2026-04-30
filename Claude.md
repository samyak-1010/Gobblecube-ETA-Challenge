# AI Tooling Usage — Claude.md

## Tools Used

- **Primary**: Claude (Anthropic) via Antigravity IDE — used for code generation, debugging, and feature engineering brainstorming.
- **No external API calls at inference time** — all AI usage was during development only.

## How AI Helped

### 1. Problem Understanding & Feature Engineering
- Used Claude to brainstorm feature categories for ride-hailing ETA prediction
- Generated initial feature engineering code covering temporal, spatial, and statistical features
- Claude suggested cyclical (sin/cos) encoding for hour and day-of-week, which improved model performance

### 2. Debugging & Memory Optimization
- **Critical fix**: The original zone-pair stats computation used `list(zip(...))` to create tuple keys for 36M rows, causing MemoryError. Claude identified this and switched to integer-keyed lookups (`pickup_zone * 1000 + dropoff_zone`), reducing memory from O(n) tuple objects to O(n) int64 values.
- Designed the chunked statistics pipeline to compute full-dataset aggregates without loading everything into memory simultaneously.

### 3. Model Pipeline Design
- Claude helped design the two-phase training approach: compute zone stats from the full 36.7M-row dataset (chunked), then train LightGBM on a feasible 5M sample.
- Generated the LightGBM hyperparameter configuration optimized for MAE.

### 4. Code Structure
- Wrote the feature engineering as a reusable module (`engineer_features()`) shared between training and inference.
- Ensured feature order consistency between `baseline.py` and `predict.py` to avoid silent bugs.

## What I Did vs What AI Did

| Task | Who |
|---|---|
| Problem analysis & approach selection | Me (with AI brainstorming) |
| Feature engineering decisions | Me (AI suggested options, I chose) |
| Memory optimization strategy | Collaborative — AI diagnosed, I directed |
| LightGBM hyperparameter tuning | AI initial config, I validated |
| Data cleaning thresholds | Me (analyzed data distributions first) |
| Code review & testing | Me |
| README writeup & analysis | Me |

## Prompts & Workflow

1. "Analyze the training data distributions — duration percentiles, zone pair counts, temporal patterns"
2. "Build a LightGBM model with rich feature engineering — temporal, spatial, zone-level statistics"
3. "Fix MemoryError when computing zone-pair stats on 36M rows"
4. "Design a training pipeline that computes statistics from the full dataset but trains on a sample"

## Honest Assessment

AI was most valuable for **acceleration** — turning a multi-hour coding task into a ~3-hour end-to-end effort. The core decisions (what features matter, how to handle memory constraints, what model to use) were mine, but AI dramatically reduced boilerplate and debugging time. The biggest risk was blindly accepting AI-generated code without testing — I caught a feature ordering bug early by running the smoke tests.
