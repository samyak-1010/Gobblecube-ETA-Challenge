# Agents.md — Agent-Assisted Development Log

## Agent Configuration

- **Agent**: Claude (Anthropic) via Antigravity IDE
- **Mode**: Agentic coding assistant with tool use (file editing, terminal commands, web search)
- **Session**: Single session, ~3 hours

## Development Trajectory

### Phase 1: Analysis (20 min)
- Agent explored repository structure, read all starter files
- Identified that the `eta-challenge-submission/` was an unmodified copy of the starter
- Analyzed training data distributions (1M sample) to understand feature distributions
- Key finding: strong hour-of-day and zone-pair effects; seasonal shift between train and dev

### Phase 2: Model Development (1.5 hours)
- **Iteration 1**: Built LightGBM with 29 features on 1M sample → **281.9s MAE** (vs 369.6s baseline)
- **Iteration 2**: Attempted full 36M-row training → MemoryError on zone-pair tuples
- **Fix**: Replaced tuple keys with integer encoding, added chunked statistics computation
- **Iteration 3**: Full-dataset stats + 5M sample training → **256.1s MAE** (30.2% improvement)
- Verified via `grade.py`: **258.3s MAE** on 50k-row Dev sample

### Phase 3: Submission Assembly (1 hour)
- Wrote proper README with approach, experiments, and next steps
- Created Claude.md and Agents.md
- Updated Dockerfile and requirements
- Filled SUBMISSION_TEMPLATE.md
- Verified all tests pass, Dockerfile builds

## Agent Interactions Summary

| Interaction | Purpose | Outcome |
|---|---|---|
| Repository exploration | Understand starter code & requirements | Found submission was unmodified copy |
| Data analysis script | Understand distributions & outliers | Informed feature engineering |
| LightGBM training pipeline | Build improved model | 281.9s MAE (1M rows) |
| Memory fix | Handle 36M-row dataset | Integer keys vs tuple keys |
| Full-data stats pipeline | Maximize data utilization | 256.1s MAE |
| Submission assembly | Create all required files | Complete, tested submission |

## Key Decisions Made by Human

1. Chose ETA challenge (not Crossing)
2. Decided LightGBM over XGBoost (lighter, faster, categorical support)
3. Chose 5M sample size as memory/quality tradeoff
4. Decided on MAE loss (not MSE) to match evaluation metric
5. Chose outlier removal thresholds after examining data
6. Reviewed and verified all generated code before committing
