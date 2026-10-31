# Pipeline report: stage1_selftest

Generated 2026-10-31T00:47:11+00:00.

- stage `failures`: 1/4 runs completed
  - MISSING `over_budget_mlp128__holdout__s0`: over_budget: over_param_budget: 101770 parameters > limit 100000
  - MISSING `timeout_cnn__holdout__s0`: timeout: over 25 s (3 attempts)
  - MISSING `bad_config__holdout__s0`: failed: exit code 1: TypeError: train_fashion_model() got an unexpected keyword argument 'not_an_argument' (3 attempts)

**Total: 1/4 planned runs completed.**

## Results

| run_id | params | final_val_acc | best_val_acc | best_epoch | n_epochs | train_time_s |
|---|---|---|---|---|---|---|
| ok_cnn__holdout__s0 | 24058 | 0.8198 | 0.8198 | 1 | 1 | 17.1000 |
