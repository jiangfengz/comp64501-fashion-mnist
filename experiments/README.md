# Experiment framework (stage 1)

Everything used to choose the model lives here. The submitted code is only `submission/`
(model + `train_fashion_model`); these scripts call that same function, so the final weights come from
exactly the code that was validated. Nothing here touches the official test set.

## Layout

| Path | What it is |
|---|---|
| `splits.py`, `splits/fashion_mnist_splits.npz` | the fixed validation splits (see below); `splits_summary.json` has the class counts |
| `explore_data.py` | data exploration, writes `logs/stage1_data/` (figures, `data_stats.json`, `data_report.md`) |
| `run_one.py` | one training run from a `config.json` (one process per run) |
| `pipeline.py` | building blocks for plans: `Stage`, `Pause`, `make_run`, `cv_runs`, the hook `Context` |
| `orchestrate.py` | the master script: runs a plan's stages in order, in parallel, with timeouts, retries, resume |
| `watchdog.py` | restarts a dead or hung orchestrator (scheduled every 10 min) |
| `launch.ps1` | starts a plan as a Windows scheduled task (+ registers the watchdog task) |
| `status.py` | one line per pipeline: state, stage, done/total, failures, ETA, heartbeat |
| `stop.py` | stops a pipeline so that the watchdog does not restart it |
| `dry_run.py` | goes through a plan with fake results, to check its logic before launching |
| `aggregate.py` | rebuilds `logs/experiments.csv` from every completed run |
| `plans/*.py` | the experiment plans (one file per plan; `PLAN` must equal the file name) |

## Validation splits

Made once by `python -m experiments.splits` (seed 64501, stratified by class) and saved, so every run uses
the same images. `python -m experiments.splits --check` verifies the file against the dataset.

- `holdout`: 50,000 train / 10,000 validation (1,000 per class), for screening many configurations.
- `cv`, folds 0-4: 5-fold stratified CV, 48,000 / 12,000 (1,200 per class per fold), for the final comparison
  (report mean +/- std over folds).
- `full`: all 60,000 for training, no validation (the final model).

The hold-out split and the CV folds are independent splits of the same 60,000 images.
Normalisation constants (mean 0.2860, std 0.3530) come from all 60,000 training images; per-split values
differ by less than 0.0005 (`logs/stage1_data/data_report.md`), so this leaks nothing meaningful.

## Running a plan

```powershell
# from the repo root; the plan runs as scheduled task COMP64501-<plan>, independent of this terminal
powershell -ExecutionPolicy Bypass -File experiments\launch.ps1 -Plan experiments/plans/<plan>.py -Parallel 3
.venv\Scripts\python -m experiments.status            # check (returns at once)
```

- **Resume** after a crash, reboot or stop: run the same `launch.ps1` command again. Completed runs
  (`summary.json` present, same config) are skipped; runs left half-done are marked interrupted and rerun.
  A run that already used its 3 attempts is reported as failed and not retried; to give it new attempts
  (e.g. after fixing the cause), rename its `attempts.json` (keep it as the record) and relaunch.
- **One pipeline at a time, and mind the commit charge.** Each run commits about 3.9 GB (main process with
  CUDA) plus about 1.6 GB per DataLoader worker (Windows spawns workers and each re-imports torch): about
  10 GB with 4 workers. Other programs on the laptop hold about 24 GB of the 49.4 GB commit limit (32 GB RAM +
  page file). Two pipelines at `-Parallel 3` (6 runs) used it up on 2026-10-31: 8 runs failed with
  `MemoryError`, error 1455 ("paging file too small") and CUDA initialisation errors. Stage 3 runs 2 runs x 3
  workers. Check before raising it: `(Get-Counter '\Memory\Committed Bytes','\Memory\Commit Limit').CounterSamples`.
  The orchestrator itself should not import torch (about 2.4 GB for the whole pipeline).
- **Stop**: `.venv\Scripts\python -m experiments.stop --plan <plan>` (ends the task, kills the orchestrator and its
  runs, sets the state to `stopped`). Only stopping the task and killing the processes is not enough: the state
  stays `running`, and the watchdog restarts the pipeline within 10 minutes (seen on 2026-10-31).
- **Remove the tasks** when done: `Unregister-ScheduledTask -TaskName COMP64501-<plan> -Confirm:$false`
  (and `COMP64501-watchdog`).
- Short plans can also run in the foreground: `.venv\Scripts\python -m experiments.orchestrate --plan ...`.
- The laptop must stay plugged in. The orchestrator blocks idle sleep (`SetThreadExecutionState`), but
  closing the lid can still put it to sleep (depends on the Windows power settings).

## What happens during a run

- `logs/pipelines/<plan>/status.json`: `{plan, stage, pid, done, total, failed, running, queued, eta_minutes,
  last_heartbeat, state}`, rewritten at least every 30 s. `state` is `running`, `paused` (a plan hook asked
  for a person), `finished`, `failed` (orchestrator error, or the watchdog gave up) or `interrupted`
  (the watchdog is restarting it).
- `logs/pipelines/<plan>/orchestrator.log`: every start, finish, retry and failure.
- `logs/runs/<plan>/<run_id>/`: `config.json`, `status.json` (running / completed / failed / interrupted,
  written in a `finally`), `metrics.csv` (one row per epoch), `stdout.log`, `stderr.log`, `attempts.json`,
  `weights.pth` and `val_predictions.npy` (not in git), and `summary.json`, written last = the completion marker.
- Each run has a timeout of 3x its `expected_minutes` (at least 10 min). A failed, timed-out or interrupted
  run is retried, at most 3 attempts in total. A model over 100,000 parameters fails at once (not retried).
- The watchdog restarts a pipeline whose orchestrator died or whose heartbeat is older than 15 min, at most
  2 times per stage; after that the state becomes `failed` with the reason. A manual relaunch resets the count.
- At the end the orchestrator compares planned and completed runs for every stage and writes
  `logs/pipelines/<plan>/report.md` (missing runs listed by name with the reason, retried runs noted) and
  `results.csv`, and rebuilds `logs/experiments.csv`.

## Writing a plan

```python
from experiments.pipeline import Stage, Pause, make_run, cv_runs

PLAN = 'stage2_baselines'                     # = file name
TRAIN = {'n_epochs': 30, 'batch_size': 128, 'learning_rate': 2e-3, 'optimizer': 'adamw',
         'weight_decay': 5e-4, 'scheduler': 'onecycle', 'augment': 'basic', 'num_workers': 4, 'amp': True}

def screen(ctx):                              # runs of a stage (may read earlier results through ctx)
    return [make_run('cnn16', {'arch': 'simple_cnn', 'channels': [16, 32, 64]}, TRAIN,
                     split='holdout', seed=s, expected_minutes=3) for s in (0, 1)]

def pick(ctx):                                # automatic decision after the stage
    best = ctx.table('screen').groupby('name').final_val_acc.mean().idxmax()
    ctx.save_json('selection', {'rule': 'highest mean hold-out val acc', 'best': best})
    # or: return Pause('why a person must decide')

def stages():
    return [Stage('screen', runs=screen, after=pick),
            Stage('cv', runs=lambda ctx: cv_runs(ctx.load_json('selection')['best'], ..., TRAIN))]
```

- `model` goes to `Net(**model)` (architectures are registered in `submission/architectures.py`); `train`
  holds keyword arguments of `train_fashion_model` (an unknown key fails the run loudly).
- run ids are `<name>__<holdout|cvK|full>__s<seed>`. Changing a config means giving it a new name: reusing a
  name with a different config stops the orchestrator instead of overwriting results.
- Stage `runs` and `after` hooks must be deterministic and quick (they are re-run on resume; a hook that
  takes over 15 min looks hung to the watchdog).
- Selection uses the **final-epoch** validation accuracy (`final_val_acc`), not the best epoch, which would
  be an optimistic, val-tuned number. `best_val_acc` / `best_epoch` are logged for diagnosing over-training.

## Dry run

`python -m experiments.dry_run --plan experiments/plans/<plan>.py [--fail 0.02]` goes through every stage's
`runs()` and after-hook with fake results (deterministic in the config), in a temporary folder: it checks run
counts, unique run ids and hook logic before anything trains, and runs the plan twice to confirm the run lists
are identical (resuming needs that).

## Stage 3 additions

- `stage3_space.py`: the eight families' shape spaces, `fit_width` (largest width that fits a parameter
  budget), `propose` (Optuna TPE proposals rebuilt from saved results with a fixed seed, so resuming gives
  the same proposals). Fits are cached in `logs/pipelines/stage3_arch/fit_cache.json`
  (`python -m experiments.stage3_space --precompute` fills it; a missing fit is computed in a subprocess), so the
  orchestrator never imports torch.
- `test_architectures.py`: forward / backward / parameter-count checks of every family and attention variant.
- `plans/stage3_arch.py`: the architecture search; `plans/stage3_smoke.py`: 2-epoch timing of every family.

## Stage 4 additions

- `stage4_space.py`: the training-recipe search space, recipe to `Net` / `train_fashion_model` kwargs, and `propose`
  (Optuna TPE rebuilt from saved results with a fixed seed, as in stage 3).
- `plans/stage4_recipe.py`: the recipe search, confirmation, ablation and long training; `handoff.json` is the output for
  stage 5. `stage4_report.py` writes the tables and figures. `plans/stage4_smoke.py` and `plans/stage4_speed.py` are the
  checks run before it. Summary: `logs/stage4_summary.md`.
- `test_training_features.py`: CPU checks of MixUp / CutMix, EMA and channels_last, including the marker-style 30-image run.
- Speed: these small models are limited by the CPU queuing GPU work, not by data loading, so stage 4 used `num_workers` 1
  and `-Parallel 3` (about 5.9 GB of commit per run). A plan's queue should alternate models: three MobileNetV2 runs at
  once are slower than a mix.

## Tested in stage 1 (2026-10-31)

- `plans/stage1_selftest.py`: an over-budget model (failed at once), a timed-out run (killed, 3 attempts),
  a bad config (3 attempts) and a good run; the report lists the 3 failures with reasons.
- `plans/stage1_smoke.py`: hold-out screen, automatic pick, 5-fold CV. Started through `launch.ps1`; the
  orchestrator was killed mid-stage (watchdog restarted it, orphaned runs were killed and rerun) and then
  made to look hung (watchdog killed and restarted it); the pipeline finished 7/7.
- `plans/stage1_bench.py`: speed settings, see `logs/pipelines/stage1_bench/speed.md`.
