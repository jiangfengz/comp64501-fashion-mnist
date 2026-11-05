# Experiment framework

Everything used to choose the model lives here. The submitted code is only `submission/`
(model + `train_fashion_model`); these scripts call that same function, so the final weights come from
exactly the code that was validated. Model selection uses only training data; stage 6 has a separate,
guarded official test evaluation after the final weights are published.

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

- **Manual relaunch** from stopped, paused, failed or finished: run the same `launch.ps1` command again.
  It first calls `python -m experiments.resume --plan <plan>` to remove STOP, set desired_state running,
  reset watchdog_restarts (preserving claude_retries), and give a dead orchestrator five minutes of recovery
  grace. Valid completed runs are skipped using the rules below. Automatic starts only enter from running
  or interrupted; terminal states require this manual resume step.
- A run that already used its 3 attempts is reported as failed and not retried. Attempts are recorded before
  launch so a crash cannot lose one. To intentionally grant new attempts after fixing a cause, rename
  `attempts.json` and preserve it as the record. Changed fingerprints archive attempts and get a fresh budget.
- **One pipeline at a time, and mind the commit charge.** Each run commits about 3.9 GB (main process with
  CUDA) plus about 1.6 GB per DataLoader worker (Windows spawns workers and each re-imports torch): about
  10 GB with 4 workers. Other programs on the laptop hold about 24 GB of the 49.4 GB commit limit (32 GB RAM +
  page file). Two pipelines at `-Parallel 3` (6 runs) used it up on 2026-10-31: 8 runs failed with
  `MemoryError`, error 1455 ("paging file too small") and CUDA initialisation errors. Stage 3 runs 2 runs x 3
  workers. Check before raising it: `(Get-Counter '\Memory\Committed Bytes','\Memory\Commit Limit').CounterSamples`.
  The orchestrator itself should not import torch (about 2.4 GB for the whole pipeline).
- **Stop**: `.venv\Scripts\python -m experiments.stop --plan <plan>` writes STOP and desired_state stopped first,
  ends the task, kills matching recorded processes, waits up to 60 seconds, then writes state stopped.
  Merely ending the task leaves the pipeline eligible for watchdog recovery.
- **Remove the tasks** when done: `Unregister-ScheduledTask -TaskName COMP64501-<plan> -Confirm:$false`
  (and `COMP64501-watchdog`).
- Short plans can also run in the foreground: `.venv\Scripts\python -m experiments.orchestrate --plan ...`.
  For a terminal status, first run `python -m experiments.resume --plan <plan>`.
- The laptop must stay plugged in. The main orchestrator thread requests continuous idle-sleep prevention
  (`SetThreadExecutionState`) and logs a failure if Windows rejects it. Launch keeps the battery warning.
- Tasks run as the current user with **LogonType Interactive**, so that account must stay logged on. The
  orchestrator has no trigger: launch and the watchdog start it on demand. It has no execution time limit,
  and retries task failures three times, five minutes apart. The watchdog repeats every ten minutes without
  expiry (a ten-year fallback if Windows materialises a finite duration), also runs at logon, and has WakeToRun.
  Launch reads both tasks back and prints state, repetition, restart count, execution limit and account settings.
- These measures cannot guard against **lid-close or manual sleep, Windows Update restart, or shutdown**.
  Recovery after login still requires Windows and the scheduled tasks to be available.

## What happens during a run

- Every entry checks STOP, desired_state, state and an OS single-instance lock. Rejected starts log the reason,
  exit 0 and leave status.json unchanged. Accepted entries get a new attempt_id and clear recovering_since.
- `logs/pipelines/<plan>/status.json` is merged under a short OS lock and replaced atomically, separately from
  the lifetime single-instance lock. Main-loop heartbeats are written at least every 30 seconds, including
  while a hook uses `ctx.run_command`. Windows sharing failures are retried; heartbeat lock timeouts are logged
  and retried next tick. Fields are:
  - Identity: `plan`, `plan_file`, `argv`, `task_name`, `pid`, `pid_create_time`, `attempt_id`.
  - Stage/counts: `stage`, `stage_index`, `n_stages`, `stages_finished`, `done`, `total`, `failed`, `running`, `queued`.
  - Timing: `first_started_at`, `started_at`, `last_heartbeat`, `last_progress_at`, `eta_minutes`, `eta`.
  - Control: `state`, `desired_state`, `recovering_since`, `message`, `reason`, `audit`.
  - Progress: `progress: {run_id: {epoch, n_epochs}}`, refreshed roughly every 30 seconds.
  - Recovery: `watchdog_restarts: {stage: count}` (old `restarts` is read too) and
    `claude_retries: {key: count}` (preserved; only people or repair scripts edit its counts).
  State is running, paused, finished, failed, interrupted or stopped; desired_state is running or stopped.
  Heartbeat means the orchestrator is alive; last_progress_at changes when an epoch advances or a run ends.
- `logs/pipelines/<plan>/orchestrator.log`: every start, finish, retry and failure.
- `logs/runs/<plan>/<run_id>/`: `config.json`, `status.json` (running / completed / failed / interrupted,
  written in a `finally`), `metrics.csv` (one row per epoch), `stdout.log`, `stderr.log`, `attempts.json`,
  `weights.pth` and `val_predictions.npy` (not in git), and `summary.json`, written last = the completion marker.
- Each run records an attempt_id, PID and creation time; recovery checks the identity before killing it.
  Runs time out after 3x expected_minutes (at least 10 min, unless timeout_s is set), or fail with outcome
  `no_progress` after `no_progress_s` without a run heartbeat (default 1200 s, measured from the later of job
  start and run heartbeat). These use the normal retry path: at most 3 attempts in total across restarts.
  Over-parameter-budget runs are not retried.
- New-format completion requires matching config_hash and fingerprint; non-empty metrics.csv, weights.pth
  when requested, and val_predictions.npy outside split full; finite final_val_acc within [0, 1] outside split
  full; matching n_epochs; and params within max_params. A changed config still raises “give it a new name”.
  **Legacy summaries without fingerprint remain config-hash-only**, preserving stages 1–4 resumability.
- Invalid summary, status and result artefacts are moved to
  `logs/runs/<plan>/_archive/<run_id>/<timestamp>/`, never deleted. attempts.json moves too when the fingerprint
  changed. Before retry, leftover partial artefacts are archived; stdout.log, stderr.log and attempts.json stay.
  aggregate.py's fixed-depth glob does not see the archived summaries.
- ETA uses elapsed seconds per observed epoch for each config name in this attempt and stage, then the stage
  mean, then expected_minutes/n_epochs. Remaining queued/running epochs are divided by parallelism, with
  `Stage.later_minutes` (default 0) added as a plan hint for later work.
- At finish, pause and failure the orchestrator uses the same completion check to audit every stage and writes
  `logs/pipelines/<plan>/report.md` (missing runs listed by name with the reason, retried runs noted) and
  `results.csv`, and rebuilds `logs/experiments.csv`. Failure reporting is best effort and cannot replace the
  original exception. Chinese end notifications are best effort and cannot change the outcome.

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
- Stage `runs` and `after` hooks must be deterministic (they are re-run on resume). Keep in-process work quick;
  use `ctx.run_command(args, timeout_s, log_name)` for long subprocess work so the main thread heartbeats.
  Both streams go to `<pipeline>/<log_name>.log`; it kills on timeout and returns an exit code, or None on
  timeout. A dry context only logs the command and returns 0. Existing Context/Stage call signatures still work.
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

## Stage 5 additions

- `fingerprint.py` hashes sorted relative names and file contents without importing torch. Result-affecting
  code is exactly **submission/*.py, model_calls.py, experiments/run_one.py and experiments/splits.py**.
  Scheduling, reporting and plan files, and model_weights.pth, are deliberately excluded. Data inputs are
  `data/FashionMNIST/raw/train-images-idx3-ubyte`, `data/FashionMNIST/raw/train-labels-idx1-ubyte` and
  `experiments/splits/fashion_mnist_splits.npz`; missing files hash as missing. Dependencies are the Python
  version and installed torch, torchvision, numpy and scikit-learn versions. The existing config_hash stays
  separate. A run stores its initial fingerprint and recomputes it uncached immediately before summary.json;
  if inputs changed during the run, it fails without a summary.
- STOP is durable intent to stop; desired_state records intent in status.json; `resume.py` prepares a manual
  relaunch. Auto-starts never resume paused, finished, failed or stopped states. Creation times protect against
  PID reuse, and separate OS locks protect status writes and single-instance ownership.
- The watchdog intervenes only for an eligible running pipeline with a heartbeat older than ten minutes or
  a missing/mismatched process, or an interrupted pipeline with no live orchestrator after five minutes of
  recovery grace. It records a restart before cleanup, permits two restarts per stage, then marks failed and
  notifies. Issuing a start command is not success: the new entry must clear recovering_since.
  **10-minute heartbeat limit + 10-minute check period + 5-minute grace = 25 < wait.py's 30-minute limit.**
  `wait.py --max-minutes` defaults to and is capped at 120. Actions go to `logs/pipelines/watchdog.log`.
- `notify.py` uses Windows PowerShell 5.1 for Chinese reminder toasts with a system dismiss button. It records
  Windows' notification Setting and appends every attempt to `logs/pipelines/notifications.log`, the fallback
  when a toast is lost or notifications are disabled. Test with `python -m experiments.notify --test`, including
  under the actual scheduled-task account.
- `python -m experiments.test_framework` checks locking, status races, PID identity, completion/archives,
  fingerprint inputs, recovery decisions, notification fallback and hook subprocesses. It uses stdlib and
  disposable directories, with no training, real logs, task registration or real toasts.
- `plans/stage5_smoke.py` is the scheduled-task acceptance plan: three 3-epoch MLP holdout runs and a five-second
  hook via run_command. Launch it explicitly with the usual command before the long run. Unit tests cannot
  establish GPU execution, toast delivery or scheduler behaviour.
- The task account remains Interactive: the user must be logged on. Idle-sleep prevention and WakeToRun do
  not protect against lid-close/manual sleep, updates or shutdown.

## Stage 6 additions

- `plans/stage6_final.py`: one 200-epoch run on all 60,000 images, no validation set, seed 0 fixed before
  the result, using stage 5's `final_config.json`. Checks, publication and the official test run unattended.
  `plans/stage6_smoke.py` uses two epochs and publishes only to a path under `logs/runs/stage6_smoke/`.
- `stage6_finish.py`: checks submitted defaults, the run configuration, strict weight loading, parameter
  and file-size limits, the marker's dummy-data and transform checks, and float32 training-set accuracy
  and CPU/GPU agreement. It archives different previous weights before publication, verifies the SHA256,
  checks CPU predictions after reloading, and writes `final_weights.json`.
- `final_test.py`: the one-shot official test evaluation. It verifies the published hash and explicit flip
  choice, and writes `test_started.json` before accessing the test data. That file blocks a retry even after
  a crash; a person must inspect it and decide. `test_result.json` records CPU accuracy, per-class recall,
  the confusion matrix, GPU consistency when available, and plain-body accuracy for the write-up only.
  The accuracy through `Net.forward` counts, and the result is not used for any further choice.
- `FLIP_AVERAGE` is now True. Any `Net` evaluation through `forward`, including `val_acc` from
  `train_fashion_model`, averages logits with horizontal flips (`posthoc_eval` calls `model.body`, so it still compares plain and flip). These numbers are no
  longer comparable with earlier plain evaluations without explicitly saying so.
- After the final run, editing any fingerprinted file means `launch.ps1` must not be run again on
  `stage6_final`: a relaunch would archive the result and retrain. `test_stage6.py` contains CPU-only
  checks using dummy data and temporary files, without evaluating the official test set.

## Tested in stage 1 (2026-10-31)

- `plans/stage1_selftest.py`: an over-budget model (failed at once), a timed-out run (killed, 3 attempts),
  a bad config (3 attempts) and a good run; the report lists the 3 failures with reasons.
- `plans/stage1_smoke.py`: hold-out screen, automatic pick, 5-fold CV. Started through `launch.ps1`; the
  orchestrator was killed mid-stage (watchdog restarted it, orphaned runs were killed and rerun) and then
  made to look hung (watchdog killed and restarted it); the pipeline finished 7/7.
- `plans/stage1_bench.py`: speed settings, see `logs/pipelines/stage1_bench/speed.md`.
