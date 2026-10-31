# Stage 1: data, validation splits, experiment framework

Date: 2026-10-31. Status: DONE. How to use the framework: `experiments/README.md`.

## 1. Data (training set only; the official test set was not opened)

Full output: `logs/stage1_data/data_report.md`, `data_stats.json`, figures in the same folder.

| Fact | Value | Consequence |
|---|---|---|
| Class balance | 6,000 images in each of the 10 classes | accuracy is a fair metric; stratifying keeps every split balanced |
| Pixel mean / std ([0, 1] scale) | 0.2860 / 0.3530 | `Normalize((0.2860,), (0.3530,))` in both transforms |
| Per-split mean / std vs full | max difference 0.00047 / 0.00022 | full-train constants leak nothing meaningful into validation |
| Zero (background) pixels | 50.2 % | black background; RandomCrop pads with 0, the same as the background |
| Exact duplicate images | 0 groups | no need for grouped splits |
| Nearest class mean (raw pixels) | 69.03 % hold-out val | pixel-space reference |
| PCA-50 + 5-NN | 86.18 % hold-out val | "no neural network" reference |
| Most confused (PCA + 5-NN) | Shirt->T-shirt 170, Pullover->Coat 132, Coat->Pullover 118, Shirt->Pullover 103 of 1,000 each | Shirt recall only 62 %: the four upper-body classes are the hard part |
| Most similar class means | Coat/Shirt 0.967, Pullover/Coat 0.958, Pullover/Shirt 0.948 | same four classes |

## 2. Validation splits (`experiments/splits.py`, saved in `experiments/splits/`)

Seed 64501, stratified, saved once (`--check` re-creates them and confirms they are identical).

- `holdout`: 50,000 train / 10,000 val (1,000 per class): screening.
- `cv` folds 0-4: 48,000 / 12,000 (1,200 per class): final comparison, mean +/- std.
- `full`: 60,000, no validation: the final model.

## 3. Changes to the submitted code

- `submission/fashion_training.py`: `train_fashion_model` keeps its signature and gains keyword-only arguments
  (explicit `train_indices` / `val_indices`, stratified `val_fraction` split with a fallback for the 30-image
  check, optimizer adam/adamw/sgd, weight decay on weights only, scheduler onecycle/cosine+warmup,
  label smoothing on the training loss only, augmentation presets/dicts, DataLoader workers, bf16 AMP,
  per-epoch callback). Validation images are transformed once and kept in memory. The returned state_dict is on
  the CPU. `get_transforms` adds `Normalize`; training augmentation options: RandomCrop with padding,
  horizontal flip, rotation, TrivialAugmentWide / RandAugment / AutoAugment, RandomErasing.
- `submission/architectures.py` (new): a registry of model families (`mlp`, `simple_cnn` so far).
  `Net(arch=..., **kwargs)` builds any of them; `Net()` builds `DEFAULT_ARCH` = MLP with 120 hidden units
  (95,410 parameters), a placeholder until the model is chosen.
- `submission/engine.py`: train / evaluate loops with AMP, per-batch scheduler steps, training accuracy.
- `uv run model_calls.py`: TRAINING_CHECK PASSED, PARAMETERS 95410 (ACCURACY_CHECK fails: 1-epoch placeholder).
- Docker (fresh zip, `docker build` + `docker run --network=none`): TRAINING_CHECK PASSED; torch 2.14.1+cpu;
  optuna is not installed in the image (dev group).
- `uv add --dev optuna` (5.0.0): the lock only gained entries (+122 lines), still revision 5, torch entries unchanged.

## 4. Experiment framework tests

| Test | Result |
|---|---|
| `stage1_selftest` (foreground) | over-budget model failed at once (101,770 > 100,000, not retried); 25-s timeout killed 3 times; bad config failed 3 times; good run completed. Report: 1/4 completed, the 3 missing runs listed with reasons |
| `stage1_smoke` via `launch.ps1` | orchestrator killed mid-stage -> watchdog restarted it, orphaned runs killed and rerun; then made to look hung -> watchdog killed and restarted it (restart 2/2); finished 7/7. Hold-out pick: cnn16-32-64 (0.8721, 3 epochs) over mlp120 (0.8362); its 2-epoch CV: 0.8473 +/- 0.0037 |
| `stage1_bench` | 18/18 runs, see below |

## 5. Speed (`logs/pipelines/stage1_bench/speed.md`)

simple_cnn 32-64-128 (94,186 parameters), hold-out training set, batch 128.

| Setting | Steady epoch (train + val) |
|---|---|
| 0 / 2 / 4 / 8 DataLoader workers | 15.9 / 6.7 / 3.5 / 2.3 s |
| 4 workers without AMP | 3.6 s (AMP makes no difference: the loader is the bottleneck) |
| 4 workers, batch 256 | 3.4 s |
| TrivialAugmentWide, 4 / 8 workers | 6.1 / 3.2 s |
| 1 / 2 / 4 runs sharing the GPU (4 workers each) | 3.4 / 3.9 / 5.6 s per run; total throughput 1x / 1.9x / 2.9x |

Fixed cost per run: about 8 s to start the process plus about 15 s (4 workers) to 25 s (8 workers) of
worker start-up in the first epoch (Windows spawns each worker and re-imports torch).

Defaults for the next stages: `num_workers=4`, `amp=True`, 3-4 runs in parallel (`-Parallel 3`, or 4 for
light augmentation). A 30-epoch run of this model takes about 2 min alone, about 3 min when 4 share the GPU.

## 6. Decisions (for the interview)

- Hold-out for screening, 5-fold stratified CV for the final few candidates, test set used once at the end.
- Select on the last-epoch validation accuracy, not the best epoch (picking the best epoch tunes on validation).
- Normalisation from the 60,000 training images (per-fold differences < 0.0005).
- Weight decay is not applied to biases and BatchNorm parameters.
- Label smoothing changes only the training loss; validation loss stays plain cross-entropy, comparable across runs.

## 7. AI use (for the submission statement)

Claude designed and wrote the splits, the training-function extensions, the run/orchestrator/watchdog
framework and the plans, and ran all tests. Codex (gpt-6.1-sol, reasoning effort high) wrote the first
version of `experiments/explore_data.py` (data exploration figures and statistics); Claude reviewed it,
removed sandbox workarounds, corrected one conclusion sentence and ran it (Codex's sandbox could not run the venv).

## 8. Left in place

- Scheduled tasks `COMP64501-stage1_smoke`, `COMP64501-stage1_bench` (on demand only) and `COMP64501-watchdog`
  (every 10 min for 30 days; it does nothing while no pipeline is running). Remove with `Unregister-ScheduledTask`.
- `submission/model_weights.pth` is the 1-epoch placeholder (not committed).
