# Stage 3: architecture search

Dates: 2026-10-31 04:36 to 2026-11-01 07:53 (paused by the student 00:21-02:48). Status: DONE, 373/373 planned runs
completed (347 distinct runs; the confirm stage reuses the search's seed-0 runs), 0 failed for good, 47.6 GPU-hours of
training. All numbers are final-epoch validation accuracy on the fixed splits (seed 64501); the official test set
was not used.

Full tables and figures: `logs/pipelines/stage3_arch/stage3_results.md` (written by `experiments/stage3_report.py`),
figures `fig_params_vs_acc.png`, `fig_scaling.png`, `fig_search_progress.png`, `fig_lr_check.png`,
`fig_cv_curves.png`; decisions in `family_lr.json`, `search_summary.json`, `family_ranking.json`,
`candidates.json`, `cv_summary.json` in the same folder.

## 1. What was run

Every model trained with stage 2's standard recipe (AdamW, OneCycle, wd 5e-3, 30 epochs, batch 128, basic
augmentation, bf16 AMP) on the hold-out split, except the final CV.

| Stage | Runs | What |
|---|---|---|
| lr_check | 48 | each family's default shape at peak lr 1e-3 / 3e-3 / 1e-2, 2 seeds |
| search0-3 | 172 | Optuna TPE over each family's shape space, seed 0: 8 random + 3 x 5 guided shapes + the default = 24 per family (the 12-shape plain-CNN space run in full) |
| confirm | 72 (48 new) | each family's 3 best shapes, seeds 0-2 |
| scaling | 48 | each family's best shape refitted to 25k and 50k parameters, 3 seeds |
| attention | 18 | the 2 best convolutional families with SE / ECA / CBAM in every block (width refitted to 100k), 3 seeds |
| cv | 15 | the best configuration of each of the 3 best families, 5 folds |

- Families (`submission/architectures.py`, search spaces in `experiments/stage3_space.py`): plain CNN (VGG-style
  stages of Conv-BN-ReLU + max-pool), ResNet (basic blocks), MobileNetV2 (inverted residuals), GhostNet,
  ShuffleNetV2, ConvNeXt, ConvMixer, ViT (convolutional stem or patch embedding). All end in global average pooling
  and one linear layer.
- **Width is not searched.** For every shape the width is set to the largest that fits 100,000 parameters
  (binary search with the marker's own `count_parameters`), so the search compares shapes at equal size: deeper
  and narrower against shallower and wider. The searched choices are blocks per stage, kernel size, expansion
  ratio, channel growth between stages (1.5 or 2), stem, attention on/off, activation.
- Equal search budget per family (24 trials), so the family comparison is fair.

Changes from the plan: the search used 1 seed per shape and spent the saving on more shapes, then gave the 3 best
of each family 2 more seeds (against the winner's curse of a 1-seed search). DataLoader workers 3 instead of 4 and
2 runs in parallel, because of memory (section 5).

## 2. Results

Learning rate (2 seeds, default shapes): every family was best at the largest rate tried, 1e-2 (ViT 91.84,
ConvNeXt 93.53, ResNet 94.38, ...); 1e-3 was 0.25 (plain CNN) to 1.7 (ConvNeXt) points worse. So no family was handicapped
by stage 2's rate, but 1e-2 is the edge of the grid: stage 4 should also try higher rates.

Best configuration per family (3 seeds, hold-out; stage-2 reference: CNN 16-32-64, 24,058 params, 92.51 %):

| Family | Mean +/- std (%) | Params | Configuration |
|---|---|---|---|
| MobileNetV2 | **95.00 +/- 0.14** | 98,450 | widths 20-28-42, blocks 2-3-2, expansion 6, kernel 5, ReLU6 |
| GhostNet | 94.90 +/- 0.22 | 98,244 | widths 38-76-154, blocks 2-3-1, expansion 2, SE |
| ShuffleNetV2 | 94.77 +/- 0.12 | 99,578 | widths 48-96-194, blocks 1-4-3, kernel 3 |
| Plain CNN | 94.77 +/- 0.07 | 97,896 | channels 22-34-50, 3 convs per stage |
| ResNet | 94.60 +/- 0.07 | 95,122 | widths 20-28-42, blocks 3-1-2 |
| ConvMixer | 94.59 +/- 0.15 | 98,890 | width 96, depth 8, kernel 5, patch 1 |
| ConvNeXt | 93.47 +/- 0.14 | 98,616 | widths 16-30-60, depths 2-2-2, kernel 7 |
| ViT | 91.98 +/- 0.32 | 89,506 | dim 44, depth 5, 4 heads, conv stem, patch 2 |

Attention (3 seeds, width refitted to 100k): MobileNetV2 none 95.00, ECA 94.98, SE 94.82, CBAM 94.77; GhostNet SE
94.90, ECA 94.97, none 94.74, CBAM 94.69. Every difference is within 0.25 points, i.e. within seed noise: attention
buys nothing measurable at this size. (The parameters SE/CBAM take are taken from the width.)

5-fold CV (seed 0):

| Candidate | Params | CV mean +/- std (%) | Final train acc (augmented) | s/epoch (2 runs sharing the GPU) |
|---|---|---|---|---|
| MobileNetV2 20-28-42, 2-3-2, t6, k5 | 98,450 | **94.68 +/- 0.30** | 97.03 % | 24.8 |
| GhostNet 44-88-174, 2-3-1, t2, ECA | 99,857 | 94.57 +/- 0.29 | 96.81 % | 17.9 |
| ShuffleNetV2 48-96-194, 1-4-3 | 99,578 | 94.38 +/- 0.35 | 96.06 % | 10.9 |
| Stage-2 reference CNN 16-32-64 | 24,058 | 92.40 +/- 0.43 | 92.80 % | 4.1 |

Scaling (3 seeds, each family's best shape): MobileNetV2 94.24 % at 22k, 94.65 % at 49k, 95.00 % at 98k; GhostNet
94.26 / 94.51 / 94.90; ConvMixer 94.17 / 94.41 / 94.59; plain CNN 93.80 / 94.31 / 94.77; ResNet 93.17 / 94.07 / 94.60.

Out-of-fold recall (all 60,000 images, the three candidates): Shirt 83.6-84.4 %, T-shirt 89.4-90.0 %, Pullover
92.1-92.8 %, Coat 91.8-92.8 %, the other six classes 94.1-99.3 %. Stage 2's CNN had Shirt 77.8 %, Pullover 88.7 %.

## 3. Conclusions

1. **Using the parameter budget pays: +2.3 points in CV** (92.40 -> 94.68 % for the best candidate), and the
   upper-body classes gain most (Shirt +6 points).
2. **The shape matters more than the size.** MobileNetV2's best shape at 22k parameters (94.24 %) beats stage 2's
   24k CNN by 1.7 points; doubling to 49k adds 0.4 and doubling again 0.35. Gains flatten with parameters.
3. **Full-resolution processing is the common thread.** The four best families all keep a stage at 28 x 28; where
   the search could choose, the full-resolution option won: ConvNeXt conv stem vs 2x2 patch stem +1.1 points
   (mean over trials), ViT conv stem vs patch embedding +0.9, ConvMixer patch 1 vs 2 +0.25. Depthwise-separable
   families (MobileNetV2, GhostNet, ShuffleNetV2) can afford more channels at high resolution for the same
   parameters.
4. **The top families are within noise of each other.** MobileNetV2, GhostNet and ShuffleNetV2 differ by 0.1-0.3
   points in CV with fold std 0.3; MobileNetV2 leads in hold-out (3 seeds) and CV. The plain CNN (94.77 hold-out)
   is as good as ShuffleNetV2 and 3-5x faster per epoch.
5. **Transformers and ConvNeXt lose at this scale** (ViT 91.98, ConvNeXt 93.47): 28 x 28 images, 50,000 training
   images and 30 epochs favour convolutions' built-in locality.
6. **Attention modules (SE / ECA / CBAM) do not help** within the budget (all differences < 0.25 points).
7. **The models now overfit a little**: augmented training accuracy 96-97 % vs 94.4-94.7 % validation, so
   regularisation, stronger augmentation and longer training (stage 4) have room to help.
8. Seed noise is unchanged: seed std 0.01-0.4 points on the hold-out split, fold std 0.3-0.35 points; a 1-seed
   search winner overstates its 3-seed mean by up to 0.4 points (the winner's curse, visible in the confirm
   table).

## 4. Handoff to stage 4

Candidates, in order (model kwargs in `logs/pipelines/stage3_arch/candidates.json`):

1. MobileNetV2 `{'arch': 'mobilenetv2', 'widths': [20, 28, 42], 'blocks': [2, 3, 2], 'strides': [1, 2, 2],
   'expansion': 6, 'kernel_size': 5, 'stem_width': 16, 'activation': 'relu6'}`: 98,450 params, CV 94.68 +/- 0.30.
2. GhostNet `{'arch': 'ghostnet', 'widths': [44, 88, 174], 'blocks': [2, 3, 1], 'strides': [1, 2, 2],
   'expansion': 2, 'kernel_size': 3, 'stem_width': 16, 'attention': 'eca'}`: 99,857 params, CV 94.57 +/- 0.29.
3. ShuffleNetV2 `{'arch': 'shufflenetv2', 'widths': [48, 96, 194], 'blocks': [1, 4, 3], 'strides': [1, 2, 2],
   'kernel_size': 3, 'stem_width': 16}`: 99,578 params, CV 94.38 +/- 0.35.

- Possible fourth / fast proxy: the plain CNN 22-34-50 with 3 convs per stage (94.77 hold-out, 5 s per epoch).
- Hedge for the efficiency mark: MobileNetV2's shape at 22k parameters already reaches 94.24 % (hold-out).
- lr 1e-2 was the edge of the grid for every family: include higher peak rates in the stage-4 search.
- Time per epoch with 2 runs sharing the GPU: MobileNetV2 ~18-25 s, GhostNet ~18 s, ShuffleNetV2 ~11-12 s,
  plain CNN ~5 s. Stage 4's longer training (100-200 epochs) will take 0.5-1.5 h per run for the top candidates.

## 5. Incidents

- **Memory.** One run commits ~3.9 GB (main process with CUDA) + ~1.6 GB per DataLoader worker (Windows spawns
  workers and each re-imports torch); other programs held ~21-26 GB of a commit limit that moved between 42 and
  49 GB (system-managed page file). 2 runs x 4 workers left 2.4 GB in the smoke test, so stage 3 used 3 workers
  and kept torch out of the orchestrator (fit cache + subprocess). On 10-31 13:19 the page file had shrunk and only
  0.9 GB was free; the pipeline went to 1 parallel run, and back to 2 at 13:44 after the student closed other apps.
- **Stopping.** Stopping the task and killing the processes was not enough: the watchdog restarted the smoke test
  (state still 'running'). `experiments/stop.py` now sets the state to 'stopped' first.
- **Pause.** Paused by the student 00:21-02:48 on 11-01 with `stop.py`; the resume skipped the 283 completed runs,
  reran the 2 killed ones, and Optuna proposed exactly the same shapes as before (rebuilt from saved results).
- **One CUDA error.** A MobileNetV2 scaling run (50k, seed 1) hit "illegal memory access" in epoch 1; seeds 0 and 2
  of the same config completed, and the automatic retry completed.
- **Missed check-ins.** Claude's session timers did not wake the thread for most of the run (see CLAUDE.md section
  6); the pipeline itself never stalled.

## 6. Design decisions (for the interview)

- Compare families at equal parameter count by fitting the width to the budget, so that "which family" is not
  confounded with "which size".
- Give every family the same search budget and its own learning rate check, so the ranking is fair to families
  that prefer lower rates (transformers).
- Search with 1 seed, confirm the top 3 with 3 seeds: more shapes for the same compute, and the confirmation
  removes the optimism of picking the best of many noisy single runs.
- Re-check the winners with 5-fold CV before handing them on; treat differences under ~0.3 points as ties.
- Keep 3 candidates from different families for stage 4, because they may respond differently to augmentation
  and regularisation.

## 7. AI use (for the submission statement)

Claude designed the search (families, spaces, budget fitting, stages), wrote `experiments/stage3_space.py`, the
plan files, `dry_run.py`, `stop.py`, `wait.py`, ran and monitored the pipeline, handled the incidents and wrote this
summary. Codex (gpt-6.1-sol, reasoning effort xhigh) wrote the seven new model families and the attention modules in
`submission/architectures.py`, `experiments/test_architectures.py` and `experiments/stage3_report.py` from Claude's
specifications; Claude reviewed them, restored two docstrings Codex had dropped, made the report write to a given
folder (for dry runs), and ran all tests (42 configurations passed).
