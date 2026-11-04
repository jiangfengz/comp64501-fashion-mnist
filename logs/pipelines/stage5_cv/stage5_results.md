# Stage 5: five-fold cross-validation

Generated: 2026-11-04T21:28:49+00:00.

Accuracies are percentages with two decimals; differences are percentage points. All standard deviations are sample standard deviations (ddof=1); fewer than two values gives N/A. Partial means are provisional and show their available counts. Numeric records: [stage5_results.json](stage5_results.json).

## Result

The final choice and its CV accuracy come from final_config.json, including its EMA decision. The flip result averages seeds within each fold before computing the mean and standard deviation over folds.

Configuration: **mbv2-e3416c4c_e200**; parameters: 98450; epochs: 200. CV: **95.30 +/- 0.14%** (raw; 15 runs).

Reason: tie (gap 0.015 points < paired std 0.124): the simpler one. EMA: dropped; exact-pair gain 0.01 +/- 0.05 points over 15 pairs.

Recipe: sgd lr 0.0204 wd 0.00195, bs 128, onecycle, ls 0.066, crop 2 + flip, erase 0.262, drop 0.121.

Saved EMA weights with flip averaging (final-weight CV unavailable): 95.55 +/- 0.14% over 15/15 runs; per-fold counts [3, 3, 3, 3, 3].

## Five configurations, 5 folds, seed 0

The table ranks available seed-0 means, best first; an incomplete five-fold mean cannot enter the plan's selection. Stage-4 references use three hold-out seeds at the listed length: the two extra recipes use 60 epochs, whereas their CV runs use 120 epochs.

| Configuration | Source | Description | Params | Epochs | Folds | CV mean +/- std (%) | Folds 0-4 (%) | Raw mean (%) | Float32 mean (%) | Flip mean (%) | n raw / float32 / flip | Stage-4 hold-out (%) | CV minus hold-out (points) | Minutes / run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ghost-b8de1dae_e120 | stage 4 handoff | adamw lr 0.00308 wd 0.0955, bs 64, cosine, ls 0.022, crop 2 + flip, erase 0.283, mixup, ema, drop 0.011 | 99857 | 120 | 5 | 95.32 +/- 0.22 | 95.09, 95.53, 95.08, 95.44, 95.47 | 95.31 | 95.31 | 95.48 | 5/5/5 | 95.66 (e120, n=3) | -0.34 | 67.70 |
| mbv2-e3416c4c_e200 | stage 4 handoff | sgd lr 0.0204 wd 0.00195, bs 128, onecycle, ls 0.066, crop 2 + flip, erase 0.262, ema, drop 0.121 | 98450 | 200 | 5 | 95.30 +/- 0.18 | 95.21, 95.38, 95.04, 95.37, 95.53 | 95.28 | 95.30 | 95.53 | 5/5/5 | 95.61 (e200, n=3) | -0.31 | 81.04 |
| shuffle-b3a5f97b_e200 | stage 4 handoff | adamw lr 0.0142 wd 0.0225, bs 128, onecycle, ls 0.139, crop 2 + flip, erase 0.367, ema, drop 0.025 | 99578 | 200 | 5 | 95.24 +/- 0.19 | 94.93, 95.19, 95.29, 95.45, 95.33 | 95.25 | 95.23 | 95.45 | 5/5/5 | 95.55 (e200, n=3) | -0.31 | 61.03 |
| ghost-2f852c3d_e120 | mid-range recipe from the stage 4 search | adamw lr 0.0173 wd 0.0144, bs 128, cosine, ls 0.013, crop 1 + flip, erase 0.293, ema, drop 0.064 | 99857 | 120 | 5 | 95.22 +/- 0.24 | 94.99, 95.33, 94.95, 95.32, 95.50 | 95.25 | 95.21 | 95.46 | 5/5/5 | 95.51 (e60, n=3) | -0.30 | 54.59 |
| mbv2-d863a9c0_e120 | stage 4's hand-written 'modern' recipe | adamw lr 0.01 wd 0.005, bs 128, onecycle, ls 0.1, crop 2 + flip, erase 0.25, ema | 98450 | 120 | 5 | 95.21 +/- 0.25 | 94.80, 95.25, 95.17, 95.43, 95.41 | 95.20 | 95.21 | 95.51 | 5/5/5 | 95.50 (e60, n=3) | -0.29 | 48.79 |

![fig cv folds](fig_cv_folds.png)

Dots are folds; the dark thick tick is the mean.

## Top two, 5 folds x 3 seeds

Fold means average seeds 0, 1 and 2; seed means average five folds. Differences pair the same fold and seed, then average within each fold; a tie requires a gap strictly smaller than the sample standard deviation of these five differences and goes to the simpler recipe.

| Configuration | Runs / 15 | Mean (%) | Std over fold means (%) | Std over seed means (%) | Fold means 0-4 (%) | Seed means 0-2 (%) | Runs per fold | Runs per seed |
|---|---|---|---|---|---|---|---|---|
| mbv2-e3416c4c_e200 | 15 | 95.31 | 0.13 | 0.04 | 95.20, 95.37, 95.16, 95.39, 95.46 | 95.30, 95.36, 95.28 | [3, 3, 3, 3, 3] | [5, 5, 5] |
| ghost-b8de1dae_e120 | 15 | 95.30 | 0.24 | 0.02 | 94.99, 95.40, 95.11, 95.44, 95.56 | 95.32, 95.30, 95.28 | [3, 3, 3, 3, 3] | [5, 5, 5] |

Paired differences (mbv2-e3416c4c_e200 minus ghost-b8de1dae_e120), folds 0-4: 0.21, -0.03, 0.05, -0.05, -0.11 points. Gap: 0.01 points; paired std: 0.12 points; 15/15 exact pairs. Tie: True; winner: mbv2-e3416c4c_e200.

![fig paired](fig_paired.png)

## EMA against raw weights

Each difference uses the final EMA and raw validation accuracies from the same completed run, across all available folds and seeds. Missing raw accuracies do not count as pairs; the winner keeps EMA only when its mean gain strictly exceeds the standard deviation of its pairs.

| Configuration | Exact pairs | EMA minus raw mean (points) | Paired std (points) |
|---|---|---|---|
| ghost-b8de1dae_e120 | 15 | 0.02 | 0.06 |
| mbv2-e3416c4c_e200 | 15 | 0.01 | 0.05 |
| shuffle-b3a5f97b_e200 | 5 | -0.01 | 0.03 |
| ghost-2f852c3d_e120 | 5 | -0.03 | 0.06 |
| mbv2-d863a9c0_e120 | 5 | 0.01 | 0.02 |

## Flip averaging

Every gain pairs averaged image/flip logits with the plain float32 prediction of the same saved weights, over all available folds and seeds. Overall values give each run equal weight; transition counts count image evaluations across runs, so repeated seeds repeat images.

| Configuration | Pairs | Mean gain (points) | Gain std (points) | Runs improved (%) | Wrong to right (images) | Right to wrong (images) | Runs with transition counts |
|---|---|---|---|---|---|---|---|
| ghost-b8de1dae_e120 | 15 | 0.18 | 0.11 | 100.00 | 1106 | 776 | 15 |
| mbv2-e3416c4c_e200 | 15 | 0.24 | 0.06 | 100.00 | 1262 | 838 | 15 |
| shuffle-b3a5f97b_e200 | 5 | 0.22 | 0.10 | 100.00 | 361 | 231 | 5 |
| ghost-2f852c3d_e120 | 5 | 0.24 | 0.08 | 100.00 | 468 | 322 | 5 |
| mbv2-d863a9c0_e120 | 5 | 0.29 | 0.06 | 100.00 | 504 | 328 | 5 |
| Overall | 45 | 0.22 | 0.09 | 100.00 | 3701 | 2495 | 45 |

The decision remains open: flip averaging would go in Net.forward in eval mode, adds no parameters, and the coursework document says to ask the TA first.

![fig flip](fig_flip.png)

## float32 against bf16

The signed difference is plain float32 accuracy minus the logged final accuracy (bf16 autocast in this plan), paired within the same run. The absolute difference measures the magnitude of numerical changes without cancellation.

| Configuration | Pairs | Float32 minus logged mean (points) | Mean absolute difference (points) |
|---|---|---|---|
| ghost-b8de1dae_e120 | 15 | 0.00 | 0.03 |
| mbv2-e3416c4c_e200 | 15 | -0.00 | 0.02 |
| shuffle-b3a5f97b_e200 | 5 | -0.01 | 0.02 |
| ghost-2f852c3d_e120 | 5 | -0.00 | 0.03 |
| mbv2-d863a9c0_e120 | 5 | 0.00 | 0.02 |

## Training length

These summaries over all available folds and seeds check that the end of the curve is flat; the length itself came from stage 4's comparison, since stopping a scheduled run early is a different schedule. Checkpoints use the exact epoch ceil(fraction x planned epochs); train accuracy uses augmented images, and the train-validation gap averages exact run pairs.

| Configuration | Runs | Final val (%) | Best-epoch val (%) | Mean best epoch | Val at 50% (%) | Val at 75% (%) | Val at 90% (%) | Val at 100% (%) | n at checkpoints | Final train (%) | Train minus val (points) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ghost-b8de1dae_e120 | 15 | 95.30 | 95.45 | 103.67 | 94.62 | 95.19 | 95.35 | 95.30 | {'50': 15, '75': 15, '90': 15, '100': 15} | 94.72 | -0.58 |
| mbv2-e3416c4c_e200 | 15 | 95.31 | 95.50 | 181.13 | 94.78 | 95.16 | 95.40 | 95.31 | {'50': 15, '75': 15, '90': 15, '100': 15} | 98.30 | 2.99 |
| shuffle-b3a5f97b_e200 | 5 | 95.24 | 95.42 | 177.40 | 94.44 | 95.12 | 95.24 | 95.24 | {'50': 5, '75': 5, '90': 5, '100': 5} | 97.68 | 2.44 |
| ghost-2f852c3d_e120 | 5 | 95.22 | 95.43 | 88.80 | 94.96 | 95.31 | 95.28 | 95.22 | {'50': 5, '75': 5, '90': 5, '100': 5} | 98.41 | 3.19 |
| mbv2-d863a9c0_e120 | 5 | 95.21 | 95.49 | 83.40 | 95.14 | 95.33 | 95.23 | 95.21 | {'50': 5, '75': 5, '90': 5, '100': 5} | 98.42 | 3.21 |

![fig curves](fig_curves.png)

Curves use seed 0 only. Validation lines show fold means with min-max bands; thin grey lines show augmented training means. The shared accuracy axis is zoomed to 90-100%.

## Per-class recall

Predictions are pooled over disjoint seed-0 validation folds for each configuration, with labels read only from the training idx1 file. Confusions use the saved validation predictions (EMA and the run's original evaluation precision), and the five largest errors are ranked by count.

| Configuration | Folds | Pooled images | T-shirt/top (%) | Trouser (%) | Pullover (%) | Dress (%) | Coat (%) | Sandal (%) | Shirt (%) | Sneaker (%) | Bag (%) | Ankle boot (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ghost-b8de1dae_e120 | 5 | 60000 | 90.72 | 99.55 | 93.57 | 95.75 | 93.85 | 99.25 | 85.28 | 98.27 | 99.53 | 97.45 |
| mbv2-e3416c4c_e200 | 5 | 60000 | 90.50 | 99.50 | 93.70 | 95.62 | 94.05 | 99.28 | 85.67 | 97.87 | 99.53 | 97.33 |
| shuffle-b3a5f97b_e200 | 5 | 60000 | 90.78 | 99.48 | 93.43 | 95.28 | 94.18 | 99.25 | 84.60 | 98.20 | 99.57 | 97.62 |
| ghost-2f852c3d_e120 | 5 | 60000 | 90.82 | 99.45 | 93.17 | 95.68 | 93.87 | 99.23 | 85.27 | 97.83 | 99.43 | 97.42 |
| mbv2-d863a9c0_e120 | 5 | 60000 | 90.70 | 99.40 | 93.62 | 95.43 | 93.55 | 99.18 | 85.25 | 97.95 | 99.57 | 97.45 |

| True class | Predicted class | Count | Share of true class (%) |
|---|---|---|---|
| T-shirt/top | Shirt | 405 | 6.75 |
| Shirt | T-shirt/top | 387 | 6.45 |
| Shirt | Pullover | 183 | 3.05 |
| Shirt | Coat | 156 | 2.60 |
| Pullover | Shirt | 139 | 2.32 |

![fig confusion](fig_confusion.png)

Cells are shares of the true class (row-normalised %). The diagonal is excluded from the colour scale and shown on white so off-diagonal errors remain visible.

## Time and completeness

Completion counts summary.json files; readable counts exclude invalid summaries. Total GPU-hours sums saved train_time_s once per unique readable run, including concurrent and recovered runs, and excludes time spent in earlier failed attempts when no duration was saved.

| Stage | Planned | Completed | Readable completed |
|---|---|---|---|
| cv | 25 | 25 | 25 |
| seeds | 20 | 20 | 20 |
| report | 0 | 0 | 0 |

Total GPU-hours: 50.83 (45/45 readable runs timed). First finished_at: 2026-11-04T04:36:18+00:00; last finished_at: 2026-11-04T21:11:52+00:00. Wall-clock hours: 17.61 (start 2026-11-04T03:35:23+00:00; includes estimated starts). Retried runs: 0.

## Notes

Missing, invalid, provisional or unusual inputs are listed below. Figure links refer only to files successfully generated by this invocation.

- Final decision drops EMA, but weights.pth/posthoc results are EMA weights. Raw-weight float32/flip CV is unavailable from these saved weights.
- Wall-clock start includes estimates from finished_at minus train_time_s where explicit starts are unavailable; retry/launch overhead may be absent.
