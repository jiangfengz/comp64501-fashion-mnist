# Stage 4: training recipe experiment

Generated: 2026-11-03T08:39:13+00:00.

186/186 unique planned runs have summary.json. 186 completed summaries are readable, including recovered runs. Validation results use final_val_acc, in percent with two decimals. Gaps are percentage points. Std is the sample standard deviation (ddof=1); n < 2 has no std. Means with fewer than three seeds are provisional. N/A means unavailable. Numeric records are in [stage4_tables.json](stage4_tables.json).

## Run accounting

A reused seed-0 search run counts in both search and confirm. Overall run totals and training time count each run ID once. Completion here means summary.json exists; unreadable summaries do not enter statistics. Unavailable manifests have N/A counts.

| Stage | Planned | Completed | Readable | Missing |
|---|---|---|---|---|
| search0 | 39 | 39 | 39 | 0 |
| search1 | 21 | 21 | 21 | 0 |
| search2 | 21 | 21 | 21 | 0 |
| search3 | 21 | 21 | 21 | 0 |
| search4 | 21 | 21 | 21 | 0 |
| confirm | 36 | 36 | 36 | 0 |
| ablation | 21 | 21 | 21 | 0 |
| long | 18 | 18 | 18 | 0 |
| report | 0 | 0 | 0 | 0 |

- search0 missing run IDs: none.
- search1 missing run IDs: none.
- search2 missing run IDs: none.
- search3 missing run IDs: none.
- search4 missing run IDs: none.
- confirm missing run IDs: none.
- ablation missing run IDs: none.
- long missing run IDs: none.
- report missing run IDs: none.

## Search

Seed-0 trials at 60 epochs in search0 through search4. Trial numbers follow manifest order, including unfinished trials.

| Candidate | Trials | Usable completed | Best seed-0 (%) | Stage-3 recipe seed-0 (%) |
|---|---|---|---|---|
| MobileNetV2 | 41 | 41 | 95.58 | 94.90 |
| GhostNet | 41 | 41 | 95.64 | 94.81 |
| ShuffleNetV2 | 41 | 41 | 95.52 | 94.75 |

![fig search progress](fig_search_progress.png)

![fig hparams](fig_hparams.png)

The hyperparameter scatter plots clip low outliers below the 25th percentile minus 1 point.

### MobileNetV2: top 10 trials

| Rank | Final val (%) | Recipe | Recipe ID |
|---|---|---|---|
| 1 | 95.58 | sgd lr 0.0204 wd 0.00195, bs 128, onecycle, ls 0.066, crop 2 + flip, erase 0.262, ema, drop 0.121 | e3416c4c |
| 2 | 95.51 | adamw lr 0.00476 wd 0.0378, bs 128, onecycle, ls 0.061, crop 3 + flip, erase 0.262, ema, drop 0.095 | 7b064a25 |
| 3 | 95.47 | adamw lr 0.01 wd 0.005, bs 128, onecycle, ls 0.1, crop 2 + flip, erase 0.25, ema | d863a9c0 |
| 4 | 95.46 | adamw lr 0.00938 wd 0.0294, bs 128, onecycle, ls 0.086, crop 3 + flip, erase 0.274, ema, drop 0.133 | 3f481fa4 |
| 5 | 95.43 | sgd lr 0.0218 wd 0.00133, bs 128, onecycle, ls 0.073, crop 2 + flip, erase 0.283, ema, drop 0.212 | a05163fa |
| 6 | 95.42 | adamw lr 0.00473 wd 0.0189, bs 128, onecycle, ls 0.105, crop 2 + flip, erase 0.372, ema, drop 0.025 | 587a01cc |
| 7 | 95.37 | adamw lr 0.0125 wd 0.00989, bs 128, onecycle, ls 0.09, crop 2 + flip, erase 0.236, ema, drop 0.026 | b434e511 |
| 8 | 95.35 | sgd lr 0.037 wd 0.000454, bs 128, onecycle, ls 0.117, crop 2 + flip, erase 0.272, ema, drop 0.134 | c44e3413 |
| 9 | 95.34 | sgd lr 0.033 wd 0.00192, bs 128, onecycle, ls 0.074, crop 2 + flip, erase 0.225, ema, drop 0.206 | 22a695d3 |
| 10 | 95.30 | sgd lr 0.0267 wd 0.00108, bs 128, onecycle, ls 0.085, crop 2 + flip, erase 0.283, ema, drop 0.18 | 10e67825 |

### GhostNet: top 10 trials

| Rank | Final val (%) | Recipe | Recipe ID |
|---|---|---|---|
| 1 | 95.64 | adamw lr 0.0173 wd 0.0144, bs 128, cosine, ls 0.013, crop 1 + flip, erase 0.293, ema, drop 0.064 | 2f852c3d |
| 2 | 95.64 | adamw lr 0.00308 wd 0.0955, bs 64, cosine, ls 0.022, crop 2 + flip, erase 0.283, mixup, ema, drop 0.011 | b8de1dae |
| 3 | 95.60 | adamw lr 0.0121 wd 0.0543, bs 64, cosine, ls 0.043, crop 2 + flip, erase 0.082, mixup, ema, drop 0.016 | c762b24c |
| 4 | 95.50 | adamw lr 0.00501 wd 0.00562, bs 64, cosine, ls 0.041, crop 4 + flip, erase 0.409, mixup, ema, drop 0.036 | 741e980f |
| 5 | 95.48 | adamw lr 0.0176 wd 0.00224, bs 128, cosine, ls 0.063, crop 1 + flip, erase 0.302, ema, drop 0.083 | 3a9f3ced |
| 6 | 95.45 | adamw lr 0.00822 wd 0.0711, bs 64, cosine, ls 0.059, crop 4 + flip, erase 0.182, mixup, ema, drop 0.039 | ebd675f1 |
| 7 | 95.40 | sgd lr 0.482 wd 1.41e-05, bs 256, cosine, ls 0.071, crop 4 + flip, erase 0.231, mixup, ema, drop 0.212 | 8461b0f5 |
| 8 | 95.37 | adamw lr 0.029 wd 0.0195, bs 128, cosine, ls 0.041, crop 1 + flip, erase 0.278, cutmix, ema, drop 0.034 | 7a3ac903 |
| 9 | 95.36 | adamw lr 0.0164 wd 0.00991, bs 64, cosine, ls 0.037, crop 1 + flip, erase 0.39, mixup, ema, drop 0.053 | 65524b48 |
| 10 | 95.33 | adamw lr 0.00323 wd 0.000529, bs 64, cosine, ls 0.01, crop 2 + flip, erase 0.492, mixup, ema, drop 0.077 | 01c2137e |

### ShuffleNetV2: top 10 trials

| Rank | Final val (%) | Recipe | Recipe ID |
|---|---|---|---|
| 1 | 95.52 | adamw lr 0.0142 wd 0.0225, bs 128, onecycle, ls 0.139, crop 2 + flip, erase 0.367, ema, drop 0.025 | b3a5f97b |
| 2 | 95.36 | adamw lr 0.0327 wd 0.00196, bs 128, onecycle, ls 0.124, crop 2 + flip, erase 0.156, ema, drop 0.018 | 3e25e099 |
| 3 | 95.34 | adamw lr 0.017 wd 0.00801, bs 256, onecycle, ls 0.104, crop 2 + flip, erase 0.272, ema, drop 0.007 | 1aaacd8b |
| 4 | 95.32 | adamw lr 0.0129 wd 0.00318, bs 256, onecycle, ls 0.079, crop 2 + flip, erase 0.069, ema, drop 0.008 | bc8c1532 |
| 5 | 95.31 | adamw lr 0.0281 wd 0.00348, bs 64, onecycle, ls 0.109, crop 2 + flip, erase 0.331, ema, drop 0.051 | 0acf41b9 |
| 6 | 95.30 | adamw lr 0.0206 wd 0.00647, bs 256, onecycle, ls 0.091, crop 2 + flip, erase 0.389, ema, drop 0.037 | 57f62c56 |
| 7 | 95.30 | adamw lr 0.0185 wd 0.0209, bs 128, onecycle, ls 0.131, crop 2 + flip, erase 0.111, ema, drop 0.018 | 70e7ba38 |
| 8 | 95.24 | adamw lr 0.0198 wd 0.0028, bs 64, onecycle, ls 0.113, crop 2 + flip, erase 0.133, ema, drop 0.058 | 2fd579be |
| 9 | 95.22 | adamw lr 0.01 wd 0.005, bs 128, onecycle, ls 0.1, crop 2 + flip, erase 0.25, ema | d863a9c0 |
| 10 | 95.22 | adamw lr 0.0214 wd 0.0176, bs 128, onecycle, ls 0.129, crop 2 + flip, erase 0.314, ema, drop 0.084 | f45f5ce6 |

## Hyperparameter importance

fANOVA uses completed seed-0 search trials, with at least 10 trials per candidate, a rebuilt Optuna study and evaluator seed 0. Only choices present in every trial enter importance. Conditional lr and weight decay are assessed separately within each optimiser using Spearman correlation of their log10 values with accuracy (n >= 5).

| Candidate | Parameter | fANOVA importance (%) | Trials |
|---|---|---|---|
| MobileNetV2 | batch_size | 32.25 | 41 |
| MobileNetV2 | mix | 27.32 | 41 |
| MobileNetV2 | label_smoothing | 7.15 | 41 |
| MobileNetV2 | ema | 6.85 | 41 |
| MobileNetV2 | erasing | 5.58 | 41 |
| MobileNetV2 | crop_padding | 5.10 | 41 |
| MobileNetV2 | dropout | 4.57 | 41 |
| MobileNetV2 | auto | 4.05 | 41 |
| MobileNetV2 | optimizer | 3.81 | 41 |
| MobileNetV2 | scheduler | 2.32 | 41 |
| MobileNetV2 | hflip | 0.99 | 41 |
| GhostNet | crop_padding | 41.43 | 41 |
| GhostNet | scheduler | 14.36 | 41 |
| GhostNet | auto | 11.14 | 41 |
| GhostNet | dropout | 10.12 | 41 |
| GhostNet | erasing | 8.12 | 41 |
| GhostNet | label_smoothing | 5.72 | 41 |
| GhostNet | batch_size | 4.67 | 41 |
| GhostNet | optimizer | 2.45 | 41 |
| GhostNet | hflip | 1.47 | 41 |
| GhostNet | mix | 0.25 | 41 |
| GhostNet | ema | 0.25 | 41 |
| ShuffleNetV2 | crop_padding | 56.46 | 41 |
| ShuffleNetV2 | auto | 18.75 | 41 |
| ShuffleNetV2 | dropout | 10.07 | 41 |
| ShuffleNetV2 | label_smoothing | 7.31 | 41 |
| ShuffleNetV2 | optimizer | 2.52 | 41 |
| ShuffleNetV2 | mix | 1.99 | 41 |
| ShuffleNetV2 | ema | 1.37 | 41 |
| ShuffleNetV2 | erasing | 0.72 | 41 |
| ShuffleNetV2 | batch_size | 0.55 | 41 |
| ShuffleNetV2 | hflip | 0.16 | 41 |
| ShuffleNetV2 | scheduler | 0.11 | 41 |

![fig importance](fig_importance.png)

| Candidate | Optimiser | Choice (log10) | Spearman rho | Trials |
|---|---|---|---|---|
| MobileNetV2 | adamw | lr | -0.45 | 23 |
| MobileNetV2 | adamw | weight_decay | 0.11 | 23 |
| MobileNetV2 | sgd | lr | -0.62 | 18 |
| MobileNetV2 | sgd | weight_decay | 0.60 | 18 |
| GhostNet | adamw | lr | -0.10 | 33 |
| GhostNet | adamw | weight_decay | 0.18 | 33 |
| GhostNet | sgd | lr | 0.79 | 8 |
| GhostNet | sgd | weight_decay | -0.33 | 8 |
| ShuffleNetV2 | adamw | lr | 0.05 | 34 |
| ShuffleNetV2 | adamw | weight_decay | -0.09 | 34 |
| ShuffleNetV2 | sgd | lr | 0.18 | 7 |
| ShuffleNetV2 | sgd | weight_decay | -0.39 | 7 |

## Marginal effects

These are confounded observational averages over TPE trials, not controlled comparisons. Cells show mean seed-0 validation accuracy (%) and count. Continuous choices use three equal-width bins over their search-space ranges; only the last bin includes its upper edge.

### optimizer

| Value / bin | MobileNetV2 (%) | GhostNet (%) | ShuffleNetV2 (%) |
|---|---|---|---|
| adamw | 94.95 (n=23) | 95.18 (n=33) | 95.01 (n=34) |
| sgd | 94.99 (n=18) | 94.79 (n=8) | 93.93 (n=7) |

### batch_size

| Value / bin | MobileNetV2 (%) | GhostNet (%) | ShuffleNetV2 (%) |
|---|---|---|---|
| 64 | 93.98 (n=5) | 95.23 (n=21) | 94.82 (n=10) |
| 128 | 95.16 (n=31) | 95.10 (n=12) | 94.92 (n=17) |
| 256 | 94.76 (n=5) | 94.77 (n=8) | 94.72 (n=14) |

### scheduler

| Value / bin | MobileNetV2 (%) | GhostNet (%) | ShuffleNetV2 (%) |
|---|---|---|---|
| cosine | 94.77 (n=12) | 95.19 (n=35) | 94.65 (n=9) |
| onecycle | 95.05 (n=29) | 94.56 (n=6) | 94.88 (n=32) |

### crop_padding

| Value / bin | MobileNetV2 (%) | GhostNet (%) | ShuffleNetV2 (%) |
|---|---|---|---|
| 1 | 94.23 (n=5) | 95.13 (n=14) | 91.41 (n=1) |
| 2 | 95.12 (n=26) | 95.23 (n=14) | 94.99 (n=27) |
| 3 | 94.95 (n=8) | 94.06 (n=2) | 94.58 (n=4) |
| 4 | 94.96 (n=2) | 95.08 (n=11) | 94.83 (n=9) |

### hflip

| Value / bin | MobileNetV2 (%) | GhostNet (%) | ShuffleNetV2 (%) |
|---|---|---|---|
| false | 94.47 (n=9) | 94.89 (n=3) | 94.28 (n=4) |
| true | 95.11 (n=32) | 95.12 (n=38) | 94.89 (n=37) |

### auto

| Value / bin | MobileNetV2 (%) | GhostNet (%) | ShuffleNetV2 (%) |
|---|---|---|---|
| none | 95.09 (n=31) | 95.21 (n=33) | 94.99 (n=33) |
| trivial | 94.58 (n=10) | 94.65 (n=8) | 94.16 (n=8) |

### mix

| Value / bin | MobileNetV2 (%) | GhostNet (%) | ShuffleNetV2 (%) |
|---|---|---|---|
| cutmix | 93.89 (n=4) | 95.23 (n=4) | 94.61 (n=4) |
| mixup | 94.78 (n=4) | 95.07 (n=25) | 94.22 (n=5) |
| none | 95.12 (n=33) | 95.12 (n=12) | 94.95 (n=32) |

### ema

| Value / bin | MobileNetV2 (%) | GhostNet (%) | ShuffleNetV2 (%) |
|---|---|---|---|
| false | 94.49 (n=6) | 94.94 (n=7) | 94.57 (n=9) |
| true | 95.05 (n=35) | 95.13 (n=34) | 94.90 (n=32) |

### label_smoothing

| Value / bin | MobileNetV2 (%) | GhostNet (%) | ShuffleNetV2 (%) |
|---|---|---|---|
| [0, 0.05) | 94.65 (n=8) | 95.15 (n=25) | 94.19 (n=10) |
| [0.05, 0.1) | 94.98 (n=21) | 95.06 (n=12) | 95.06 (n=9) |
| [0.1, 0.15] | 95.16 (n=12) | 94.91 (n=4) | 95.02 (n=22) |

### erasing

| Value / bin | MobileNetV2 (%) | GhostNet (%) | ShuffleNetV2 (%) |
|---|---|---|---|
| [0, 0.167) | 94.97 (n=9) | 95.05 (n=13) | 94.93 (n=12) |
| [0.167, 0.333) | 95.04 (n=24) | 95.25 (n=15) | 94.74 (n=17) |
| [0.333, 0.5] | 94.75 (n=8) | 94.98 (n=13) | 94.84 (n=12) |

### dropout

| Value / bin | MobileNetV2 (%) | GhostNet (%) | ShuffleNetV2 (%) |
|---|---|---|---|
| [0, 0.1) | 94.82 (n=16) | 95.19 (n=27) | 94.99 (n=34) |
| [0.1, 0.2) | 95.13 (n=15) | 95.08 (n=5) | 93.98 (n=5) |
| [0.2, 0.3] | 94.97 (n=10) | 94.84 (n=9) | 94.25 (n=2) |

## Confirm

Every planned confirmation recipe is shown. Results use seeds 0, 1 and 2; only complete three-seed results receive a rank. Bold marks the saved per-candidate choice from recipes.json. Gains compare that recipe with the stage-3 recipe rerun at 60 epochs.

| Candidate | Rank | Recipe | Recipe ID | Val mean +/- std (%) | n seeds | Stage-3 recipe |
|---|---|---|---|---|---|---|
| MobileNetV2 | 1 | **sgd lr 0.0204 wd 0.00195, bs 128, onecycle, ls 0.066, crop 2 + flip, erase 0.262, ema, drop 0.121** | e3416c4c | **95.52 +/- 0.06** | 3 | no |
| MobileNetV2 | 2 | adamw lr 0.01 wd 0.005, bs 128, onecycle, ls 0.1, crop 2 + flip, erase 0.25, ema | d863a9c0 | 95.50 +/- 0.11 | 3 | no |
| MobileNetV2 | 3 | adamw lr 0.00476 wd 0.0378, bs 128, onecycle, ls 0.061, crop 3 + flip, erase 0.262, ema, drop 0.095 | 7b064a25 | 95.48 +/- 0.03 | 3 | no |
| MobileNetV2 | 4 | adamw lr 0.01 wd 0.005, bs 128, onecycle, crop 2 + flip | 5887006e | 94.88 +/- 0.07 | 3 | yes |
| GhostNet | 1 | **adamw lr 0.00308 wd 0.0955, bs 64, cosine, ls 0.022, crop 2 + flip, erase 0.283, mixup, ema, drop 0.011** | b8de1dae | **95.52 +/- 0.11** | 3 | no |
| GhostNet | 2 | adamw lr 0.0173 wd 0.0144, bs 128, cosine, ls 0.013, crop 1 + flip, erase 0.293, ema, drop 0.064 | 2f852c3d | 95.51 +/- 0.11 | 3 | no |
| GhostNet | 3 | adamw lr 0.0121 wd 0.0543, bs 64, cosine, ls 0.043, crop 2 + flip, erase 0.082, mixup, ema, drop 0.016 | c762b24c | 95.46 +/- 0.15 | 3 | no |
| GhostNet | 4 | adamw lr 0.01 wd 0.005, bs 128, onecycle, crop 2 + flip | 5887006e | 94.81 +/- 0.03 | 3 | yes |
| ShuffleNetV2 | 1 | **adamw lr 0.0142 wd 0.0225, bs 128, onecycle, ls 0.139, crop 2 + flip, erase 0.367, ema, drop 0.025** | b3a5f97b | **95.42 +/- 0.12** | 3 | no |
| ShuffleNetV2 | 2 | adamw lr 0.0327 wd 0.00196, bs 128, onecycle, ls 0.124, crop 2 + flip, erase 0.156, ema, drop 0.018 | 3e25e099 | 95.32 +/- 0.05 | 3 | no |
| ShuffleNetV2 | 3 | adamw lr 0.017 wd 0.00801, bs 256, onecycle, ls 0.104, crop 2 + flip, erase 0.272, ema, drop 0.007 | 1aaacd8b | 95.31 +/- 0.12 | 3 | no |
| ShuffleNetV2 | 4 | adamw lr 0.01 wd 0.005, bs 128, onecycle, crop 2 + flip | 5887006e | 94.88 +/- 0.21 | 3 | yes |

| Candidate | Selected at 60 (%) | n selected | Stage-3 recipe at 60 (%) | n baseline | Gain (points) |
|---|---|---|---|---|---|
| MobileNetV2 | 95.52 | 3 | 94.88 | 3 | 0.64 |
| GhostNet | 95.52 | 3 | 94.81 | 3 | 0.71 |
| ShuffleNetV2 | 95.42 | 3 | 94.88 | 3 | 0.54 |

### Stage-3 30-epoch reference

The same models under the stage-3 recipe, recomputed from the three accs in the real logs/pipelines/stage3_arch/candidates.json. These are hold-out seed results.

| Candidate | Epochs | Val mean +/- std (%) | n seeds |
|---|---|---|---|
| MobileNetV2 | 30 | 95.00 +/- 0.14 | 3 |
| GhostNet | 30 | 94.97 +/- 0.12 | 3 |
| ShuffleNetV2 | 30 | 94.77 +/- 0.12 | 3 |

## Ablation

The full recipe uses its three-seed confirm result. Each variant switches off the tagged component. Differences under about 0.20 points are within seed noise. Error bars are sample std of matched-seed differences, available with at least two pairs; the displayed difference is variant mean minus full mean.

| Candidate | Component off | Val mean +/- std (%) | n seeds | Difference to full (points) | Paired difference std (points) | n pairs |
|---|---|---|---|---|---|---|
| GhostNet | full recipe | 95.52 +/- 0.11 | 3 | 0.00 | 0.00 | 3 |
| GhostNet | mix | 95.32 +/- 0.13 | 3 | -0.20 | 0.19 | 3 |
| GhostNet | erasing | 95.36 +/- 0.16 | 3 | -0.16 | 0.12 | 3 |
| GhostNet | label_smoothing | 95.26 +/- 0.26 | 3 | -0.26 | 0.35 | 3 |
| GhostNet | ema | 95.45 +/- 0.07 | 3 | -0.08 | 0.18 | 3 |
| GhostNet | dropout | 95.49 +/- 0.12 | 3 | -0.03 | 0.17 | 3 |
| GhostNet | hflip | 95.36 +/- 0.25 | 3 | -0.16 | 0.31 | 3 |
| GhostNet | all_regularisers | 95.07 +/- 0.06 | 3 | -0.45 | 0.16 | 3 |

![fig ablation](fig_ablation.png)

## Long training

The selected recipe is compared at 60, 120 and 200 epochs. Bold marks the epoch count with the highest complete three-seed mean (ties favour fewer epochs). Final train accuracy is measured on augmented images. Its mean uses available train values from the validation seeds; the train minus validation gap can be negative under augmentation. The 30-epoch diamond in the figure uses the stage-3 recipe.

| Candidate | Epochs | Val mean +/- std (%) | n val seeds | Final train (%) | n train seeds | Train minus val (points) |
|---|---|---|---|---|---|---|
| MobileNetV2 | 60 | 95.52 +/- 0.06 | 3 | 96.69 | 3 | 1.17 |
| MobileNetV2 | 120 | 95.58 +/- 0.06 | 3 | 97.64 | 3 | 2.05 |
| MobileNetV2 | **200** | 95.61 +/- 0.04 | 3 | 98.31 | 3 | 2.69 |
| GhostNet | 60 | 95.52 +/- 0.11 | 3 | 93.47 | 3 | -2.05 |
| GhostNet | **120** | 95.66 +/- 0.03 | 3 | 94.66 | 3 | -1.00 |
| GhostNet | 200 | 95.65 +/- 0.13 | 3 | 95.07 | 3 | -0.58 |
| ShuffleNetV2 | 60 | 95.42 +/- 0.12 | 3 | 95.76 | 3 | 0.34 |
| ShuffleNetV2 | 120 | 95.41 +/- 0.27 | 3 | 96.84 | 3 | 1.42 |
| ShuffleNetV2 | **200** | 95.55 +/- 0.17 | 3 | 97.60 | 3 | 2.05 |

![fig epochs](fig_epochs.png)

### Handoff

Saved configurations from handoff.json, with current run statistics when available.

| Candidate | Epochs | Val mean +/- std (%) | n seeds | Recipe | Params |
|---|---|---|---|---|---|
| GhostNet | 120 | 95.66 +/- 0.03 | 3 | adamw lr 0.00308 wd 0.0955, bs 64, cosine, ls 0.022, crop 2 + flip, erase 0.283, mixup, ema, drop 0.011 | 99857 |
| MobileNetV2 | 200 | 95.61 +/- 0.04 | 3 | sgd lr 0.0204 wd 0.00195, bs 128, onecycle, ls 0.066, crop 2 + flip, erase 0.262, ema, drop 0.121 | 98450 |
| ShuffleNetV2 | 200 | 95.55 +/- 0.17 | 3 | adamw lr 0.0142 wd 0.0225, bs 128, onecycle, ls 0.139, crop 2 + flip, erase 0.367, ema, drop 0.025 | 99578 |

![fig curves](fig_curves.png)

Curves use seed 0 of each handoff recipe at each available epoch budget. Solid lines show validation accuracy (EMA when enabled); dashed lines show augmented train accuracy. A dotted raw validation curve is shown for the selected EMA epoch budget when available. Opacity increases with epoch budget. Raw validation values are also kept in the JSON curves.

## Per-class recall

Recall on the hold-out validation images is computed separately from each available seed prediction file, then averaged over seeds for each handoff configuration. Labels come from the raw training idx1 file or a local torchvision dataset; no download is attempted.

| Candidate | Epochs | Recipe ID | n prediction seeds |
|---|---|---|---|
| GhostNet | 120 | b8de1dae | 3 |
| MobileNetV2 | 200 | e3416c4c | 3 |
| ShuffleNetV2 | 200 | b3a5f97b | 3 |

| Class | Images | MobileNetV2 (%) | GhostNet (%) | ShuffleNetV2 (%) |
|---|---|---|---|---|
| T-shirt/top | 1000 | 92.00 | 91.97 | 92.20 |
| Trouser | 1000 | 99.60 | 99.80 | 99.50 |
| Pullover | 1000 | 93.80 | 93.43 | 93.73 |
| Dress | 1000 | 95.43 | 95.73 | 95.43 |
| Coat | 1000 | 94.37 | 94.27 | 94.10 |
| Sandal | 1000 | 98.83 | 98.97 | 98.93 |
| Shirt | 1000 | 85.93 | 86.13 | 85.53 |
| Sneaker | 1000 | 98.40 | 98.87 | 98.97 |
| Bag | 1000 | 99.63 | 99.47 | 99.43 |
| Ankle boot | 1000 | 98.17 | 97.97 | 97.63 |

## Time

Total training time: 92.62 hours from 186/186 readable completed runs. This sums run training times, including concurrent runs; it is not wall-clock duration. Per-epoch means give each available run one observation.

| Candidate | Completed runs | Mean seconds / epoch | n timed runs |
|---|---|---|---|
| MobileNetV2 | 55 | 25.46 | 55 |
| GhostNet | 76 | 30.48 | 76 |
| ShuffleNetV2 | 55 | 20.08 | 55 |

## Notes

Missing, invalid or incomplete inputs are listed here. Figures link only to files successfully generated by this invocation.

No missing inputs.
