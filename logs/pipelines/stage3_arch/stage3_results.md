# Stage 3 architecture-search results

Generated 2026-11-01T12:08:09+00:00. 347 unique runs have a summary.json completion marker; 347 have readable summaries. Of 347 unique runs in available manifests, 347 are complete. All validation accuracies use final epochs (final_val_acc), shown as percentages with two decimals; gaps are percentage points. Seed/fold std is the sample standard deviation (ddof=1), unavailable for n < 2. n counts completed runs with a usable final accuracy behind each mean. N/A means not available yet; partial means are provisional. Tables as numeric records: [stage3_tables.json](stage3_tables.json).

## 1. Run accounting

Runs count under the first stage that planned them; reused runs remain available to every referring stage. Completion means summary.json exists; unreadable summaries are excluded from statistics.

| Stage | Planned | Completed | Missing |
|---|---|---|---|
| lr_check | 48 | 48 | 0 |
| search0 | 64 | 64 | 0 |
| search1 | 38 | 38 | 0 |
| search2 | 35 | 35 | 0 |
| search3 | 35 | 35 | 0 |
| confirm | 47 | 47 | 0 |
| scaling | 48 | 48 | 0 |
| attention | 17 | 17 | 0 |
| cv | 15 | 15 | 0 |
| report | 0 | 0 | 0 |

- lr_check missing run IDs: none.
- search0 missing run IDs: none.
- search1 missing run IDs: none.
- search2 missing run IDs: none.
- search3 missing run IDs: none.
- confirm missing run IDs: none.
- scaling missing run IDs: none.
- attention missing run IDs: none.
- cv missing run IDs: none.
- report missing run IDs: none.

## 2. Learning-rate check

Default shapes at three peak learning rates: final accuracy mean +/- sample std (%), with completed seed count. An asterisk marks the saved choice in family_lr.json; missing choices are not inferred.

| Family | LR 0.001 | LR 0.003 | LR 0.01 |
|---|---|---|---|
| Plain CNN | 94.00 +/- 0.12 (n=2) | 94.11 +/- 0.20 (n=2) | 94.25 +/- 0.20 (n=2) * |
| ResNet | 93.19 +/- 0.08 (n=2) | 94.22 +/- 0.02 (n=2) | 94.38 +/- 0.29 (n=2) * |
| MobileNetV2 | 93.94 +/- 0.30 (n=2) | 94.31 +/- 0.05 (n=2) | 94.32 +/- 0.23 (n=2) * |
| GhostNet | 94.06 +/- 0.14 (n=2) | 94.80 +/- 0.08 (n=2) | 94.87 +/- 0.07 (n=2) * |
| ShuffleNetV2 | 93.91 +/- 0.18 (n=2) | 94.69 +/- 0.26 (n=2) | 94.75 +/- 0.04 (n=2) * |
| ConvNeXt | 91.82 +/- 0.12 (n=2) | 93.16 +/- 0.04 (n=2) | 93.53 +/- 0.15 (n=2) * |
| ConvMixer | 93.16 +/- 0.21 (n=2) | 93.81 +/- 0.21 (n=2) | 94.07 +/- 0.18 (n=2) * |
| ViT | 90.33 +/- 0.18 (n=2) | 91.59 +/- 0.03 (n=2) | 91.84 +/- 0.35 (n=2) * |

![fig lr check](fig_lr_check.png)

## 3. Architecture search

Seed-0 trials in lr_check/search0–3 at the chosen family LR and 100,000 budget, including the default once. As in the plan, n failed counts trials without a usable final result, including pending/running trials in a partial report. Parameter and timing medians use completed trials.

| Family | Trials | Completed | n failed / unfinished | Best seed-0 (%) | Median seed-0 (%) | Median params | Median s/epoch |
|---|---|---|---|---|---|---|---|
| Plain CNN | 12 | 12 | 0 | 94.84 | 94.07 | 97748.0 | 5.10 |
| ResNet | 24 | 24 | 0 | 94.54 | 94.28 | 95881.0 | 6.93 |
| MobileNetV2 | 24 | 24 | 0 | 95.13 | 94.66 | 96116.0 | 15.80 |
| GhostNet | 24 | 24 | 0 | 94.99 | 94.73 | 98236.5 | 18.09 |
| ShuffleNetV2 | 24 | 24 | 0 | 94.93 | 94.70 | 99161.5 | 12.95 |
| ConvNeXt | 24 | 24 | 0 | 93.77 | 93.25 | 98174.0 | 9.48 |
| ConvMixer | 24 | 24 | 0 | 94.72 | 94.29 | 98094.0 | 17.53 |
| ViT | 24 | 24 | 0 | 92.05 | 91.36 | 94402.0 | 13.72 |

![fig search progress](fig_search_progress.png)

### What the search learned

Marginal seed-0 means (%) for every observed shape value, including attention only when present in tags.shape. These describe the sampled trials; other shape choices vary together.

### Plain CNN

| Shape key | Value | Mean seed-0 (%) | n |
|---|---|---|---|
| convs | 1 | 93.47 | 4 |
| convs | 2 | 94.12 | 4 |
| convs | 3 | 94.45 | 4 |
| growth | 1.5 | 94.10 | 6 |
| growth | 2.0 | 93.92 | 6 |
| kernel | 3 | 94.17 | 6 |
| kernel | 5 | 93.85 | 6 |

### ResNet

| Shape key | Value | Mean seed-0 (%) | n |
|---|---|---|---|
| b1 | 1 | 94.12 | 7 |
| b1 | 2 | 94.21 | 5 |
| b1 | 3 | 94.30 | 12 |
| b2 | 1 | 94.29 | 9 |
| b2 | 2 | 94.21 | 11 |
| b2 | 3 | 94.15 | 4 |
| b3 | 1 | 94.30 | 11 |
| b3 | 2 | 94.19 | 7 |
| b3 | 3 | 94.14 | 6 |
| growth | 1.5 | 94.30 | 14 |
| growth | 2.0 | 94.14 | 10 |
| kernel | 3 | 94.37 | 16 |
| kernel | 5 | 93.96 | 8 |

### MobileNetV2

| Shape key | Value | Mean seed-0 (%) | n |
|---|---|---|---|
| activation | hardswish | 94.75 | 5 |
| activation | relu6 | 94.67 | 19 |
| attention | none | 94.69 | 19 |
| attention | se | 94.67 | 5 |
| b1 | 1 | 94.47 | 6 |
| b1 | 2 | 94.75 | 18 |
| b2 | 1 | 94.51 | 3 |
| b2 | 2 | 94.45 | 4 |
| b2 | 3 | 94.77 | 7 |
| b2 | 4 | 94.77 | 10 |
| b3 | 1 | 94.81 | 1 |
| b3 | 2 | 94.69 | 11 |
| b3 | 3 | 94.70 | 4 |
| b3 | 4 | 94.65 | 8 |
| expansion | 2 | 94.58 | 5 |
| expansion | 4 | 94.55 | 6 |
| expansion | 6 | 94.78 | 13 |
| growth | 1.5 | 94.78 | 10 |
| growth | 2.0 | 94.62 | 14 |
| kernel | 3 | 94.54 | 7 |
| kernel | 5 | 94.74 | 17 |

### GhostNet

| Shape key | Value | Mean seed-0 (%) | n |
|---|---|---|---|
| attention | none | 94.71 | 8 |
| attention | se | 94.73 | 16 |
| b1 | 1 | 94.67 | 7 |
| b1 | 2 | 94.75 | 14 |
| b1 | 3 | 94.74 | 3 |
| b2 | 1 | 94.62 | 6 |
| b2 | 2 | 94.72 | 7 |
| b2 | 3 | 94.79 | 11 |
| b3 | 1 | 94.75 | 14 |
| b3 | 2 | 94.71 | 5 |
| b3 | 3 | 94.66 | 5 |
| expansion | 2 | 94.70 | 12 |
| expansion | 3 | 94.70 | 7 |
| expansion | 4 | 94.86 | 2 |
| expansion | 6 | 94.77 | 3 |
| growth | 1.5 | 94.72 | 11 |
| growth | 2.0 | 94.73 | 13 |
| kernel | 3 | 94.76 | 17 |
| kernel | 5 | 94.64 | 7 |

### ShuffleNetV2

| Shape key | Value | Mean seed-0 (%) | n |
|---|---|---|---|
| b1 | 1 | 94.69 | 8 |
| b1 | 2 | 94.68 | 4 |
| b1 | 3 | 94.58 | 4 |
| b1 | 4 | 94.75 | 8 |
| b2 | 1 | 94.56 | 5 |
| b2 | 2 | 94.64 | 5 |
| b2 | 3 | 94.67 | 4 |
| b2 | 4 | 94.78 | 10 |
| b3 | 1 | 94.72 | 9 |
| b3 | 2 | 94.67 | 5 |
| b3 | 3 | 94.66 | 6 |
| b3 | 4 | 94.69 | 4 |
| growth | 1.5 | 94.70 | 9 |
| growth | 2.0 | 94.68 | 15 |
| kernel | 3 | 94.68 | 16 |
| kernel | 5 | 94.71 | 8 |

### ConvNeXt

| Shape key | Value | Mean seed-0 (%) | n |
|---|---|---|---|
| d1 | 1 | 92.97 | 11 |
| d1 | 2 | 93.08 | 7 |
| d1 | 3 | 92.90 | 6 |
| d2 | 1 | 92.93 | 6 |
| d2 | 2 | 92.83 | 6 |
| d2 | 3 | 93.08 | 12 |
| d3 | 1 | 93.23 | 12 |
| d3 | 2 | 92.88 | 6 |
| d3 | 3 | 92.58 | 6 |
| kernel | 3 | 93.11 | 7 |
| kernel | 5 | 92.87 | 5 |
| kernel | 7 | 92.95 | 12 |
| mlp_ratio | 2 | 93.09 | 5 |
| mlp_ratio | 3 | 92.94 | 8 |
| mlp_ratio | 4 | 92.96 | 11 |
| stem | conv | 93.35 | 16 |
| stem | patch2 | 92.24 | 8 |

### ConvMixer

| Shape key | Value | Mean seed-0 (%) | n |
|---|---|---|---|
| depth | 4 | 94.09 | 5 |
| depth | 6 | 94.35 | 3 |
| depth | 8 | 94.38 | 8 |
| depth | 10 | 94.28 | 4 |
| depth | 12 | 94.19 | 4 |
| kernel | 3 | 94.35 | 5 |
| kernel | 5 | 94.41 | 10 |
| kernel | 7 | 94.14 | 5 |
| kernel | 9 | 93.97 | 4 |
| patch | 1 | 94.41 | 10 |
| patch | 2 | 94.16 | 14 |

### ViT

| Shape key | Value | Mean seed-0 (%) | n |
|---|---|---|---|
| depth | 2 | 90.97 | 3 |
| depth | 3 | 91.18 | 7 |
| depth | 4 | 91.41 | 2 |
| depth | 5 | 91.54 | 6 |
| depth | 6 | 91.44 | 4 |
| depth | 8 | 90.50 | 2 |
| heads | 2 | 91.22 | 14 |
| heads | 4 | 91.28 | 10 |
| mlp_ratio | 2 | 91.21 | 16 |
| mlp_ratio | 4 | 91.33 | 8 |
| patch | 2 | 91.22 | 15 |
| patch | 4 | 91.30 | 9 |
| stem | conv | 91.55 | 16 |
| stem | patch | 90.65 | 8 |

## 4. Family ranking

Best 100,000-budget confirm config per family with all three seeds complete. Saved family_ranking.json choices take priority when eligible; other eligible families are computed from current summaries. Gaps use the stage-2 hold-out reference, not its CV score.

| Family | Description | Params | LR | Final val mean +/- std (%) | n | Gap to stage 2 (pp) |
|---|---|---|---|---|---|---|
| MobileNetV2 | mobilenetv2 widths=20-28-42 blocks=2-3-2 strides=1-2-2 expansion=6 kernel_size=5 stem_width=16 activation=relu6 | 98450 | 0.01 | 95.00 +/- 0.14 | 3 | 2.49 |
| GhostNet | ghostnet widths=38-76-154 blocks=2-3-1 strides=1-2-2 expansion=2 kernel_size=3 stem_width=16 attention=se | 98244 | 0.01 | 94.90 +/- 0.22 | 3 | 2.39 |
| ShuffleNetV2 | shufflenetv2 widths=48-96-194 blocks=1-4-3 strides=1-2-2 kernel_size=3 stem_width=16 | 99578 | 0.01 | 94.77 +/- 0.12 | 3 | 2.26 |
| Plain CNN | simple_cnn channels=22-34-50 convs_per_stage=3 kernel_size=3 | 97896 | 0.01 | 94.77 +/- 0.07 | 3 | 2.26 |
| ResNet | resnet widths=20-28-42 blocks=3-1-2 kernel_size=3 | 95122 | 0.01 | 94.60 +/- 0.07 | 3 | 2.09 |
| ConvMixer | convmixer width=96 depth=8 kernel_size=5 patch_size=1 | 98890 | 0.01 | 94.59 +/- 0.15 | 3 | 2.08 |
| ConvNeXt | convnext widths=16-30-60 depths=2-2-2 kernel_size=7 mlp_ratio=4 stem=conv | 98616 | 0.01 | 93.47 +/- 0.14 | 3 | 0.96 |
| ViT | vit dim=44 depth=5 heads=4 mlp_ratio=2 stem=conv patch_size=2 | 89506 | 0.01 | 91.98 +/- 0.32 | 3 | -0.53 |

### Top three configs per family

Only complete three-seed configs receive a rank. Partial confirmation means remain visible with n; the seed-0 minus three-seed mean gap is unavailable until all three seeds finish.

| Within-family rank | Family | Description | Params | LR | Final val mean +/- std (%) | n | Seed-0 (%) | Seed-0 minus mean (pp) |
|---|---|---|---|---|---|---|---|---|
| 1 | Plain CNN | simple_cnn channels=22-34-50 convs_per_stage=3 kernel_size=3 | 97896 | 0.01 | 94.77 +/- 0.07 | 3 | 94.84 | 0.07 |
| 2 | Plain CNN | simple_cnn channels=14-28-58 convs_per_stage=3 kernel_size=3 | 97652 | 0.01 | 94.57 +/- 0.12 | 3 | 94.61 | 0.04 |
| 3 | Plain CNN | simple_cnn channels=28-42-64 convs_per_stage=2 kernel_size=3 | 96010 | 0.01 | 94.41 +/- 0.08 | 3 | 94.33 | -0.08 |
| 1 | ResNet | resnet widths=20-28-42 blocks=3-1-2 kernel_size=3 | 95122 | 0.01 | 94.60 +/- 0.07 | 3 | 94.52 | -0.08 |
| 2 | ResNet | resnet widths=22-32-48 blocks=3-2-1 kernel_size=3 | 98524 | 0.01 | 94.53 +/- 0.01 | 3 | 94.54 | 0.01 |
| 3 | ResNet | resnet widths=24-36-54 blocks=3-1-1 kernel_size=3 | 98734 | 0.01 | 94.52 +/- 0.01 | 3 | 94.52 | 0.00 |
| 1 | MobileNetV2 | mobilenetv2 widths=20-28-42 blocks=2-3-2 strides=1-2-2 expansion=6 kernel_size=5 stem_width=16 activation=relu6 | 98450 | 0.01 | 95.00 +/- 0.14 | 3 | 94.96 | -0.04 |
| 2 | MobileNetV2 | mobilenetv2 widths=10-20-38 blocks=2-4-3 strides=1-2-2 expansion=6 kernel_size=5 stem_width=16 activation=relu6 | 95914 | 0.01 | 94.76 +/- 0.15 | 3 | 94.93 | 0.17 |
| 3 | MobileNetV2 | mobilenetv2 widths=8-16-34 blocks=2-4-4 strides=1-2-2 expansion=6 kernel_size=5 stem_width=16 activation=relu6 | 95266 | 0.01 | 94.75 +/- 0.35 | 3 | 95.13 | 0.38 |
| 1 | GhostNet | ghostnet widths=38-76-154 blocks=2-3-1 strides=1-2-2 expansion=2 kernel_size=3 stem_width=16 attention=se | 98244 | 0.01 | 94.90 +/- 0.22 | 3 | 94.99 | 0.09 |
| 2 | GhostNet | ghostnet widths=50-76-114 blocks=2-3-1 strides=1-2-2 expansion=2 kernel_size=3 stem_width=16 attention=se | 99806 | 0.01 | 94.80 +/- 0.15 | 3 | 94.96 | 0.16 |
| 3 | GhostNet | ghostnet widths=32-62-124 blocks=1-3-1 strides=1-2-2 expansion=3 kernel_size=3 stem_width=16 attention=se | 98507 | 0.01 | 94.71 +/- 0.22 | 3 | 94.92 | 0.21 |
| 1 | ShuffleNetV2 | shufflenetv2 widths=48-96-194 blocks=1-4-3 strides=1-2-2 kernel_size=3 stem_width=16 | 99578 | 0.01 | 94.77 +/- 0.12 | 3 | 94.84 | 0.07 |
| 2 | ShuffleNetV2 | shufflenetv2 widths=58-116-232 blocks=4-4-1 strides=1-2-2 kernel_size=5 stem_width=16 | 99885 | 0.01 | 94.74 +/- 0.19 | 3 | 94.93 | 0.19 |
| 3 | ShuffleNetV2 | shufflenetv2 widths=60-122-244 blocks=4-4-1 strides=1-2-2 kernel_size=3 stem_width=16 | 97799 | 0.01 | 94.61 +/- 0.27 | 3 | 94.92 | 0.31 |
| 1 | ConvNeXt | convnext widths=16-30-60 depths=2-2-2 kernel_size=7 mlp_ratio=4 stem=conv | 98616 | 0.01 | 93.47 +/- 0.14 | 3 | 93.63 | 0.16 |
| 2 | ConvNeXt | convnext widths=18-36-70 depths=1-3-1 kernel_size=7 mlp_ratio=4 stem=conv | 98216 | 0.01 | 93.42 +/- 0.30 | 3 | 93.77 | 0.35 |
| 3 | ConvNeXt | convnext widths=26-52-106 depths=1-1-1 kernel_size=7 mlp_ratio=2 stem=conv | 98132 | 0.01 | 93.28 +/- 0.37 | 3 | 93.69 | 0.41 |
| 1 | ConvMixer | convmixer width=96 depth=8 kernel_size=5 patch_size=1 | 98890 | 0.01 | 94.59 +/- 0.15 | 3 | 94.72 | 0.13 |
| 2 | ConvMixer | convmixer width=76 depth=12 kernel_size=5 patch_size=1 | 98658 | 0.01 | 94.45 +/- 0.14 | 3 | 94.57 | 0.12 |
| 3 | ConvMixer | convmixer width=86 depth=8 kernel_size=7 patch_size=1 | 98222 | 0.01 | 94.41 +/- 0.30 | 3 | 94.61 | 0.20 |
| 1 | ViT | vit dim=44 depth=5 heads=4 mlp_ratio=2 stem=conv patch_size=2 | 89506 | 0.01 | 91.98 +/- 0.32 | 3 | 91.99 | 0.01 |
| 2 | ViT | vit dim=38 depth=5 heads=2 mlp_ratio=4 stem=conv patch_size=2 | 97442 | 0.01 | 91.96 +/- 0.33 | 3 | 92.05 | 0.09 |
| 3 | ViT | vit dim=46 depth=5 heads=2 mlp_ratio=2 stem=conv patch_size=2 | 97254 | 0.01 | 91.75 +/- 0.24 | 3 | 92.00 | 0.25 |

## 5. Parameter scaling

Each confirmed family winner keeps its shape at 25k, 50k and 100k budgets. Points use actual parameter counts; error bars are sample seed std. Partial seed means are labelled by n, and a single seed has no error bar.

| Family | Budget | Params | Final val mean +/- std (%) | n |
|---|---|---|---|---|
| MobileNetV2 | 25000 | 22306 | 94.24 +/- 0.15 | 3 |
| MobileNetV2 | 50000 | 48802 | 94.65 +/- 0.17 | 3 |
| MobileNetV2 | 100000 | 98450 | 95.00 +/- 0.14 | 3 |
| GhostNet | 25000 | 23123 | 94.26 +/- 0.05 | 3 |
| GhostNet | 50000 | 49800 | 94.51 +/- 0.21 | 3 |
| GhostNet | 100000 | 98244 | 94.90 +/- 0.22 | 3 |
| ShuffleNetV2 | 25000 | 24568 | 93.95 +/- 0.14 | 3 |
| ShuffleNetV2 | 50000 | 49175 | 94.43 +/- 0.24 | 3 |
| ShuffleNetV2 | 100000 | 99578 | 94.77 +/- 0.12 | 3 |
| Plain CNN | 25000 | 23422 | 93.80 +/- 0.22 | 3 |
| Plain CNN | 50000 | 47522 | 94.31 +/- 0.09 | 3 |
| Plain CNN | 100000 | 97896 | 94.77 +/- 0.07 | 3 |
| ResNet | 25000 | 20618 | 93.17 +/- 0.35 | 3 |
| ResNet | 50000 | 48336 | 94.07 +/- 0.21 | 3 |
| ResNet | 100000 | 95122 | 94.60 +/- 0.07 | 3 |
| ConvMixer | 25000 | 23290 | 94.17 +/- 0.02 | 3 |
| ConvMixer | 50000 | 49546 | 94.41 +/- 0.21 | 3 |
| ConvMixer | 100000 | 98890 | 94.59 +/- 0.15 | 3 |
| ConvNeXt | 25000 | 20804 | 91.90 +/- 0.40 | 3 |
| ConvNeXt | 50000 | 49492 | 92.99 +/- 0.13 | 3 |
| ConvNeXt | 100000 | 98616 | 93.47 +/- 0.14 | 3 |
| ViT | 25000 | 21490 | 90.36 +/- 0.26 | 3 |
| ViT | 50000 | 49738 | 91.50 +/- 0.14 | 3 |
| ViT | 100000 | 89506 | 91.98 +/- 0.32 | 3 |

![fig scaling](fig_scaling.png)

## 6. Parameters versus accuracy

Every hold-out config at its family's chosen LR appears once, averaging its completed seeds. Marker area increases with seed count; the dashed line marks the 100,000-parameter limit.

![fig params vs acc](fig_params_vs_acc.png)

The black star is the stage-2 hold-out reference: 92.51% (n=2; 24058 parameters; source: summary.json).

## 7. Attention ablation

Confirmed bases and the planned attention variants, with width refitted to the budget. Differences are percentage points relative to the base and remain preliminary when n < 3. Differences below about 0.30 points are within seed noise (typical seed std 0.10–0.20 points).

| Family | Config | Attention | Params | Final val mean +/- std (%) | n | Difference to base (pp) |
|---|---|---|---|---|---|---|
| MobileNetV2 | base | none | 98450 | 95.00 +/- 0.14 | 3 | 0.00 |
| MobileNetV2 | variant | se | 93326 | 94.82 +/- 0.11 | 3 | -0.18 |
| MobileNetV2 | variant | eca | 98479 | 94.98 +/- 0.03 | 3 | -0.02 |
| MobileNetV2 | variant | cbam | 94012 | 94.77 +/- 0.04 | 3 | -0.23 |
| GhostNet | base | se | 98244 | 94.90 +/- 0.22 | 3 | 0.00 |
| GhostNet | variant | none | 99833 | 94.74 +/- 0.01 | 3 | -0.16 |
| GhostNet | variant | eca | 99857 | 94.97 +/- 0.12 | 3 | 0.07 |
| GhostNet | variant | cbam | 98832 | 94.69 +/- 0.23 | 3 | -0.21 |

## 8. Five-fold cross-validation

Candidates follow candidates.json order (otherwise CV planning order). Statistics use final epochs and available folds; n < 5 is partial. Training accuracy is measured on augmented images. Curves average observed folds at each epoch without interpolation; 85–100% corresponds to accuracy 0.85–1.00.

| Candidate | Params | Final val mean +/- std (%) | n folds | Fold 0 (%) | Fold 1 (%) | Fold 2 (%) | Fold 3 (%) | Fold 4 (%) | Final train mean (%) | Mean s/epoch |
|---|---|---|---|---|---|---|---|---|---|---|
| mobilenetv2 widths=20-28-42 blocks=2-3-2 strides=1-2-2 expansion=6 kernel_size=5 stem_width=16 activation=relu6 | 98450 | 94.68 +/- 0.30 | 5 | 94.26 | 94.88 | 94.66 | 94.58 | 95.06 | 97.03 | 24.80 |
| ghostnet widths=44-88-174 blocks=2-3-1 strides=1-2-2 expansion=2 kernel_size=3 stem_width=16 attention=eca | 99857 | 94.57 +/- 0.29 | 5 | 94.40 | 94.91 | 94.39 | 94.27 | 94.86 | 96.81 | 17.94 |
| shufflenetv2 widths=48-96-194 blocks=1-4-3 strides=1-2-2 kernel_size=3 stem_width=16 | 99578 | 94.38 +/- 0.35 | 5 | 94.08 | 94.28 | 94.17 | 94.38 | 94.98 | 96.06 | 10.85 |
| Stage-2 reference CNN 16-32-64 | 24058 | 92.40 +/- 0.43 | 5 | 92.33 | 92.55 | 92.03 | 92.05 | 93.06 | 92.80 | 4.07 |

Stage-2 reference CV source: cv_summary.json.

![fig cv curves](fig_cv_curves.png)

### Per-class recall

Recall (%) combines out-of-fold predictions over all 60,000 training images. Exactly one completed run per fold, matching prediction lengths, valid class IDs and full coverage are required; no dataset download is attempted.

| Class | Images | mobilenetv2-39d141df_lr1e-02 | ghostnet-dc59298a_lr1e-02 | shufflenetv2-200fba54_lr1e-02 |
|---|---|---|---|---|
| T-shirt/top | 6000 | 89.58 | 90.02 | 89.43 |
| Trouser | 6000 | 99.30 | 99.23 | 99.30 |
| Pullover | 6000 | 92.82 | 92.10 | 92.13 |
| Dress | 6000 | 94.60 | 95.02 | 94.08 |
| Coat | 6000 | 92.82 | 91.82 | 92.37 |
| Sandal | 6000 | 99.08 | 98.90 | 98.57 |
| Shirt | 6000 | 84.18 | 84.37 | 83.55 |
| Sneaker | 6000 | 97.80 | 97.68 | 98.03 |
| Bag | 6000 | 99.33 | 99.25 | 99.25 |
| Ankle boot | 6000 | 97.33 | 97.28 | 97.08 |


## 9. Time per epoch

Family medians over all readable completed runs, including CV and all LRs and budgets. Reused run IDs count once. n time counts available timing values; timings reflect the pipeline's concurrent execution and support stage-4 planning.

| Family | Completed runs | n time | Median s/epoch | Median params |
|---|---|---|---|---|
| Plain CNN | 29 | 29 | 5.21 | 95962.0 |
| ResNet | 41 | 41 | 6.94 | 95936.0 |
| MobileNetV2 | 54 | 54 | 18.04 | 96116.0 |
| GhostNet | 55 | 55 | 17.49 | 98507.0 |
| ShuffleNetV2 | 46 | 46 | 12.47 | 99367.5 |
| ConvNeXt | 40 | 40 | 11.74 | 98174.0 |
| ConvMixer | 41 | 41 | 18.27 | 98222.0 |
| ViT | 41 | 41 | 14.32 | 90154.0 |

