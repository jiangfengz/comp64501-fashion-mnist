# Stage 2 baseline results

## Completeness

| Stage | Planned | Completed |
|---|---|---|
| baselines | 13 | 13 |
| recipe | 18 | 18 |
| cv | 20 | 20 |

- baselines missing run IDs: none.
- recipe missing run IDs: none.
- cv missing run IDs: none.


Completion means summary.json exists. Counts refer to the saved planned lists when available; a missing list has an unknown planned count. Only readable completed summaries enter statistics.

Accuracies are percentages; gaps are percentage points. All standard deviations use ddof=1 (N/A for a single seed or fold). Missing metric values are N/A; means use available values. Curve bands show the minimum and maximum at each observed epoch, without interpolation.

## Hold-out baselines

| Config | Params | Seeds completed | Final val acc mean (%) | Std (%) | Min (%) | Max (%) | Best val acc mean (%) | Best epoch mean | Final train acc mean (%) | Gap mean (pp) | Final val loss mean | Min val loss epoch mean | Time/epoch (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cnn16-32-64_plain_e60 | 24058 | 2 | 90.50 | 0.37 | 90.24 | 90.76 | 91.85 | 20.00 | 98.68 | 8.18 | 0.3352 | 20.00 | 3.20 |
| cnn16-32-64_plain | 24058 | 3 | 90.31 | 0.09 | 90.24 | 90.41 | 91.02 | 11.00 | 93.82 | 3.51 | 0.2679 | 13.00 | 4.33 |
| mlp120_plain | 95410 | 3 | 89.40 | 0.27 | 89.12 | 89.66 | 89.51 | 12.00 | 93.12 | 3.72 | 0.3109 | 11.00 | 3.80 |
| mlp128_plain | 101770 | 3 | 89.15 | 0.14 | 89.03 | 89.31 | 89.43 | 11.67 | 93.26 | 4.10 | 0.3172 | 10.00 | 3.56 |
| mlp120_plain_e60 | 95410 | 2 | 88.61 | 0.01 | 88.60 | 88.62 | 89.58 | 15.50 | 98.03 | 9.42 | 0.5813 | 11.00 | 3.44 |

![fig_curves_plain15](fig_curves_plain15.png)

## Recipe grid

| Learning rate | WD 0.0005 | WD 0.005 | WD 0.05 |
|---|---|---|---|
| 0.001 | 91.22 ± 0.11 | 91.09 ± 0.01 | 91.24 ± 0.03 |
| 0.003 | 92.09 ± 0.21 | 92.10 ± 0.13 | 92.11 ± 0.01 |
| 0.01 | 92.41 ± 0.12 | 92.51 ± 0.13 | 92.39 ± 0.06 |

Chosen pair: learning rate 0.01, weight decay 0.005; grid_edges: ['lr 0.01 at the edge of the grid'].

![fig_recipe_grid](fig_recipe_grid.png)

## Overfitting (60-epoch plain runs)

| Config | Min val loss epoch mean | Min val loss epoch per seed | Min val loss mean | Last val loss mean | Val acc e15 (%) | Val acc e30 (%) | Val acc e60 (%) | Train acc e60 (%) |
|---|---|---|---|---|---|---|---|---|
| cnn16-32-64_plain_e60 | 20.00 | seed 0: 16; seed 1: 24 | 0.2336 | 0.3352 | 90.21 | 90.22 | 90.50 | 98.68 |
| mlp120_plain_e60 | 11.00 | seed 0: 11; seed 1: 11 | 0.2964 | 0.5813 | 89.54 | 88.84 | 88.61 | 98.03 |

![fig_curves_plain_e60](fig_curves_plain_e60.png)

## 5-fold CV

| Config | Params | Folds completed | Mean (%) | Std (%) | Min (%) | Max (%) | Per-fold final val acc (%) |
|---|---|---|---|---|---|---|---|
| cnn16-32-64_std_lr1e-02_wd5e-03 | 24058 | 5 | 92.40 | 0.43 | 92.03 | 93.06 | fold 0: 92.33; fold 1: 92.55; fold 2: 92.03; fold 3: 92.05; fold 4: 93.06 |
| cnn16-32-64_plain | 24058 | 5 | 90.40 | 1.33 | 88.24 | 91.68 | fold 0: 90.08; fold 1: 90.97; fold 2: 88.24; fold 3: 91.02; fold 4: 91.68 |
| mlp120_plain | 95410 | 5 | 88.77 | 0.32 | 88.36 | 89.23 | fold 0: 88.36; fold 1: 88.68; fold 2: 88.67; fold 3: 89.23; fold 4: 88.90 |
| mlp120_std_lr1e-02_wd5e-03 | 95410 | 5 | 86.27 | 0.20 | 86.03 | 86.57 | fold 0: 86.03; fold 1: 86.57; fold 2: 86.24; fold 3: 86.32; fold 4: 86.18 |

![fig_cv_curves](fig_cv_curves.png)

## Per-class accuracy


Out-of-fold recall (%) over all 60,000 training images; Overall is image-weighted accuracy.

| Class | cnn16-32-64_plain | cnn16-32-64_std_lr1e-02_wd5e-03 | mlp120_plain | mlp120_std_lr1e-02_wd5e-03 |
|---|---|---|---|---|
| T-shirt/top | 89.23 | 87.07 | 81.95 | 83.42 |
| Trouser | 98.50 | 98.60 | 97.92 | 97.28 |
| Pullover | 87.00 | 88.67 | 80.03 | 79.45 |
| Dress | 91.87 | 92.38 | 89.70 | 88.00 |
| Coat | 75.00 | 89.07 | 80.73 | 79.08 |
| Sandal | 96.95 | 97.90 | 95.33 | 93.83 |
| Shirt | 74.67 | 77.82 | 74.43 | 57.73 |
| Sneaker | 96.87 | 97.07 | 95.32 | 93.90 |
| Bag | 97.67 | 98.67 | 96.57 | 95.47 |
| Ankle boot | 96.23 | 96.80 | 95.72 | 94.52 |
| Overall | 90.40 | 92.40 | 88.77 | 86.27 |

### cnn16-32-64_plain: eight most frequent off-diagonal pairs

| True class | Predicted class | Count |
|---|---|---|
| Shirt | T-shirt/top | 791 |
| Coat | Pullover | 611 |
| Coat | Shirt | 588 |
| T-shirt/top | Shirt | 422 |
| Pullover | Shirt | 374 |
| Shirt | Pullover | 356 |
| Coat | Dress | 267 |
| Pullover | Coat | 213 |

![fig_confusion_cnn16-32-64_plain](fig_confusion_cnn16-32-64_plain.png)


### cnn16-32-64_std_lr1e-02_wd5e-03: eight most frequent off-diagonal pairs

| True class | Predicted class | Count |
|---|---|---|
| Shirt | T-shirt/top | 550 |
| T-shirt/top | Shirt | 543 |
| Shirt | Coat | 341 |
| Pullover | Coat | 287 |
| Coat | Shirt | 282 |
| Shirt | Pullover | 279 |
| Pullover | Shirt | 251 |
| Coat | Pullover | 218 |

![fig_confusion_cnn16-32-64_std_lr1e-02_wd5e-03](fig_confusion_cnn16-32-64_std_lr1e-02_wd5e-03.png)


### mlp120_plain: eight most frequent off-diagonal pairs

| True class | Predicted class | Count |
|---|---|---|
| T-shirt/top | Shirt | 710 |
| Shirt | T-shirt/top | 603 |
| Pullover | Shirt | 560 |
| Pullover | Coat | 489 |
| Coat | Shirt | 476 |
| Coat | Pullover | 462 |
| Shirt | Pullover | 413 |
| Shirt | Coat | 309 |

![fig_confusion_mlp120_plain](fig_confusion_mlp120_plain.png)


### mlp120_std_lr1e-02_wd5e-03: eight most frequent off-diagonal pairs

| True class | Predicted class | Count |
|---|---|---|
| Shirt | T-shirt/top | 1076 |
| Shirt | Pullover | 675 |
| Pullover | Coat | 655 |
| Coat | Pullover | 649 |
| T-shirt/top | Shirt | 556 |
| Shirt | Coat | 535 |
| Pullover | Shirt | 416 |
| Coat | Shirt | 367 |

![fig_confusion_mlp120_std_lr1e-02_wd5e-03](fig_confusion_mlp120_std_lr1e-02_wd5e-03.png)

