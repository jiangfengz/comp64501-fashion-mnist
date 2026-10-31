# Stage 2: baselines

Date: 2026-10-31. Status: DONE, 77/77 planned runs completed (stage2_baselines 51/51, stage2_recipe_edge 26/26).
All numbers are final-epoch validation accuracy on the fixed splits (seed 64501); the official test set was not used.

Full tables and figures: `logs/pipelines/stage2_baselines/stage2_results.md` (written by `experiments/stage2_report.py`),
`logs/pipelines/stage2_recipe_edge/recipe_grid_full.md`, `cv_summary.json` in both pipeline folders.

## 1. What was run

| Plan | Stage | Runs | What |
|---|---|---|---|
| `stage2_baselines` | baselines | 13 | plain recipe on the hold-out split: MLP-128 (starter, reference), MLP-120, CNN 16-32-64, 3 seeds; 60-epoch versions of both baselines, 2 seeds |
| | recipe | 18 | CNN under the standard recipe, peak lr {1e-3, 3e-3, 1e-2} x weight decay {5e-4, 5e-3, 5e-2}, 2 seeds |
| | cv | 20 | 5-fold CV: both baselines, plain and standard recipe (lr 1e-2, wd 5e-3) |
| `stage2_recipe_edge` | edge | 16 | lr 1e-2 was the edge of the grid: CNN at lr {2e-2, 5e-2} x the 3 wds; MLP-120 standard recipe at lr {1e-3, 3e-3} |
| | cv | 10 | 5-fold CV: CNN lr 5e-2 wd 5e-3 (the rule's pick on the full grid), MLP-120 lr 3e-3 |

- Plain recipe (the plan's baseline): Adam, constant lr 1e-3, batch 128, 15 epochs, no augmentation, no weight decay.
- Standard recipe (stage 3's): AdamW, OneCycle, 30 epochs, batch 128, basic augmentation (RandomCrop 28 with
  2-pixel zero padding + horizontal flip), weight decay on weights only, no label smoothing.
- Models: `mlp` hidden 120 = 95,410 parameters (hidden 128 = 101,770, over the limit); `simple_cnn` channels
  16-32-64 = 3 x (Conv3x3-BN-ReLU-MaxPool), global average pooling, linear 64->10 = 24,058 parameters.

## 2. Results

5-fold CV (seed 0, mean +/- std over folds):

| Model | Recipe | Params | CV acc (%) |
|---|---|---|---|
| CNN 16-32-64 | standard, lr 1e-2, wd 5e-3 | 24,058 | **92.40 +/- 0.43** |
| CNN 16-32-64 | standard, lr 5e-2, wd 5e-3 | 24,058 | 92.25 +/- 0.33 |
| CNN 16-32-64 | plain | 24,058 | 90.40 +/- 1.33 |
| MLP-120 | plain | 95,410 | 88.77 +/- 0.32 |
| MLP-120 | standard, lr 3e-3 | 95,410 | 88.13 +/- 0.42 |
| MLP-120 | standard, lr 1e-2 | 95,410 | 86.27 +/- 0.20 |

Hold-out (3 seeds, plain recipe): CNN 90.31 +/- 0.09, MLP-120 89.40 +/- 0.27, MLP-128 (starter) 89.15 +/- 0.14.

Standard-recipe grid, CNN, hold-out, mean of 2 seeds (%):

| lr | wd 5e-4 | wd 5e-3 | wd 5e-2 |
|---|---|---|---|
| 1e-3 | 91.22 | 91.09 | 91.24 |
| 3e-3 | 92.08 | 92.10 | 92.11 |
| 1e-2 | 92.41 | 92.51 | 92.40 |
| 2e-2 | 92.55 | 92.45 | 92.53 |
| 5e-2 | 92.62 | 92.65 | 92.36 |

Overfitting (plain recipe, 60 epochs, 2 seeds): the CNN's validation loss is lowest at epochs 16 and 24
(0.234), then rises to 0.335 while training accuracy reaches 98.7 % and validation accuracy stays near 90.5 %.
The MLP's validation loss is lowest at epoch 11 (0.296) and almost doubles by epoch 60 (0.581); validation
accuracy falls from 89.5 % (epoch 15) to 88.6 %.

Per-class recall (CNN, standard recipe, out-of-fold over all 60,000 images): Shirt 77.8 %, T-shirt/top 87.1 %,
Pullover 88.7 %, Coat 89.1 %, Dress 92.4 %; the other five classes 96.8-98.7 %. Most frequent confusions:
Shirt->T-shirt 550, T-shirt->Shirt 543, Shirt->Coat 341, Pullover->Coat 287.

## 3. Conclusions

1. **A small CNN beats the MLP with a quarter of the parameters**: 92.40 % vs 88.77 % (CV), 24k vs 95k
   parameters. The MLP passes the 88 % threshold by less than one point, so it is no safe submission.
2. **The training recipe is worth +2.0 points on the same CNN** (90.40 -> 92.40) and cuts the fold-to-fold
   spread (std 1.33 -> 0.43). With a constant learning rate the last epoch lands at a random point of a noisy
   curve (fold 2: 88.24 %); OneCycle anneals the rate to almost zero, so the last epoch is stable. This matters
   because selection uses the last epoch.
3. **The 24k CNN is capacity-limited under the standard recipe**: training accuracy on augmented images
   (92.7-92.9 %) is about the same as validation accuracy (92.0-93.1 %), so it no longer overfits. More parameters (up to the 100k
   budget) should pay off: stage 3.
4. **Augmentation hurts the MLP** (88.77 -> 88.13 at its best lr): shifted and flipped images are new inputs
   to a model with no translation equivariance, while a CNN shares weights across positions.
5. **Learning rate**: hold-out accuracy rises from 1e-3 to 1e-2 and is flat from 1e-2 to 5e-2 (92.40-92.65,
   within seed noise); weight decay makes no consistent difference (at most 0.3 points within a row, in no consistent direction). The automatic
   rule picked lr 5e-2, but its CV (92.25 +/- 0.33) is no better than lr 1e-2 (92.40 +/- 0.43).
6. **Noise level for later decisions**: seed std on the hold-out split 0.1-0.2 points; fold std 0.3-0.4
   points (standard recipe). Differences under about 0.3 points in a 2-seed hold-out screen are noise.
7. **The hard classes are the upper-body garments** (Shirt, T-shirt, Pullover, Coat), as stage 1 predicted.

## 4. Handoff to stage 3

Standard recipe for the architecture search (decision: the lower end of the lr plateau, because the CV does
not separate 1e-2 from 5e-2 and deeper or wider models usually need a smaller peak rate):

```python
STANDARD = {'n_epochs': 30, 'batch_size': 128, 'learning_rate': 1e-2, 'optimizer': 'adamw',
            'weight_decay': 5e-3, 'scheduler': 'onecycle', 'augment': 'basic', 'num_workers': 4, 'amp': True}
```

- Reference to beat: CNN 16-32-64 under this recipe, 92.40 +/- 0.43 (CV), 92.51 (hold-out, 2 seeds).
- Since the lr optimum was found on a 24k model, check lr {3e-3, 1e-2} for the best family or two before
  trusting the comparison.
- A 30-epoch run takes about 4.3 s per epoch with 3 runs sharing the GPU (about 2.5 min per run).
- Run one pipeline at a time, `-Parallel 3` (see below).

## 5. Incident: memory exhaustion (2026-10-31, about 02:59-03:06)

The edge plan was launched while stage2_baselines was still running, so 6 runs (each with 4 spawned
DataLoader workers) ran at once. This used up the Windows commit limit (32 GB RAM, about 49 GB with the page
file, about 24 GB already in use by other programs). 8 CV runs of stage2_baselines failed all 3 attempts with
`MemoryError`, error 1455 ("paging file too small") and CUDA initialisation errors; the Claude desktop client
froze at the same time. Recovery: the 8 `attempts.json` files were renamed to `attempts_oom_2026-10-31T0300.json`
(kept as the record) and the plan was relaunched with nothing else running; all 8 completed. Results of
completed runs are unaffected (a run either completes or fails). Rule added to `experiments/README.md`: one
pipeline at a time, at most `-Parallel 4`.

## 6. Design decisions (for the interview)

- Baselines are trained the plain way, so that later gains can be attributed: first the recipe (+2.0 points),
  then the architecture (stage 3).
- The starter MLP (128 hidden units) is 1,770 parameters over the limit; 120 hidden units fit and lose nothing
  measurable (89.40 vs 89.15 % hold-out).
- Several seeds and 5-fold CV for every baseline, because single runs differ by up to 3 points (plain CNN folds).
- The learning-rate grid was extended when the best value was at its edge, rather than accepting an edge optimum.
- When two settings are within noise, the safer one is kept (lr 1e-2 rather than 5e-2) and the reason recorded.

## 7. AI use (for the submission statement)

Claude designed and wrote the two plans, ran and monitored them, recovered the failed runs and wrote this
summary. Codex (gpt-6.1-sol, reasoning effort high) wrote `experiments/stage2_report.py` (tables and figures
from the run folders) from Claude's specification; Claude reviewed it, replaced its `common.os` imports with
`import os`, ran it on partial and on complete results, and checked the figures.
