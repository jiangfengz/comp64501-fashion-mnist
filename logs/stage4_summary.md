# Stage 4: training recipe search

Dates: 2026-11-01 13:11 to 2026-11-03 08:39 (paused by the student 11-01 17:40 to 11-02 05:10). Status: DONE, 186/186
distinct runs completed (198/198 planned, because the confirm stage reuses 12 search runs), 0 failed for good, 92.6
GPU-hours of training, about 32 hours of wall-clock time. All numbers are final-epoch validation accuracy on the
fixed hold-out split (seed 64501, 50,000 / 10,000); the official test set was not used.

Full tables and figures: `logs/pipelines/stage4_recipe/stage4_results.md` (written by `experiments/stage4_report.py`),
figures `fig_search_progress.png`, `fig_importance.png`, `fig_hparams.png`, `fig_ablation.png`, `fig_epochs.png`,
`fig_curves.png`; decisions in `search_summary.json`, `recipes.json`, `handoff.json` in the same folder.

## 1. What was run

The three stage-3 models stayed fixed; only the training recipe changed.

| Stage | Runs | What |
|---|---|---|
| search0-4 | 123 | per model 41 recipes, 60 epochs, seed 0: stage 3's recipe, a "modern" guess (label smoothing 0.1, random erasing 0.25, EMA), 11 random, then 4 x 7 from Optuna TPE |
| confirm | 36 (24 new) | each model's 3 best recipes and stage 3's recipe, seeds 0-2 |
| ablation | 21 | the best model's best recipe (GhostNet) with one component off at a time, and all regularisers off, 3 seeds |
| long | 18 | each model's best recipe at 120 and 200 epochs, 3 seeds |

Search space (`experiments/stage4_space.py`): AdamW (peak lr 3e-3 to 6e-2, wd 5e-4 to 0.1) or SGD + Nesterov (lr 0.02 to
0.5, wd 1e-5 to 2e-3); batch 64 / 128 / 256; OneCycle or cosine with 5 % warm-up; label smoothing 0 to 0.15; crop padding
1-4; flip on / off; TrivialAugmentWide on / off; random erasing 0 to 0.5; none / MixUp (alpha 0.2) / CutMix (alpha 1.0)
with probability 0.5 per batch; EMA (decay 0.999) on / off; dropout before the classifier 0 to 0.3.

Changes from the plan: 41 trials per model instead of 50-100, and no pruner, because accuracy part-way through a
OneCycle or cosine schedule is not comparable between recipes; the compute went to the 3-seed confirmation and long
training. Epochs were not in the TPE space, because longer usually scores higher and TPE would only chase length.
Knowledge distillation and flip averaging at inference (optional in the plan) were not tried.

## 2. Results

| Model | Params | Stage 3 recipe, 30 epochs* | Stage 3 recipe, 60 epochs | Best recipe, 60 epochs | Best recipe, best length |
|---|---|---|---|---|---|
| GhostNet 44-88-174, ECA | 99,857 | 94.97 +/- 0.12 | 94.81 +/- 0.03 | 95.52 +/- 0.11 | **95.66 +/- 0.03** (120 epochs) |
| MobileNetV2 20-28-42, k5 | 98,450 | 95.00 +/- 0.14 | 94.88 +/- 0.07 | 95.52 +/- 0.06 | **95.61 +/- 0.04** (200 epochs) |
| ShuffleNetV2 48-96-194 | 99,578 | 94.77 +/- 0.12 | 94.88 +/- 0.21 | 95.42 +/- 0.12 | **95.55 +/- 0.17** (200 epochs) |

Mean +/- std over 3 seeds (%). *From stage 3 with the code before this stage's changes: a cross-version reference, not
a controlled comparison. The other columns all use the same submission code.

Best recipes (`handoff.json` has the exact kwargs):

- GhostNet: AdamW lr 0.00308, wd 0.0955, batch 64, cosine, label smoothing 0.022, crop 2 + flip, erasing 0.283, MixUp, EMA, dropout 0.011.
- MobileNetV2: SGD lr 0.0204, wd 0.00195, batch 128, OneCycle, label smoothing 0.066, crop 2 + flip, erasing 0.262, EMA, dropout 0.121.
- ShuffleNetV2: AdamW lr 0.0142, wd 0.0225, batch 128, OneCycle, label smoothing 0.139, crop 2 + flip, erasing 0.367, EMA, dropout 0.025.

Length (best recipe, 3 seeds): MobileNetV2 95.52 / 95.58 / 95.61 at 60 / 120 / 200 epochs; GhostNet 95.52 / 95.66 / 95.65;
ShuffleNetV2 95.42 / 95.41 / 95.55.

Ablation (GhostNet at 60 epochs, full recipe 95.52; difference in points, paired std in brackets): label smoothing
off -0.26 (0.35), MixUp off -0.20 (0.19), erasing off -0.16 (0.12), flip off -0.16 (0.31), EMA off -0.08 (0.18),
dropout off -0.03 (0.17), all regularisers off -0.45 (0.16).

EMA against the raw weights of the same run (a true paired comparison, since EMA does not affect training): -0.01
points on average at 60 epochs (134 runs), +0.02 at 120 and -0.02 at 200 (9 runs each).

Per-class recall on the hold-out images (best configurations): Shirt 85.5-86.1 %, T-shirt 92.0-92.2 %, Pullover
93.4-93.8 %, Coat 94.1-94.4 %, Dress 95.4-95.7 %, the other five classes 97.6-99.8 %.

## 3. Conclusions

1. **The recipe is worth 0.5-0.7 points at equal length** (0.71 GhostNet, 0.64 MobileNetV2, 0.54 ShuffleNetV2 at 60
   epochs), and 0.6-0.8 points with the longer training, against stage 3's 30-epoch numbers.
2. **Longer training alone does nothing; it needs regularisation.** Stage 3's recipe did not improve from 30 to 60
   epochs (-0.12, -0.16, +0.11 points). With regularisation, 60 to 200 epochs adds only 0.09-0.13 points, about one
   seed std, so the choice of 120 or 200 epochs is weakly supported.
3. **The three models are still tied** (95.55-95.66 with seed std 0.03-0.17). Nothing here separates them.
4. **Regularisers mostly substitute for each other.** Switching off any one costs less than the noise, but all together
   cost 0.45 points.
5. **EMA adds nothing to the final accuracy.** It appears in all of each model's top 10 recipes, yet the paired comparison gives
   0.0 points: with the learning rate annealed to about 0 the raw weights settle by themselves. The observational
   average that favours it is confounded. It can be dropped to simplify the training code.
6. **The search found little beyond a sensible guess.** MobileNetV2's hand-written "modern" recipe (AdamW lr 0.01, wd
   0.005, label smoothing 0.1, erasing 0.25, EMA) reached 95.50 +/- 0.11, tied with TPE's best (95.52). The core is label
   smoothing plus random erasing plus crop and flip.
7. **TrivialAugment did not help at 60 epochs.** None of the top 10 recipes of any model uses it (trial averages
   0.5-0.8 points lower; observational). Mixing depends on the model: 8 of GhostNet's top 10 recipes use MixUp or CutMix,
   none of the other two models' top 10 do.
8. **Two winners sit on search-range edges**, but with no sign that the edge limits them. MobileNetV2's SGD recipe is at
   the low lr edge (0.0204, limit 0.02) and the high wd edge (0.00195, limit 0.002); GhostNet's is at lr 0.00308 (limit
   0.003) and wd 0.0955 (limit 0.1). Mid-range recipes tie with both (95.50 and 95.51).

Caveats: the recipes were chosen on these same 10,000 validation images, so these numbers are optimistic. CV has run
0.3-0.4 points below hold-out for these models (stage 3: 94.68, 94.57, 94.38 against 95.00, 94.97, 94.77), so expect about
95.2-95.4 % in CV. fANOVA importances come from TPE's biased sample of 41 trials and disagree between models; they are
a hint only. Recipes were tuned at 60 epochs and then lengthened; the train-validation gap grows with length for
MobileNetV2 (1.2 to 2.7 points) and ShuffleNetV2 (0.3 to 2.1 points), so stronger regularisation might suit long runs.
This was not tested.

## 4. Handoff to stage 5

Input: `logs/pipelines/stage4_recipe/handoff.json` (model and train kwargs for the three configurations above).

- Plan: 5-fold CV of the best 3-5 configurations, then 3 seeds of the final 2. The plan's rule applies: when the top two differ
  by less than one std, take the simpler one.
- Suggested extra CV entries, simpler and mid-range: MobileNetV2 with the "modern" recipe (`mbv2-d863a9c0`), and GhostNet
  with `ghost-2f852c3d` (AdamW lr 0.0173, wd 0.0144, batch 128, cosine, label smoothing 0.013, crop 1 + flip, erasing 0.293,
  EMA, dropout 0.064; 95.51 +/- 0.11 at 60 epochs, no MixUp, half the steps of batch 64). Consider EMA off (conclusion 5).
- Time: 25.5 / 30.5 / 20.1 s per epoch (MobileNetV2 / GhostNet / ShuffleNetV2, 3 runs sharing the GPU, including start-up).
  The three handoff configurations x 5 folds are about 18 GPU-slot hours, about 6 hours at 3 in parallel.
- Settings: num_workers 1, `-Parallel 3`, channels_last for MobileNetV2 only.
- Framework gaps against the student's updated guides (`~/.claude/guides/long-running.md`, `experiments.md`), to close
  before the next long run: the pipeline does not notify the student itself when it ends; a run's completion check uses the
  config hash only, not a code, data and dependency fingerprint; there is no STOP file or `desired_state`;
  `experiments/wait.py` still uses a 20-minute heartbeat limit (the guide says 30).

## 5. Incidents

- **Report missed.** The pipeline finished on 11-03 08:39, inside the estimate (08:00-12:00), and wrote its report, but
  Claude was not woken and did not report it. The student's message on 11-04 02:26 triggered this summary: a gap of about 18
  hours. The session timers were lost with the session process, the known limitation. The missing piece is a direct
  notification from the pipeline (section 4).
- **Pause and resume.** Paused by the student with `stop.py` at 11-01 17:40 after 28 runs; 3 running runs were killed
  and rerun. One leftover run process had to be killed by hand after `stop.py`. Resume at 11-02 05:10 skipped the 28 finished
  runs and TPE continued as designed.
- **Queue order.** Three MobileNetV2 runs at once were slower than a mix of models, so at 11-01 13:19 the queue was
  changed to alternate the models; 3 runs lost about 7 minutes. Run ids and configurations did not change.
- **Permission block.** Claude Code's auto-mode permission check blocked starting the scheduled task (11-02 04:18 to
  05:10), until the student added an allow rule for `experiments\launch.ps1`.
- **Time estimate.** The first estimate (11-02 midday), taken from a short speed test, was too early. After correcting it
  from real epoch times the estimate was 11-03 08:00-12:00, and the run finished at 08:39.
- **Failures.** None: the only retries are the 6 runs interrupted by the two restarts. Commit charge at the last reading
  after the resume was 48.9 / 50.4 GB, with the page file growing on demand; it was not logged after that. All 186 runs used the same submission code (no change from commit
  ae55943 on; the "+dirty" tag comes from the untracked `submission/model_weights.pth`), and every saved state_dict reproduced
  its final accuracy within 0.02 points on reload.

## 6. Design decisions (for the interview)

- Search optimiser, schedule, augmentation and regularisation together, because they interact (stronger augmentation can
  change the best learning rate), then confirm with 3 seeds to remove the optimism of picking the best of 41 noisy runs.
- Keep training length out of the search: compare lengths separately once the recipe is fixed.
- Plant stage 3's recipe in the search, so "what did the search buy?" has a direct answer at equal length.
- Use ablation for controlled evidence: the marginal averages over TPE trials are confounded by what TPE chose to try.
- Use the raw-versus-EMA pair from the same run as the cleanest test of EMA: same training, different final weights.
- Weight decay ranges differ per optimiser because AdamW's decay is decoupled and multiplied by the lr, while SGD's is an L2
  penalty, so their scales are not comparable.
- Remove per-step `.item()` calls and use 1 data worker with 3 parallel runs: these small models are limited by the CPU queuing
  GPU work, not by data loading (2, 3 and 6 workers gave the same epoch time).

## 7. AI use (for the submission statement)

Claude designed the experiment, wrote `experiments/stage4_space.py` and the plan files (`stage4_recipe`, `stage4_smoke`,
`stage4_speed`), reviewed and ran everything, handled the incidents and wrote this summary. Codex (gpt-6.1-sol,
reasoning effort xhigh) wrote the MixUp / CutMix, EMA and channels_last training code, `experiments/test_training_features.py`
and `experiments/stage4_report.py` from Claude's specifications. In review Claude changed the EMA update to one fused lerp,
removed the per-step GPU syncs from `engine.train`, and drew the MixUp permutation on the batch's device.
