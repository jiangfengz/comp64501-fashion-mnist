# Stage 5: 5-fold cross-validation and the final choice

Dates: 2026-11-04 03:35 to 21:14 GMT. Status: DONE, 45/45 runs, 0 retries, 50.8 GPU-hours, 17.6 hours of wall-clock time at
`-Parallel 3`. Code: commit 07a44fa; all runs have the same fingerprint (3ae0ce8a8987). All numbers are final-epoch accuracy
on the 5 fixed validation folds of the 60,000 training images; the official test set was not used.

Tables and figures: `logs/pipelines/stage5_cv/stage5_results.md`, `fig_cv_folds.png`, `fig_paired.png`, `fig_curves.png`,
`fig_flip.png`, `fig_confusion.png`. Decision and exact kwargs: `final_config.json`; ranking after the first round:
`selection.json`; per-run extra evaluation: `posthoc.csv`.

## 1. Result

**Final configuration: MobileNetV2 20-28-42, 98,450 parameters, 200 epochs, no EMA. 5-fold CV 95.30 +/- 0.14 % (15 runs, 3 seeds
per fold; std over fold means).**

Recipe: SGD + Nesterov, lr 0.0204, weight decay 0.00195, batch 128, OneCycle, label smoothing 0.066, crop padding 2 + flip, random
erasing 0.262, dropout 0.121.

With flip averaging at inference (not decided, section 4): 95.55 +/- 0.14 % (saved EMA weights, 15 runs).

## 2. What was run

| Stage | Runs | What |
|---|---|---|
| cv | 25 | 5 configurations x 5 folds, seed 0 |
| seeds | 20 | the two best means again with seeds 1 and 2, so 5 folds x 3 seeds each |
| report | 0 | no training: float32 and flip-averaging evaluation of the saved weights, tables, figures |

Round 1, seed 0, mean +/- std over folds (%):

| Configuration | Params | Epochs | CV | CV with flip | Hold-out in stage 4 | CV minus hold-out |
|---|---|---|---|---|---|---|
| GhostNet `ghost-b8de1dae_e120` (MixUp, batch 64) | 99,857 | 120 | 95.32 +/- 0.22 | 95.48 | 95.66 | -0.34 |
| MobileNetV2 `mbv2-e3416c4c_e200` (SGD) | 98,450 | 200 | 95.30 +/- 0.18 | 95.53 | 95.61 | -0.31 |
| ShuffleNetV2 `shuffle-b3a5f97b_e200` | 99,578 | 200 | 95.24 +/- 0.19 | 95.45 | 95.55 | -0.31 |
| GhostNet `ghost-2f852c3d_e120` (mid-range) | 99,857 | 120 | 95.22 +/- 0.24 | 95.46 | 95.51 at 60 epochs | -0.30 |
| MobileNetV2 `mbv2-d863a9c0_e120` (round numbers) | 98,450 | 120 | 95.21 +/- 0.25 | 95.51 | 95.50 at 60 epochs | -0.29 |

Round 2, 5 folds x 3 seeds (%):

| Configuration | Mean | Std over folds | Std over seeds | Per fold |
|---|---|---|---|---|
| `mbv2-e3416c4c_e200` | 95.31 | 0.13 | 0.04 | 95.20, 95.37, 95.16, 95.39, 95.46 |
| `ghost-b8de1dae_e120` | 95.30 | 0.24 | 0.02 | 94.99, 95.40, 95.11, 95.44, 95.56 |

Paired per-fold differences (MobileNetV2 minus GhostNet): +0.21, -0.03, +0.05, -0.05, -0.11. Gap 0.015 points, paired std 0.124.

## 3. Conclusions

1. **The models are tied, and the rule chose MobileNetV2.** The gap of 0.015 points is far below the paired std of 0.124, so by
   the rule fixed in advance the simpler one wins. MobileNetV2 also has the higher mean, a smaller spread over folds (0.13 against 0.24)
   and no MixUp, so the outcome does not depend on the tie rule. All five configurations lie within 0.11 points.
2. **Stage 4's prediction held.** CV is 0.29-0.34 points below stage 4's hold-out numbers, as expected from stage 3 (expected
   95.2-95.4). The hold-out figures were optimistic because the recipes were tuned on those images.
3. **EMA is dropped.** Paired on the same 15 runs its gain is +0.013 +/- 0.046 points. Since EMA does not affect training, the raw number
   (95.30) is the CV estimate of the final model.
4. **The two simple recipes lost little.** They are 0.08-0.11 points behind at 120 epochs, inside the noise, which again suggests the recipe
   search found little beyond a sensible guess.
5. **The hardest classes do not change.** Shirt 85.7 % and T-shirt 90.5 % recall (final model, seed 0, EMA weights); the largest
   confusions are T-shirt to Shirt (6.75 %) and Shirt to T-shirt (6.45 %). The trouser, sandal and bag classes are above 99 %.
6. **Bf16 and float32 agree.** Mean absolute difference 0.02-0.03 points, with no bias, so the logged numbers stand for the marker's
   float32 evaluation.

## 4. Open decision: flip averaging

Averaging the logits of the image and its horizontal flip, in `Net.forward` in eval mode, adds no parameters and no training. It raised the
accuracy in **45 of 45 runs: +0.22 +/- 0.09 points on average, +0.24 +/- 0.06 for the final configuration**. That is far more than any
difference between the configurations, and it does not change the winner. These numbers were measured on EMA weights, because
those are what the runs saved; raw weights should behave about the same but were not measured.

The coursework doc says it might be seen as a trick and to ask the TA first, so it is the student's decision. The weights do not depend on it.

## 5. Training length

The length is the cross-validated one, chosen in stage 4 (60 / 120 / 200 epochs, 3 seeds, hold-out). Curves under OneCycle cannot pick a length,
because stopping early is a different schedule from training for fewer epochs.

For the final configuration the raw validation accuracy keeps rising to the end (95.00 at epoch 180, 95.30 at epoch 200). The EMA curve is 0.08 +/- 0.09
points higher at epoch 180 than at epoch 200 (12 of 15 runs), a small hint and not something to act on. Training accuracy climbs to 98.3 % in the
last 25 epochs, a gap of 3 points, without any fall in raw validation accuracy.

Caveats: the choice of 200 epochs rests on a stage 4 gain of about 0.1 points. Both recipes in the top two were tuned on the hold-out images, which are also part
of these folds, so CV is still slightly optimistic. Two values of the final recipe sit on search-range edges (lr 0.0204, limit 0.02; wd 0.00195, limit 0.002); the mid-range recipes do not beat it,
so there is no sign the edge limits it.

## 6. Handoff to stage 6

Input: `logs/pipelines/stage5_cv/final_config.json` (`model`, `train`; `ema` is null). Train on all 60,000 images (split `full`) with a fixed seed, write these settings into the defaults of `Net` and
`train_fashion_model`, evaluate once on the official test set, save `submission/model_weights.pth`, reload on CPU. Expected test accuracy: near 95.3 %, or near 95.5 % with flip averaging. Decide
flip averaging before looking at the test set, so that the test result does not influence the choice.

## 7. Incidents and framework changes

- **Report on time.** The pipeline finished at 21:14, the Windows toast went out at 21:13:58, the desktop scheduled check (21:17, fired a few minutes late) woke this thread, and wrap-up began by
  21:27. Stage 4's gap was 18 hours.
- **Wake-up path.** Session-bound timers died with the session, as before. A desktop scheduled task can send a message that restarts the thread's session, once the student has approved the send
  tool on the task (Run now, once). Tested unattended at 16:27. `run_scheduled_task` from Claude is blocked by the auto-mode check.
- **Bug found in the smoke test.** A code change during a run made a run retry forever, because archiving a result with a changed fingerprint also reset its attempts. Fixed before launch: such a change now fails
  the pipeline with a notification. The code changes here were deliberate tests in the smoke plan; stage 5's runs were not affected.
- **Framework hardening** (commit 07a44fa, README 'Stage 5 additions', `experiments/test_framework.py`, 36 tests): fingerprint, artefact and metric checks in the completion test; archive instead of delete; STOP file and
  desired_state; one entry gate with a single-instance lock; locked status merges; process identity by creation time; 20-minute no-progress limit; Windows toast; watchdog timing 10 + 10 + 5 < 30 minutes.
  Tested through the real scheduled task: kill and recovery, stop and resume, fingerprint invalidation, notification.
- **Stage 5 itself:** no failures, retries or watchdog restarts. Commit charge stayed at about 36 / 52.8 GB.

## 8. Design decisions (for the interview)

- Use 5 independent folds for the final comparison, because the hold-out split was also used to tune the recipes.
- Compare the top two on the same folds and use the std of the paired differences for the tie rule: fold difficulty is shared, so it is not noise between configurations.
- Fix the decision rules and the simplicity order before any result was seen, so the choice cannot follow the numbers.
- Keep EMA on while measuring: it does not affect training, so one run gives both the raw and the averaged result as an exact pair.
- Keep the length that was cross-validated, instead of reading it off a curve under a schedule that depends on the total length.
- Evaluate in float32 as well as bf16, because the marker runs float32 on CPU.

## 9. AI use (for the submission statement)

Claude designed the stage, wrote `experiments/plans/stage5_cv.py` and its decision rules, reviewed and ran everything, handled the incidents and wrote this summary. Codex (gpt-6-astra, reasoning effort xhigh) wrote the framework
hardening (`common`, `orchestrate`, `pipeline`, `run_one`, `watchdog`, `stop`, `resume`, `notify`, `fingerprint`, `status`, `wait`, `launch.ps1`, `plans/stage5_smoke.py`, `test_framework`) from Claude's specification. Codex (gpt-6.1-sol, reasoning effort xhigh) wrote
`posthoc_eval`, `stage5_report` and `test_stage5_report`. In review Claude changed the notification success check, made the fingerprint ignore line endings, made a busy status file non-fatal during training, kept predictions out of `posthoc.json`, made a mid-run code
change fail instead of retry forever, made the audit read-only, and added a wait for the process lock.
