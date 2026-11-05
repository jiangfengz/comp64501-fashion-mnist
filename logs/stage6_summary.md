# Stage 6: final training and the one official test evaluation

Dates: 2026-11-05 01:23 to 02:34 GMT. Status: DONE, 1/1 run, no retries, no watchdog restarts. Fingerprint digest ef5b8445ba9d.

Records: `logs/pipelines/stage6_final/final_weights.json`, `test_result.json`, `test_started.json`, `test_predictions.pt`, `stage6_finish.log`, `final_test.log`.

## 1. Result

**Official test accuracy: 95.46 % (9,546 of 10,000), through `Net.forward` with flip averaging, on the CPU in float32, as the marker runs it. 98,450 parameters.** The GPU gave the same predictions on all 10,000 images.

The plain number from the same evaluation, recorded for the write-up only, is also 95.46 %. Flip averaging gave no net gain on these 10,000 images. It stays on: it was decided before the test set was looked at, and this number is not used for any choice. The evidence for it is the stage 5 cross-validation: +0.24 +/- 0.06 points on 5 folds of 12,000 images, up in 45 of 45 runs (measured on EMA weights).

Expected from stage 5: 95.30 % plain, 95.55 % with flip. The sampling standard deviation of an accuracy near 95.5 % on 10,000 images is about 0.21 points, so 95.46 % fits both. The plan's target of at least 94 % and the marker's 88 % are met.

Recall per class on the test set:

| Class | Recall (%) |
|---|---|
| T-shirt/top | 91.9 |
| Trouser | 98.9 |
| Pullover | 93.3 |
| Dress | 95.6 |
| Coat | 95.3 |
| Sandal | 99.0 |
| Shirt | 85.2 |
| Sneaker | 98.2 |
| Bag | 99.6 |
| Ankle boot | 97.6 |

The largest confusions are the same as in cross-validation: Shirt to T-shirt 71 images, T-shirt to Shirt 49, Shirt to Coat 35, Pullover to Shirt 26, Coat to Shirt 24, Shirt to Pullover 23.

## 2. What was run

MobileNetV2 20-28-42 (stage 5's `final_config.json`), SGD + Nesterov, lr 0.0204, weight decay 0.00195, batch 128, OneCycle, label smoothing 0.066, crop padding 2 + flip, random erasing 0.262, dropout 0.121, 200 epochs, no EMA, seed 0, all 60,000 training images, no validation set.

Training took 4,050 s (67.5 minutes, 20.2 s per epoch, RTX 4070, nothing else running). Final training loss 0.418, accuracy on augmented batches 98.07 %. The 15 CV runs of this recipe ended at 0.409-0.415 and 98.12-98.44 %, so this run is slightly below that range, as expected with 25 % more images for the same number of epochs. In eval mode on the training images: 99.08 % plain, 99.23 % with flip.

## 3. Checks

Before publishing (`experiments/stage6_finish.py`, 29 checks passed, no test data): the submitted defaults equal `final_config.json`; the run's model and training settings equal it exactly; strict load into `Net()` with no arguments; 98,450 parameters by the marker's count; file 450,931 bytes (limit 2 MB); the marker's model, training and transform checks; CPU and GPU predictions identical on all 60,000 training images in float32.

Publishing: the placeholder weights moved to `logs/pipelines/stage6_final/_archive/model_weights_20261031-003952_c742a0e0.pth`, new `submission/model_weights.pth` has sha256 c72d39c7...557c and matches the run's `weights.pth`. Reloaded from the published file, the first 2,000 CPU predictions are unchanged.

Because the plain and flip test numbers came out exactly equal, the mechanism was checked again on the 60,000 training images, without another pass over the test set: `Net.forward` equals the hand-computed average of the two logits exactly, and flip changed 243 predictions (164 wrong to right, 70 right to wrong, 9 wrong to a different wrong). So the switch is active, and the equal test numbers are the data, not a bug.

The test set was opened once: `experiments/final_test.py`, one CPU pass and one GPU consistency pass, guarded by `test_started.json` and `test_result.json`.

## 4. Handoff to stage 7

- `submission/model_weights.pth` is final. Do not run `uv run -m submission.fashion_training`: it takes over an hour and overwrites the weights.
- Do not relaunch `stage6_final` after editing a fingerprinted file: it would archive the result and retrain. `final_test.py` refuses a second evaluation; that is intended.
- Stage 7 still has to run `create_submission.py` and the three README docker commands. `model_calls.py` prints only pass or fail at 88 %, which reveals nothing new.
- With `FLIP_AVERAGE = True`, inference takes two forward passes per image, and any `val_acc` from `train_fashion_model` is flip-averaged. `posthoc_eval.py` now calls `model.body`, so it still compares plain and flip.

## 5. Design decisions (for the interview)

- Retrain on all 60,000 images, with the configuration and length that were cross-validated: the validation data has done its job, and more training data can only help. There is no validation set left, so training metrics, the CV range and the checks above stand in for it.
- Fix one seed before any result and train once, so that no seed is picked by its outcome.
- Decide flip averaging before the test set is looked at, and write it into the code before training, so the test result cannot influence it.
- Evaluate the test set once, in a script that refuses to run twice, and do not tune on the result.
- Write every setting that affects the result as a default of `Net` and `train_fashion_model`, and check by code that the defaults equal the chosen configuration.
- Keep flip averaging even though the test shows no net gain here: one test set of 10,000 images has a standard deviation of about 0.21 points, weaker evidence than 45 paired cross-validation runs, and choosing on it would make the test number optimistic.

## 6. Incidents

- The session was interrupted at about 01:14 while Codex was writing code; Codex kept running and nothing was lost.
- `git commit` was denied by the auto-mode classifier before launch, because the student had not asked for a commit in this thread. Training did not need it: the fingerprint records the code by content. So the run's records show `c0e93f0+dirty`. The student approved at 01:27 and the code and results went into one commit after the run; its code hash matches the run's fingerprint.
- `test_stage5_report` failed once flip averaging was on, because `posthoc_eval` evaluated through `Net.forward`. Fixed by calling `model.body` in both. Stage 5's results are not affected.
- Wake-up: the desktop task `comp64501-stage5-check` was reused with a new prompt, which kept its stored approval, and its 01:35 test message and its end-of-run message both reached this thread. The Windows toast went out at 02:34:50.

## 7. AI use (for the submission statement)

Claude designed the stage, specified the code, reviewed and ran everything, and wrote this summary. Codex (gpt-6.1-sol, reasoning effort xhigh) wrote the defaults in `submission/fashion_model.py` and `submission/fashion_training.py`, the flip switch in `Net.forward`, `experiments/stage6_finish.py`, `experiments/final_test.py`, `plans/stage6_final.py`, `plans/stage6_smoke.py`, `experiments/test_stage6.py` and the README section from Claude's specification. In review Claude moved the predictions out of the result record and changed `posthoc_eval` and its test to call `model.body`. The student decided on flip averaging.
