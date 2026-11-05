# Stage 7: packaging and Docker checks

Date: 2026-11-05, from 03:14 to about 04:15 GMT. Status: all checks passed. What is left is the student's: upload to Canvas and paste the AI statement.

Outputs of every check: `logs/stage7/`; the first round, before the scripts were added, is in `logs/stage7/before_scripts/`. Nothing was retrained, and the official test set was not evaluated again.

## 1. Result

**`14431384.zip` is ready: 551,025 bytes (0.53 MB, limit 2 MB), 18 files, sha256 75408c24...2be8. It passes the build and both README runs from a clean Docker build.**

The marker's output from `docker run --rm test`:

```
STUDENT_ID: 14431384
ACCURACY_CHECK: PASSED
PARAMETERS: 98450
TRAINING_CHECK: PASSED
```

## 2. Checks

The table is for the final zip. The whole set was run twice: first without the extra scripts (section 3), then with them.

| Check | Result |
|---|---|
| Git tree at the start | clean at commit 9913a64, branch `work` |
| `model_calls.py`, `utils.py`, `Dockerfile`, `create_submission.py`, `.dockerignore`, `README.md` against upstream 78fe022 | identical |
| `STUDENT_ID` | '14431384' |
| Weights | sha256 c72d39c7...557c before and after every step, same inside the zip and the container |
| `uv lock --check` with uv 0.13.6 | passes; lock revision 5 |
| Linux entries in the lock | torch 2.14.1+cpu, torchvision 0.29.1+cpu, no nvidia or CUDA packages |
| Imports in `submission/*.py`, by AST, including imports inside functions | torch, torchvision, numpy, sklearn, standard library, `submission`; no dev package |
| `uv run model_calls.py` on the laptop | ACCURACY_CHECK PASSED, PARAMETERS 98450, TRAINING_CHECK PASSED, 7 s |
| `uv run create_submission.py` | 18 files; no notebook, `data/` or `__pycache__`; every file byte-identical to the tree |
| `docker build --no-cache --pull -t test .` from the unzipped folder | passes, Python 3.12.16, torch 2.14.1+cpu |
| `docker run --rm --network=none test` | exit 0, PARAMETERS 98450, TRAINING_CHECK PASSED, then the expected "needs network" message |
| `docker run --rm test` | exit 0, ACCURACY_CHECK PASSED, 19 s including the download |
| torch in the container | `2.14.1+cpu False` |
| Dev packages in the container | optuna, matplotlib, notebook, ipykernel absent |

Extra checks beyond the README, because the Dockerfile's comment mentions a read-only filesystem and marking runs without network:

| Check | Result |
|---|---|
| `--network=none --read-only --tmpfs /tmp`, test set mounted read-only | ACCURACY_CHECK PASSED, 20 s. This is the closest run to marking |
| `--network=none --read-only --tmpfs /tmp`, no test set | TRAINING_CHECK PASSED, then the marker's own "read-only" message for the missing data |
| `--read-only` with no writable `/tmp` (first round only) | `uv run` itself stops before any Python starts ("Read-only file system ... /tmp"). Every submission would fail the same way, so it says nothing about this code |

The submitted code writes to disk only in `main()` (`torch.save`), which the marker does not call.

## 3. Experiment scripts in the zip

The README says to include additional files "as needed in the submission/ directory, such as additional modules or scripts you use for hyperparameter selection". The student decided at 04:03 to include four, in `submission/hyperparameter_selection/`:

| File | What it shows |
|---|---|
| `splits.py` | the fixed stratified hold-out split and the 5 folds |
| `stage3_space.py` | the architecture search space and fitting the width to the parameter limit |
| `stage4_space.py` | the training-recipe search space |
| `stage5_cv.py` | the cross-validation plan and the decision rules fixed before any result |

They are byte-identical copies of the files in `experiments/`, plus an `__init__.py` whose docstring says what they are. They are there to read: they import `experiments.common`, `experiments.pipeline` and, for the searches, Optuna, none of which are in the zip, so they do not run from there. Nothing in `submission/` imports them, and in the container importing the model, the training code and the package loads none of the four. The zip grew by 17 KB. The other experiment scripts stay out, so the scheduling framework is not part of the submitted code.

The run fingerprint covers `submission/*.py` but not subfolders. Its digest is unchanged (ef5b8445ba9d), so stage 6's records stay valid.

## 4. The notebook

`hyperparam_search_14431384.ipynb` (610 KB, uploaded separately, not in the zip) summarises all stages from the saved logs, with 6 figures, the decision log and the limitations. It trains nothing, opens no test data and reads the test result only from `test_result.json`. Its last cell checks 35 numbers against the stage summaries, and all pass. Rebuild: `python -m experiments.build_hyperparam_notebook`, then nbconvert with `--execute --inplace`.

The official test accuracy appears in it. It is a result in a write-up and was not used for any choice.

## 5. Left for the student

1. Upload `14431384.zip` and `hyperparam_search_14431384.ipynb` on Canvas, by 17 Nov 14:00.
2. Paste the AI statement from `logs/stage7_ai_statement.md` into the submission comment, after checking the sentence in square brackets.

## 6. Incident: Docker Desktop crash

Docker Desktop was not running at the start. Claude started it from its own shell (by accident, through `Docker Desktop.exe --version`), and it crashed in 8 seconds with "initializing Secrets Engine ... engine.sock ... The file cannot be accessed by the system". The student saw the dialog and sent a screenshot.

Cause: the Claude desktop app is an MSIX package with its data on `D:\WpSystem`, so any process it starts sees a virtualised `%LOCALAPPDATA%`. New folders land on D:. Docker's cleanup rename of `docker-secrets-engine` into `docker-secrets-engine.stale\<time>` then failed with "cannot move the file to a different disk drive", and the backend crashed on `engine.sock`, an old socket file that Windows build 26300 cannot open. The evidence: a plain new folder directly under `%LOCALAPPDATA%` could not be renamed from a Claude shell either, and folders there report different device numbers and free space.

Fix: quit the crashed instance, then start Docker Desktop through Explorer. The engine was ready in about 6 s both times, with no settings changed and nothing deleted. "Reset to factory defaults" was not pressed. Recorded in project memory `comp64501-docker-testing`.

Docker Desktop was stopped again at the end of the checks, as it was at the start. Left behind: old sockets moved aside by Docker under `%LOCALAPPDATA%\Docker\run.stale\`, and the empty folder `docker-secrets-engine.stale`. Earlier zips and their unzipped copies moved to `docker_test/_archive_stage1_20261031/` and `docker_test/_archive_20261105_without_scripts/`, not deleted. The scheduled task `COMP64501-watchdog` still runs every 10 minutes and does nothing while no pipeline runs; it can be removed after submission.

## 7. Design decisions (for the interview)

- Test the exact zip, unzipped into a new folder and built with `--no-cache --pull`, because that is what the marker has; a cached build could hide a dependency problem.
- Flip averaging lives inside `Net.forward`, in eval mode only, so the evaluation transforms stay deterministic and pass the marker's check, and training is unchanged.
- The marker's script prints only pass or fail at 88 %, so these runs add no information about the test set.
- Include the splits, search spaces and cross-validation plan so the validation procedure can be read in the submission, and leave out the scheduling framework, which only ran the experiments and decided nothing about the model.

## 8. AI use (for the submission statement)

Claude ran all the checks, diagnosed the Docker crash, wrote this summary and the AI statement, specified the notebook, reviewed Codex's script line by line, ran it and looked at every figure. Codex (gpt-6.1-sol, reasoning effort xhigh) wrote `experiments/build_hyperparam_notebook.py` from that specification. In review Claude numbered the stages to match the sections, collapsed and sorted the two long tables, explained why the single-seed curves sit above the 3-seed means, removed the zero row from the ablation chart, and reworded text that assumed the reader had the internal summaries. The student decided to include the four scripts; Claude copied them and wrote the package docstring.
