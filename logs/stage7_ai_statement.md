# AI use statement, draft for the Canvas submission comment

The README requires this in the submission comment. Leaving it out loses a mark and counts as an academic offence.
The sentence in square brackets must be checked by the student before submitting, because only the student knows it.

---

AI use statement. COMP64501 coursework, student 14431384.

I used AI coding assistants throughout this coursework, as the AI-permitted policy allows.

Claude (Anthropic, through Claude Code) planned the staged experiments with me and designed the validation splits, search spaces, decision rules and experiment pipeline. It wrote the splits, the extensions to `train_fashion_model` and `submission/engine.py`, the experiment plans and search spaces (reading copies of the split, search-space and cross-validation-plan scripts are in `submission/hyperparameter_selection/`), and the specifications for Codex. It reviewed and ran all code and tests, ran and monitored every experiment on my laptop, wrote the stage summaries, and debugged the environment and Docker setup.

Codex (OpenAI, models gpt-6.1-sol and gpt-6-astra) wrote code from Claude's specifications. In `submission/`: seven of the model families and the attention modules in `architectures.py`, the MixUp, CutMix, EMA and channels_last training code, the final defaults in `fashion_model.py` and `fashion_training.py`, and the flip-averaging switch in `Net.forward`. Outside the zip, in `experiments/`: the data exploration script, the report and test scripts, the hardening of the experiment pipeline, the post-hoc evaluation, the final test script, and the script that generates `hyperparam_search_14431384.ipynb`.

[I set the goal of prioritising accuracy within the 100,000-parameter limit, approved each stage of the plan, decided to use flip averaging before the test set was opened, and studied the code and results to prepare for the interview.]

All accuracy figures I report come from recorded runs in the log files. The official test set was evaluated once, after all choices were fixed.
