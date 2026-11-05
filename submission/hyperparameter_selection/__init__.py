"""
Reference copies of the scripts behind the validation splits and the hyperparameter selection.

The model and the training code do not use this package, and nothing in submission/ imports it. The scripts ran
from the repository's experiments/ package (for example `python -m experiments.splits`). They import
experiments.common, experiments.pipeline and, for the searches, Optuna (a development dependency). None of those is
in this zip, so these files are here to read, not to run.

- splits.py: the fixed stratified hold-out split and the 5 cross-validation folds (seed 64501).
- stage3_space.py: the architecture search space, with the width of each shape fitted to the parameter limit.
- stage4_space.py: the training-recipe search space, and how a recipe becomes train_fashion_model arguments.
- stage5_cv.py: the 5-fold cross-validation plan and the decision rules fixed before any result was seen.

The results are in hyperparam_search_14431384.ipynb, uploaded with this submission.
"""
