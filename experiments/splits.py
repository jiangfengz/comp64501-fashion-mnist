"""
Fixed validation splits of the 60,000 Fashion-MNIST training images.

The official 10,000-image test set is never used here: every model choice is made on these splits,
and the test set is evaluated once at the very end.

Two schemes, both stratified by class and made once with a fixed seed, then saved to disk so that
every experiment uses exactly the same images:
- holdout: 50,000 train / 10,000 validation, for fast screening of many configurations.
- cv5:     5-fold stratified cross-validation (12,000 validation images per fold), for the
           precise comparison of the final few candidates (mean +/- std over folds).

Usage (from the repo root):
    .venv/Scripts/python -m experiments.splits          # create the file (refuses to overwrite)
    .venv/Scripts/python -m experiments.splits --check  # verify the saved file against the dataset
"""
import argparse
import hashlib
import json
import os

import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

SPLIT_SEED = 64501
HOLDOUT_VAL_SIZE = 10_000
N_FOLDS = 5
N_TRAIN_IMAGES = 60_000

SPLITS_DIR = os.path.join(os.path.dirname(__file__), 'splits')
SPLITS_FILE = os.path.join(SPLITS_DIR, 'fashion_mnist_splits.npz')
SUMMARY_FILE = os.path.join(SPLITS_DIR, 'splits_summary.json')


def _labels_digest(labels):
    return hashlib.sha256(np.asarray(labels, dtype=np.int64).tobytes()).hexdigest()


def load_labels(root='./data'):
    import torchvision
    ds = torchvision.datasets.FashionMNIST(root=root, train=True, download=True)
    return ds.targets.numpy().astype(np.int64)


def make_splits(labels, seed=SPLIT_SEED):
    """Return (holdout_is_val, cv_fold): a bool mask and a fold id (0..4) for every training image."""
    n = len(labels)
    idx = np.arange(n)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=HOLDOUT_VAL_SIZE, random_state=seed)
    _, val_idx = next(sss.split(idx, labels))
    holdout_is_val = np.zeros(n, dtype=bool)
    holdout_is_val[val_idx] = True

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    cv_fold = np.full(n, -1, dtype=np.int8)
    for k, (_, fold_val_idx) in enumerate(skf.split(idx, labels)):
        cv_fold[fold_val_idx] = k
    assert (cv_fold >= 0).all()
    return holdout_is_val, cv_fold


def save_splits(labels, path=SPLITS_FILE, summary_path=SUMMARY_FILE):
    holdout_is_val, cv_fold = make_splits(labels)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, holdout_is_val=holdout_is_val, cv_fold=cv_fold,
                        labels_sha256=np.array(_labels_digest(labels)), seed=np.array(SPLIT_SEED))
    summary = summarise(labels, holdout_is_val, cv_fold)
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    return summary


def summarise(labels, holdout_is_val, cv_fold):
    counts = lambda mask: np.bincount(labels[mask], minlength=10).tolist()
    summary = {
        'seed': SPLIT_SEED,
        'n_images': int(len(labels)),
        'labels_sha256': _labels_digest(labels),
        'holdout': {'n_train': int((~holdout_is_val).sum()), 'n_val': int(holdout_is_val.sum()),
                    'val_class_counts': counts(holdout_is_val),
                    'train_class_counts': counts(~holdout_is_val)},
        'cv5': {f'fold{k}': {'n_val': int((cv_fold == k).sum()), 'val_class_counts': counts(cv_fold == k)}
                for k in range(N_FOLDS)},
        # how much the hold-out validation set overlaps each CV fold (they are independent splits)
        'holdout_val_in_each_fold': [int((holdout_is_val & (cv_fold == k)).sum()) for k in range(N_FOLDS)],
    }
    return summary


def load_splits(path=SPLITS_FILE, labels=None):
    """Load the saved splits; if labels are given, check they are the labels the splits were made for."""
    with np.load(path) as z:
        holdout_is_val, cv_fold = z['holdout_is_val'], z['cv_fold']
        digest = str(z['labels_sha256'])
    if labels is not None and _labels_digest(labels) != digest:
        raise ValueError('Dataset labels do not match the labels the saved splits were made for.')
    return holdout_is_val, cv_fold


def get_indices(split, fold=None, labels=None, path=SPLITS_FILE):
    """
    Return (train_indices, val_indices) as int64 arrays into the 60,000 training images.
      split='holdout'        -> the fixed 50,000 / 10,000 split
      split='cv', fold=0..4  -> the training folds / validation fold k
      split='full'           -> all 60,000 for training, no validation (final model)
    """
    if split == 'full':
        return np.arange(N_TRAIN_IMAGES, dtype=np.int64), np.array([], dtype=np.int64)
    holdout_is_val, cv_fold = load_splits(path, labels)
    if split == 'holdout':
        val_mask = holdout_is_val
    elif split == 'cv':
        if fold is None or not 0 <= int(fold) < N_FOLDS:
            raise ValueError(f'cv split needs fold in 0..{N_FOLDS - 1}, got {fold}')
        val_mask = cv_fold == int(fold)
    else:
        raise ValueError(f"Unknown split '{split}', must be 'holdout', 'cv' or 'full'")
    return np.flatnonzero(~val_mask).astype(np.int64), np.flatnonzero(val_mask).astype(np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true', help='verify the saved splits instead of creating them')
    args = parser.parse_args()

    labels = load_labels()
    if args.check or os.path.exists(SPLITS_FILE):
        if not args.check:
            print(f'{SPLITS_FILE} already exists; not overwriting. Checking it instead.')
        holdout_is_val, cv_fold = load_splits(labels=labels)
        remade = make_splits(labels)
        same = np.array_equal(remade[0], holdout_is_val) and np.array_equal(remade[1], cv_fold)
        print(json.dumps(summarise(labels, holdout_is_val, cv_fold), indent=2))
        print('Saved splits match a fresh re-split with the same seed:', same)
        return
    summary = save_splits(labels)
    print(json.dumps(summary, indent=2))
    print(f'Saved {SPLITS_FILE}')


if __name__ == '__main__':
    main()
