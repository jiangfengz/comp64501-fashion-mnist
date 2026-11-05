"""Evaluate saved validation weights in float32, with and without horizontal flips.

python -m experiments.posthoc_eval [--plan stage5_cv] [--cpu]
No training is performed. JSON accuracies are fractions; predictions retain the
validation index order. Imports of torch and the training-data helpers are lazy.
"""

import argparse
import csv
import math
import os
from pathlib import Path
import tempfile

from experiments.common import PIPELINES_DIR, RUNS_DIR, now_iso, read_json, write_json


PLAN = 'stage5_cv'
EVALUATOR_VERSION = 1
CSV_COLUMNS = ('run_id', 'name', 'fold', 'seed', 'acc_logged', 'acc_float32',
               'acc_flip', 'n_wrong_to_right', 'n_right_to_wrong')


def error_text(error):
    return f'{type(error).__name__}: ' + ' '.join(str(error).splitlines())


def fingerprint(summary, weights_path):
    stat = Path(weights_path).stat()
    return {'config_hash': summary.get('config_hash'), 'weights_size': stat.st_size,
            'weights_mtime': stat.st_mtime, 'weights_mtime_ns': stat.st_mtime_ns,
            'evaluator_version': EVALUATOR_VERSION}


def cache_matches(posthoc, expected):
    if not isinstance(posthoc, dict) or not expected.get('config_hash'):
        return False
    if any(posthoc.get(key) != value for key, value in expected.items()):
        return False
    for key in ('acc_float32', 'acc_flip'):
        value = posthoc.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            return False
    return all(isinstance(posthoc.get(key), int) and posthoc[key] >= 0
               for key in ('n_wrong_to_right', 'n_right_to_wrong'))


def validation_provider():
    """Load the training dataset once. main caches materialised data by split/fold."""
    dataset = None

    def load(config):
        nonlocal dataset
        from experiments.splits import get_indices
        from submission import engine
        from submission.fashion_training import get_transforms, load_training_data, materialise

        if dataset is None:
            dataset = load_training_data()
        labels = dataset.targets.numpy()
        _, val_idx = get_indices(config['split'], config.get('fold'), labels=labels)
        if not len(val_idx):
            raise ValueError('run has no validation images')
        return materialise(engine.SubsetWithTransform(dataset, val_idx, get_transforms('eval')))

    return load


def evaluate(model, data, device):
    """Average logits, never probabilities or class IDs; no autocast on either pass."""
    import torch

    if isinstance(data, tuple) and len(data) == 2:
        data = torch.utils.data.TensorDataset(*data)
    loader = torch.utils.data.DataLoader(data, batch_size=1000, shuffle=False, num_workers=0)
    model = model.to(device=device, dtype=torch.float32).eval()
    plain, flipped, targets = [], [], []
    # CUDA's TF32 convolution/matmul shortcuts would weaken the float32 comparison.
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.inference_mode():
            for images, labels in loader:
                images = images.to(device=device, dtype=torch.float32)
                logits = model.body(images)  # .body: plain logits whatever FLIP_AVERAGE says
                flip_logits = model.body(torch.flip(images, dims=[3]))
                plain.append(logits.argmax(1).cpu())
                flipped.append(((logits + flip_logits) / 2).argmax(1).cpu())
                targets.append(labels.to(dtype=torch.int64, device='cpu'))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn
    if not targets:
        raise ValueError('empty validation data')
    plain, flipped, targets = map(torch.cat, (plain, flipped, targets))
    correct, correct_flip = plain.eq(targets), flipped.eq(targets)

    def recalls(predictions):
        return [float(predictions[targets == c].eq(c).double().mean())
                if bool((targets == c).any()) else None for c in range(10)]

    return {'n_images': len(targets), 'acc_float32': float(correct.double().mean()),
            'acc_flip': float(correct_flip.double().mean()),
            'recall_float32': recalls(plain), 'recall_flip': recalls(flipped),
            'n_wrong_to_right': int((~correct & correct_flip).sum()),
            'n_right_to_wrong': int((correct & ~correct_flip).sum()),
            'predictions_float32': plain.tolist(), 'predictions_flip': flipped.tolist()}


def write_csv(path, rows):
    """Replace the table atomically, including when there are no finished runs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', newline='', encoding='utf-8',
                                         dir=path.parent, suffix='.tmp', delete=False) as handle:
            temporary = handle.name
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.remove(temporary)


def main(pipeline_dir=None, runs_dir=None, *, plan=PLAN, cpu=False, data_loader=None):
    """Return an exit code. data_loader(config) may inject a Dataset or (X, y).

    Both the default and injected loaders are called at most once per split/fold.
    Cached runs do not load torch, the source dataset, or any validation tensors.
    """
    pipeline = Path(pipeline_dir) if pipeline_dir is not None else Path(PIPELINES_DIR) / plan
    runs = Path(runs_dir) if runs_dir is not None else Path(RUNS_DIR) / plan
    specs, failed = {}, False
    manifests = sorted(pipeline.glob('stage*_runs.json'))
    if not manifests:
        print(f'No stage manifests in {pipeline}', flush=True)
    for path in manifests:
        try:
            manifest = read_json(path)
            if not isinstance(manifest, list):
                raise ValueError('expected a list of run specs')
            for index, spec in enumerate(manifest):
                if not isinstance(spec, dict) or not isinstance(spec.get('run_id'), str) or not spec['run_id']:
                    failed = True
                    print(f'FAILED {path.name} entry {index}: invalid run spec', flush=True)
                    continue
                specs.setdefault(spec['run_id'], spec)
        except Exception as error:
            failed = True
            print(f'FAILED {path.name}: {error_text(error)}', flush=True)

    rows, tensors = [], {}
    provider = data_loader if data_loader is not None else validation_provider()
    for run_id, spec in specs.items():
        directory = runs / run_id
        summary_path, weights = directory / 'summary.json', directory / 'weights.pth'
        if not summary_path.is_file() or not weights.is_file():
            missing = [p.name for p in (summary_path, weights) if not p.is_file()]
            print(f'SKIP {run_id}: missing {", ".join(missing)}', flush=True)
            continue
        try:
            summary = read_json(summary_path)
            if not isinstance(summary, dict):
                raise ValueError('unreadable summary.json')
            expected = fingerprint(summary, weights)
            posthoc_path = directory / 'posthoc.json'
            try:
                posthoc = read_json(posthoc_path)
            except (OSError, ValueError, UnicodeError):
                posthoc = None
            cached = cache_matches(posthoc, expected)
            if not cached:
                import torch
                from submission.fashion_model import Net

                config = read_json(directory / 'config.json')
                if not isinstance(config, dict):
                    raise ValueError('missing or invalid config.json')
                device = torch.device('cuda' if not cpu and torch.cuda.is_available() else 'cpu')
                model = Net(**config['model'])
                model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
                key = (config['split'], config.get('fold'))
                if key not in tensors:
                    tensors[key] = provider(config)
                result = evaluate(model, tensors[key], device)
                # the 12,000 predictions would add about 100 KB per run to a file kept in git; only the counts are used
                for field in ('predictions_float32', 'predictions_flip'):
                    result.pop(field)
                posthoc = {**result, **expected,
                           'run_id': run_id, 'name': spec.get('name'), 'fold': spec.get('fold'),
                           'seed': spec.get('seed'), 'device': str(device), 'dtype': 'float32',
                           'evaluated_at': now_iso()}
                # Do not publish results for weights replaced during evaluation.
                latest_summary = read_json(summary_path)
                if not isinstance(latest_summary, dict) or fingerprint(latest_summary, weights) != expected:
                    raise RuntimeError('summary or weights changed during evaluation; rerun posthoc_eval')
                write_json(posthoc_path, posthoc)
                del model
            row = {key: spec.get(key) for key in ('run_id', 'name', 'fold', 'seed')}
            row.update(acc_logged=summary.get('final_val_acc'))
            row.update({key: posthoc[key] for key in CSV_COLUMNS[5:]})
            rows.append(row)
            print(f'{"CACHED" if cached else "OK"} {run_id}: '
                  f'float32 {posthoc["acc_float32"] * 100:.2f}% '
                  f'flip {posthoc["acc_flip"] * 100:.2f}% '
                  f'wrong->right {posthoc["n_wrong_to_right"]}, '
                  f'right->wrong {posthoc["n_right_to_wrong"]}', flush=True)
        except Exception as error:
            failed = True
            print(f'FAILED {run_id}: {error_text(error)}', flush=True)
    try:
        write_csv(pipeline / 'posthoc.csv', rows)
    except Exception as error:
        failed = True
        print(f'FAILED posthoc.csv: {error_text(error)}', flush=True)
    return int(failed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', default=PLAN)
    parser.add_argument('--cpu', action='store_true')
    arguments = parser.parse_args()
    raise SystemExit(main(plan=arguments.plan, cpu=arguments.cpu))
