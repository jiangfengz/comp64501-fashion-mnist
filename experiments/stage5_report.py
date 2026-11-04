"""Stage 5 tables and figures from saved files only; never imports torch.

python -m experiments.stage5_report
All accuracies in stage5_results.json are percentages; differences are points.
Sample standard deviations use ddof=1. Missing inputs produce notes and partial
tables, so this can also be run while the pipeline is still running.
"""

import csv
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
import re
import struct

import numpy as np
import pandas as pd

from experiments.aggregate import markdown_table
from experiments.common import PIPELINES_DIR, REPO_ROOT, RUNS_DIR, now_iso, read_json, write_json


PLAN = 'stage5_cv'
CONFIG_NAMES = ('ghost-b8de1dae_e120', 'mbv2-e3416c4c_e200', 'shuffle-b3a5f97b_e200',
                'ghost-2f852c3d_e120', 'mbv2-d863a9c0_e120')
COLORS = dict(zip(CONFIG_NAMES, ('#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#6250d6')))
SIMPLICITY = ('mbv2-d863a9c0_e120', 'ghost-2f852c3d_e120', 'mbv2-e3416c4c_e200',
              'shuffle-b3a5f97b_e200', 'ghost-b8de1dae_e120')
CLASS_NAMES = ('T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot')
MANIFESTS = ('stage0_cv_runs.json', 'stage1_seeds_runs.json', 'stage2_report_runs.json')


def mapping(value):
    return value if isinstance(value, dict) else {}


def number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError, OverflowError):
        return None


def integer(value):
    value = number(value)
    return int(value) if value is not None and value.is_integer() else None


def acc(value):
    value = number(value)
    return value * 100 if value is not None and 0 <= value <= 1 else None


def points(value):
    value = number(value)
    return value * 100 if value is not None else None


def mean(values):
    values = [v for v in map(number, values) if v is not None]
    return float(np.mean(values)) if values else None


def stats(values):
    values = [v for v in map(number, values) if v is not None]
    return {'mean_pct': mean(values), 'std_pct': float(np.std(values, ddof=1)) if len(values) > 1 else None,
            'n': len(values)}


def diff(left, right):
    left, right = number(left), number(right)
    return left - right if left is not None and right is not None else None


def load_json(path, notes, required=True):
    try:
        value = read_json(path)
        if value is None and required:
            notes.append(f'{path}: missing or unreadable.')
        return value
    except (OSError, ValueError, UnicodeError) as error:
        notes.append(f'{path}: unreadable ({type(error).__name__}: {error}).')
        return None


def csv_rows(path, notes, required=True):
    try:
        with open(path, newline='', encoding='utf-8-sig') as handle:
            return list(csv.DictReader(handle))
    except (OSError, ValueError, UnicodeError, csv.Error) as error:
        if required or Path(path).exists():
            notes.append(f'{path}: missing or unreadable ({type(error).__name__}: {error}).')
        return []


def read_metrics(path, notes):
    rows, epochs = csv_rows(path, notes), {}
    for row in rows:
        epoch = integer(row.get('epoch'))
        if epoch is None or epoch < 1:
            notes.append(f'{path}: invalid epoch skipped.')
            continue
        if epoch in epochs:
            notes.append(f'{path}: repeated epoch {epoch}; using the last row.')
        epochs[epoch] = {'epoch': epoch, 'val_pct': acc(row.get('val_acc')),
                         'train_pct': acc(row.get('train_acc'))}
    return epochs


def read_inputs(pipeline, runs, notes):
    paths = sorted(set(MANIFESTS) | {p.name for p in pipeline.glob('stage*_runs.json')})
    specs, stages = {}, []
    for filename in paths:
        stage = re.sub(r'^stage\d+_', '', filename.removesuffix('_runs.json'))
        manifest = load_json(pipeline / filename, notes)
        known = isinstance(manifest, list)
        if manifest is not None and not known:
            notes.append(f'{filename}: expected a list of run specs.')
        ids = []
        for spec in manifest if known else []:
            if not isinstance(spec, dict) or not isinstance(spec.get('run_id'), str) or not spec['run_id']:
                notes.append(f'{filename}: invalid run spec skipped.')
                continue
            rid = spec['run_id']
            if rid not in ids:
                ids.append(rid)
            if rid in specs and specs[rid] != spec:
                notes.append(f'{rid}: conflicting manifest entries; using the first spec.')
            specs.setdefault(rid, spec)
        stages.append({'stage': stage, 'manifest': filename, 'known': known, 'run_ids': ids})

    planned_ids = set(specs)
    # Keep useful results when a manifest is lost, just as stage4_report does.
    try:
        directories = sorted(p for p in runs.iterdir() if p.is_dir()) if runs.is_dir() else []
    except OSError as error:
        notes.append(f'{runs}: cannot list run folders ({error}).')
        directories = []
    for directory in directories:
        if directory.name in specs or not (directory / 'summary.json').is_file():
            continue
        config = load_json(directory / 'config.json', notes, required=False)
        if not isinstance(config, dict):
            config = load_json(directory / 'summary.json', notes, required=False)
        if isinstance(config, dict):
            specs[directory.name] = dict(config, run_id=directory.name)
            notes.append(f'{directory.name}: recovered completed run outside available manifests; '
                         'excluded from planned counts, included in accuracy/time statistics.')

    fallback = {}
    for row in csv_rows(pipeline / 'posthoc.csv', notes, required=False):
        rid = row.get('run_id')
        if rid in fallback:
            notes.append(f'posthoc.csv: duplicate run {rid}; fallback excluded.')
            fallback[rid] = None
        else:
            fallback[rid] = row
    records = []
    for rid, spec in specs.items():
        directory = runs / rid
        summary = load_json(directory / 'summary.json', notes)
        completed = isinstance(summary, dict)
        if summary is not None and not completed:
            notes.append(f'{rid}: summary.json is not an object; excluded.')
        summary = mapping(summary)
        tags = mapping(spec.get('tags'))
        epochs = integer(tags.get('epochs', mapping(spec.get('train')).get('n_epochs')))
        if epochs is None:
            match = re.search(r'_e(\d+)$', str(spec.get('name', '')))
            epochs = int(match[1]) if match else integer(summary.get('n_epochs'))
        run = {'run_id': rid, 'name': spec.get('name') or summary.get('name') or rid.split('__')[0],
               'fold': integer(spec.get('fold')), 'seed': integer(spec.get('seed')), 'spec': spec,
               'summary': summary, 'directory': directory, 'completed': completed,
               'summary_exists': (directory / 'summary.json').is_file(), 'epochs': epochs,
               'acc_pct': acc(summary.get('final_val_acc')) if completed else None,
               'posthoc': {}, 'metrics': {}, 'attempts': None, 'planned': rid in planned_ids}
        if run['name'] not in CONFIG_NAMES:
            notes.append(f'{rid}: unknown configuration name {run["name"]!r}; absent from configuration tables.')
        if completed:
            if run['acc_pct'] is None:
                notes.append(f'{rid}: final_val_acc missing or invalid; excluded from accuracy statistics.')
            for key in ('final_val_acc_raw', 'best_val_acc', 'best_epoch', 'final_train_acc',
                        'params', 'train_time_s', 'finished_at'):
                if summary.get(key) is None:
                    notes.append(f'{rid}: {key} missing.')
            if number(summary.get('params')) is not None and number(summary['params']) > 100_000:
                notes.append(f'{rid}: parameter count exceeds 100,000.')
            run['metrics'] = read_metrics(directory / 'metrics.csv', notes)
            if epochs and len(run['metrics']) != epochs:
                notes.append(f'{rid}: metrics.csv has {len(run["metrics"])}/{epochs} planned epochs.')
            posthoc = load_json(directory / 'posthoc.json', notes, required=False)
            if isinstance(posthoc, dict):
                stale = summary.get('config_hash') is not None and posthoc.get('config_hash') != summary['config_hash']
                weights = directory / 'weights.pth'
                if weights.is_file():
                    try:
                        stat = weights.stat()
                        for key, value in (('weights_size', stat.st_size), ('weights_mtime_ns', stat.st_mtime_ns),
                                           ('weights_mtime', stat.st_mtime)):
                            if key in posthoc and posthoc[key] != value:
                                stale = True
                    except OSError as error:
                        stale = True
                        notes.append(f'{rid}: weights fingerprint unavailable ({error}).')
                if stale:
                    notes.append(f'{rid}: stale posthoc.json config_hash or weights fingerprint; excluded.')
                else:
                    run['posthoc'] = posthoc
            elif posthoc is not None:
                notes.append(f'{rid}: invalid posthoc.json; excluded.')
            if not run['posthoc'] and not (directory / 'posthoc.json').exists() and fallback.get(rid):
                candidate = fallback[rid]
                logged = acc(candidate.get('acc_logged'))
                if logged is not None and run['acc_pct'] is not None and abs(logged - run['acc_pct']) < 1e-8:
                    run['posthoc'] = candidate
                    notes.append(f'{rid}: posthoc.json missing; using posthoc.csv (weight fingerprint unavailable).')
            if not run['posthoc']:
                notes.append(f'{rid}: posthoc results missing or invalid.')
            else:
                for key in ('acc_float32', 'acc_flip'):
                    if acc(run['posthoc'].get(key)) is None:
                        notes.append(f'{rid}: posthoc {key} missing or invalid.')
        attempts = load_json(directory / 'attempts.json', notes, required=completed)
        if isinstance(attempts, list):
            run['attempts'] = attempts
        elif attempts is not None:
            notes.append(f'{rid}: attempts.json is not a list.')
        records.append(run)
    for stage in stages:
        members = [r for r in records if r['run_id'] in stage['run_ids']]
        stage.update(planned=len(members) if stage['known'] else None,
                     completed=sum(r['summary_exists'] for r in members) if stage['known'] else None,
                     readable_completed=sum(r['completed'] for r in members) if stage['known'] else None,
                     missing_run_ids=[r['run_id'] for r in members if not r['completed']])
        if stage['missing_run_ids']:
            notes.append(f'{stage["stage"]}: missing completed summaries: ' + ', '.join(stage['missing_run_ids']) + '.')
    return records, stages


def unique_cells(records, notes):
    grouped = {}
    for run in records:
        if not run['completed'] or run['acc_pct'] is None:
            continue
        if not isinstance(run['name'], str):
            notes.append(f'{run["run_id"]}: invalid configuration name; excluded from CV tables.')
            continue
        if run['spec'].get('split') != 'cv' or run['fold'] not in range(5) or run['seed'] not in range(3):
            notes.append(f'{run["run_id"]}: unexpected split/fold/seed; excluded from CV tables.')
            continue
        grouped.setdefault((run['name'], run['fold'], run['seed']), []).append(run)
    cells = {}
    for key, members in grouped.items():
        if len(members) != 1:
            notes.append(f'{key}: duplicate fold/seed results; excluded as ambiguous.')
        else:
            cells[key] = members[0]
    return cells


def stage4_reference(pipeline, notes):
    grouped = {}
    for row in csv_rows(pipeline.parent / 'stage4_recipe' / 'results.csv', notes):
        seed, value = integer(row.get('seed')), acc(row.get('final_val_acc'))
        if seed in range(3) and value is not None:
            grouped.setdefault((row.get('name'), seed), set()).add(value)
    references = {}
    for name in CONFIG_NAMES:
        ref_name = name.replace('_e120', '_e60') if name in CONFIG_NAMES[3:] else name
        values = []
        for seed in range(3):
            found = grouped.get((ref_name, seed), set())
            if len(found) == 1:
                values.append(next(iter(found)))
            elif len(found) > 1:
                notes.append(f'Stage 4 {ref_name}, seed {seed}: conflicting accuracies; excluded.')
        references[name] = {'name': ref_name, 'epochs': int(ref_name.rsplit('_e', 1)[1]), **stats(values)}
        if len(values) < 3:
            notes.append(f'{name}: stage 4 hold-out reference {ref_name} has {len(values)}/3 seeds.')
    return references


def seed0_tables(records, cells, references, notes):
    rows = []
    for name in CONFIG_NAMES:
        planned = [r for r in records if r['name'] == name]
        members = [cells[(name, f, 0)] for f in range(5) if (name, f, 0) in cells]
        tags = mapping(planned[0]['spec'].get('tags')) if planned else {}
        per_fold = [cells[(name, f, 0)]['acc_pct'] if (name, f, 0) in cells else None for f in range(5)]
        raw = stats(acc(r['summary'].get('final_val_acc_raw')) for r in members)
        plain = stats(acc(r['posthoc'].get('acc_float32')) for r in members)
        flip = stats(acc(r['posthoc'].get('acc_flip')) for r in members)
        epochs = planned[0]['epochs'] if planned else int(name.rsplit('_e', 1)[1])
        times = [number(r['summary'].get('train_time_s')) for r in members]
        times = [t / 60 for t in times if t is not None and t >= 0]
        reference = references[name]
        row = {'name': name, 'source': tags.get('source'), 'description': tags.get('desc'),
               'params': mean(r['summary'].get('params') for r in members), 'epochs': epochs,
               **stats(per_fold), 'per_fold_pct': per_fold, 'complete_5_folds': len(members) == 5,
               'mean_raw_pct': raw['mean_pct'], 'n_raw': raw['n'],
               'mean_float32_pct': plain['mean_pct'], 'n_float32': plain['n'],
               'mean_flip_pct': flip['mean_pct'], 'n_flip': flip['n'],
               'holdout': reference, 'cv_minus_holdout_pp': diff(mean(per_fold), reference['mean_pct']),
               'minutes_per_run': mean(times), 'n_timed': len(times)}
        if len(members) < 5:
            notes.append(f'{name}: seed-0 CV has {len(members)}/5 folds; mean is provisional.')
        if row['source'] is None or row['description'] is None:
            notes.append(f'{name}: source or description missing from manifests.')
        params = {number(r['summary'].get('params')) for r in members} - {None}
        if len(params) > 1:
            notes.append(f'{name}: inconsistent parameter counts across folds: {sorted(params)}; displaying their mean.')
        rows.append(row)
    return sorted(rows, key=lambda r: (r['mean_pct'] is None, -(r['mean_pct'] or 0), CONFIG_NAMES.index(r['name'])))


def top_two_tables(cells, selection, final, notes):
    top2 = selection.get('top2')
    if not isinstance(top2, list) or len(top2) != 2 or len(set(map(str, top2))) != 2:
        comparison = mapping(final.get('comparison'))
        top2 = [mapping(comparison.get(k)).get('name') for k in ('first', 'second')]
        notes.append('selection.json: top two unavailable; trying saved final comparison.')
    if len(top2) != 2 or any(not isinstance(n, str) or n not in CONFIG_NAMES for n in top2):
        notes.append('Top-two comparison unavailable: no valid saved top-two names.')
        return {'rows': [], 'per_fold_diffs_pp': [None] * 5, 'winner': None, 'tie': None,
                'gap_pp': None, 'paired_std_pp': None, 'complete': False, 'n_pairs': 0}
    rows = []
    for name in top2:
        members = {(f, s): cells[(name, f, s)] for f in range(5) for s in range(3) if (name, f, s) in cells}
        by_fold = [mean(members[(f, s)]['acc_pct'] for s in range(3) if (f, s) in members) for f in range(5)]
        by_seed = [mean(members[(f, s)]['acc_pct'] for f in range(5) if (f, s) in members) for s in range(3)]
        rows.append({'name': name, 'mean_pct': mean(by_fold), 'std_folds_pct': stats(by_fold)['std_pct'],
                     'std_seeds_pct': stats(by_seed)['std_pct'], 'per_fold_pct': by_fold, 'per_seed_pct': by_seed,
                     'n': len(members), 'fold_n': [sum((f, s) in members for s in range(3)) for f in range(5)],
                     'seed_n': [sum((f, s) in members for f in range(5)) for s in range(3)]})
        if len(members) < 15:
            notes.append(f'{name}: top-two comparison has {len(members)}/15 runs; provisional.')
    rows.sort(key=lambda r: (r['mean_pct'] is None, -(r['mean_pct'] or 0), SIMPLICITY.index(r['name'])))
    first, second = (r['name'] for r in rows)
    paired, fold_n = [], []
    for f in range(5):
        differences = [cells[(first, f, s)]['acc_pct'] - cells[(second, f, s)]['acc_pct']
                       for s in range(3) if (first, f, s) in cells and (second, f, s) in cells]
        paired.append(mean(differences))
        fold_n.append(len(differences))
    complete = all(row['n'] == 15 for row in rows)
    gap, paired_std = mean(paired), stats(paired)['std_pct']
    tie, winner = None, None
    if complete and gap is not None and paired_std is not None:
        tie = gap < paired_std
        winner = min((first, second), key=SIMPLICITY.index) if tie else first
    saved = mapping(final.get('comparison'))
    if complete and 'tie' in saved and (saved['tie'] != tie or final.get('name') != winner):
        notes.append('Saved final decision differs from current complete summaries; Result uses final_config.json.')
    return {'rows': rows, 'first': first, 'second': second, 'per_fold_diffs_pp': paired,
            'fold_pair_n': fold_n, 'n_pairs': sum(fold_n), 'gap_pp': gap, 'paired_std_pp': paired_std,
            'tie': tie, 'winner': winner, 'complete': complete,
            'saved_winner': final.get('name'), 'saved_tie': saved.get('tie')}


def paired_tables(cells, notes):
    ema_rows, flip_rows, precision_rows = [], [], []
    all_flip = []
    for name in CONFIG_NAMES:
        runs = [r for (n, _, _), r in cells.items() if n == name]
        ema, flip, precision = [], [], []
        for run in runs:
            raw = acc(run['summary'].get('final_val_acc_raw'))
            if raw is not None:
                ema.append(run['acc_pct'] - raw)
            plain = acc(run['posthoc'].get('acc_float32'))
            augmented = acc(run['posthoc'].get('acc_flip'))
            if plain is not None:
                precision.append(plain - run['acc_pct'])
            if plain is not None and augmented is not None:
                changed = {key: integer(run['posthoc'].get(key)) for key in ('n_wrong_to_right', 'n_right_to_wrong')}
                if any(value is None or value < 0 for value in changed.values()):
                    notes.append(f'{run["run_id"]}: flip transition counts missing or invalid.')
                    changed = {key: None for key in changed}
                flip.append({'run_id': run['run_id'], 'fold': run['fold'], 'seed': run['seed'],
                             'gain_pp': augmented - plain, **changed})
        es = stats(ema)
        ema_rows.append({'name': name, 'n_pairs': es['n'], 'mean_gain_pp': es['mean_pct'], 'std_gain_pp': es['std_pct']})
        flip_rows.append(flip_row(name, flip))
        all_flip.extend(flip)
        precision_rows.append({'name': name, 'n': len(precision), 'mean_difference_pp': mean(precision),
                               'mean_absolute_difference_pp': mean(abs(v) for v in precision)})
    return ema_rows, flip_rows + [flip_row('Overall', all_flip)], precision_rows


def flip_row(name, runs):
    gains = stats(r['gain_pp'] for r in runs)
    counts_known = [r for r in runs if r['n_wrong_to_right'] is not None and r['n_right_to_wrong'] is not None]
    return {'name': name, 'n': len(runs), 'mean_gain_pp': gains['mean_pct'], 'std_gain_pp': gains['std_pct'],
            'fraction_improved': mean(r['gain_pp'] > 0 for r in runs),
            'n_wrong_to_right': sum(r['n_wrong_to_right'] for r in counts_known) if counts_known else None,
            'n_right_to_wrong': sum(r['n_right_to_wrong'] for r in counts_known) if counts_known else None,
            'n_transition_runs': len(counts_known), 'runs': runs}


def length_tables(cells, notes):
    rows, curves = [], []
    for name in CONFIG_NAMES:
        runs = [r for (n, _, _), r in cells.items() if n == name]
        checkpoints, counts = {}, {}
        for fraction in (50, 75, 90, 100):
            values = []
            for run in runs:
                epochs = run['epochs']
                target = max(1, math.ceil(epochs * fraction / 100)) if epochs else None
                value = run['metrics'].get(target, {}).get('val_pct')
                if value is not None:
                    values.append(value)
                else:
                    notes.append(f'{run["run_id"]}: validation accuracy at {fraction}% of epochs missing.')
            checkpoints[str(fraction)], counts[str(fraction)] = mean(values), len(values)
        train_pairs = [(acc(r['summary'].get('final_train_acc')), r['acc_pct']) for r in runs]
        rows.append({'name': name, 'n': len(runs), 'mean_final_pct': mean(r['acc_pct'] for r in runs),
                     'mean_best_pct': mean(acc(r['summary'].get('best_val_acc')) for r in runs),
                     'mean_best_epoch': mean(r['summary'].get('best_epoch') for r in runs),
                     'checkpoint_pct': checkpoints, 'checkpoint_n': counts,
                     'mean_final_train_pct': mean(p[0] for p in train_pairs),
                     'train_val_gap_pp': mean(diff(*p) for p in train_pairs),
                     'n_train_pairs': sum(p[0] is not None for p in train_pairs)})
        curve_runs = [r for r in runs if r['seed'] == 0]
        points = []
        for epoch in sorted({e for r in curve_runs for e in r['metrics']}):
            val = [r['metrics'][epoch]['val_pct'] for r in curve_runs if epoch in r['metrics']
                   and r['metrics'][epoch]['val_pct'] is not None]
            train = [r['metrics'][epoch]['train_pct'] for r in curve_runs if epoch in r['metrics']]
            points.append({'epoch': epoch, 'val_mean_pct': mean(val), 'val_min_pct': min(val) if val else None,
                           'val_max_pct': max(val) if val else None, 'train_mean_pct': mean(train), 'n': len(val)})
        curves.append({'name': name, 'points': points})
    return rows, curves


def load_train_labels():
    """Read just the training idx1 labels, without torchvision or any downloads."""
    path = Path(REPO_ROOT) / 'data' / 'FashionMNIST' / 'raw' / 'train-labels-idx1-ubyte'
    with path.open('rb') as handle:
        header = handle.read(8)
        if len(header) != 8:
            raise ValueError('incomplete training-label header')
        magic, count = struct.unpack('>II', header)
        labels = np.frombuffer(handle.read(), dtype=np.uint8).astype(np.int64)
    if magic != 2049 or count != 60_000 or labels.shape != (count,) or np.any(labels >= 10):
        raise ValueError('expected 60,000 training labels in 0..9')
    return labels


def get_val_indices(fold, labels):
    from experiments.splits import get_indices

    return get_indices('cv', fold, labels=labels)[1]


def recall_tables(cells, final, notes):
    matrices, rows = {}, []
    try:
        labels = load_train_labels()
        indices = {f: get_val_indices(f, labels) for f in range(5)}
    except Exception as error:
        notes.append(f'Per-class recall unavailable: training labels or splits missing/invalid '
                     f'({type(error).__name__}: {error}).')
        return [], None, []
    for name in CONFIG_NAMES:
        matrix, folds = np.zeros((10, 10), dtype=np.int64), []
        for fold in range(5):
            run = cells.get((name, fold, 0))
            if run is None:
                notes.append(f'{name}: recall fold {fold} missing completed seed-0 run.')
                continue
            try:
                idx = np.asarray(indices[fold])
                if (idx.ndim != 1 or not len(idx) or not np.issubdtype(idx.dtype, np.integer)
                        or np.any(idx < 0) or np.any(idx >= len(labels)) or len(np.unique(idx)) != len(idx)):
                    raise ValueError('invalid validation indices')
                predictions = np.load(run['directory'] / 'val_predictions.npy', allow_pickle=False)
                if (predictions.shape != idx.shape or not np.issubdtype(predictions.dtype, np.integer)
                        or np.any(predictions < 0) or np.any(predictions >= 10)):
                    raise ValueError('prediction length/dtype/range does not match the fold')
                truth = labels[idx]
                matrix += np.bincount(truth * 10 + predictions.astype(np.int64), minlength=100).reshape(10, 10)
                folds.append(fold)
            except Exception as error:
                notes.append(f'{run["run_id"]}: val_predictions.npy recall unavailable '
                             f'({type(error).__name__}: {error}).')
        support = matrix.sum(axis=1)
        recall = [float(matrix[c, c] / support[c] * 100) if support[c] else None for c in range(10)]
        rows.append({'name': name, 'n_folds': len(folds), 'folds': folds, 'n_images': int(support.sum()),
                     'class_support': support.tolist(), 'recall_pct': recall})
        if folds:
            matrices[name] = matrix
    name = final.get('name')
    matrix = matrices.get(name) if isinstance(name, str) else None
    confusion, largest = None, []
    if matrix is not None:
        support = matrix.sum(axis=1)
        recall = np.divide(matrix * 100., support[:, None], out=np.zeros((10, 10)), where=support[:, None] != 0)
        confusion = {'name': final['name'], 'counts': matrix.tolist(), 'recall_pct': recall.tolist(),
                     'class_support': support.tolist(), 'n_images': int(matrix.sum())}
        # Largest means largest error counts; shares are fractions of each true class.
        errors = [(int(matrix[t, p]), t, p) for t in range(10) for p in range(10) if t != p and matrix[t, p]]
        for count, t, p in sorted(errors, key=lambda item: (-item[0], item[1], item[2]))[:5]:
            largest.append({'true': CLASS_NAMES[t], 'predicted': CLASS_NAMES[p], 'count': count,
                            'share_true_class_pct': float(count / support[t] * 100)})
    else:
        notes.append('Final-configuration confusions unavailable: final choice or seed-0 predictions missing.')
    return rows, confusion, largest


def parse_time(value):
    try:
        value = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        return None


def time_table(records, stages, notes):
    completed = [r for r in records if r['completed']]
    durations, finishes, starts, retries = [], [], [], []
    estimated = False
    for run in records:
        attempts = run['attempts']
        if attempts is not None and len(attempts) > 1:
            retries.append({'run_id': run['run_id'], 'attempts': len(attempts), 'retries': len(attempts) - 1,
                            'outcomes': [mapping(a).get('outcome') for a in attempts]})
        for attempt in attempts or []:
            start = parse_time(mapping(attempt).get('started_at'))
            if start is not None:
                starts.append(start)
        if not run['completed']:
            continue
        duration = number(run['summary'].get('train_time_s'))
        finish = parse_time(run['summary'].get('finished_at'))
        start = parse_time(run['summary'].get('started_at'))
        if duration is not None and duration >= 0:
            durations.append(duration)
        if finish is not None:
            finishes.append(finish)
        else:
            notes.append(f'{run["run_id"]}: finished_at missing or invalid.')
        if start is not None:
            starts.append(start)
        elif finish is not None and duration is not None and duration >= 0:
            try:
                starts.append(finish - timedelta(seconds=duration))
                estimated = True
            except OverflowError:
                notes.append(f'{run["run_id"]}: train_time_s is too large to estimate a start.')
    first, last, start = min(finishes, default=None), max(finishes, default=None), min(starts, default=None)
    if estimated:
        notes.append('Wall-clock start includes estimates from finished_at minus train_time_s where explicit starts '
                     'are unavailable; retry/launch overhead may be absent.')
    if len(durations) < len(completed):
        notes.append(f'Training time available for {len(durations)}/{len(completed)} readable completed runs.')
    return {'stages': stages, 'planned_runs': sum(r['planned'] for r in records),
            'completed_runs': sum(r['summary_exists'] and r['planned'] for r in records),
            'recovered_completed_runs': sum(r['completed'] and not r['planned'] for r in records),
            'readable_completed_runs': len(completed), 'retried_runs': retries, 'n_retried_runs': len(retries),
            'total_gpu_hours': sum(durations) / 3600 if durations else None, 'n_timed_runs': len(durations),
            'first_finished_at': first.isoformat() if first else None,
            'last_finished_at': last.isoformat() if last else None,
            'started_at': start.isoformat() if start else None,
            'wall_clock_hours': max(0., (last - start).total_seconds() / 3600) if start and last else None,
            'wall_clock_start_estimated': estimated}


def result_table(final, cells, notes):
    cv, ema = mapping(final.get('cv')), mapping(final.get('ema'))
    name = final.get('name')
    if name is not None and (not isinstance(name, str) or name not in CONFIG_NAMES):
        notes.append('final_config.json: invalid/unknown configuration name; final choice unavailable.')
        name = None
    if not final:
        notes.append('final_config.json missing or invalid: no final choice is claimed.')
    keep = ema.get('keep') if isinstance(ema.get('keep'), bool) else None
    weights = cv.get('weights')
    if keep is None and weights in ('EMA', 'raw'):
        keep = weights == 'EMA'
    if keep is None and final:
        notes.append('final_config.json: EMA decision missing or invalid.')
    by_fold, counts = [], []
    for f in range(5):
        values = [acc(cells[(name, f, s)]['posthoc'].get('acc_flip')) for s in range(3) if (name, f, s) in cells]
        values = [v for v in values if v is not None]
        by_fold.append(mean(values))
        counts.append(len(values))
    saved_flip = {**stats(by_fold), 'per_fold_pct': by_fold, 'fold_n': counts, 'n_runs': sum(counts),
                  'weights': 'saved EMA', 'complete_15_runs': counts == [3] * 5}
    if name and sum(counts) < 15:
        notes.append(f'{name}: final saved-weights flip evaluation has {sum(counts)}/15 runs; provisional.')
    if keep is False:
        notes.append('Final decision drops EMA, but weights.pth/posthoc results are EMA weights. '
                     'Raw-weight float32/flip CV is unavailable from these saved weights.')
    fold_values = cv.get('per_fold')
    fold_values = [acc(v) for v in fold_values] if isinstance(fold_values, list) else []
    if final and (acc(cv.get('mean')) is None or len(fold_values) != 5 or any(v is None for v in fold_values)):
        notes.append('final_config.json: final CV aggregate or five per-fold accuracies missing/invalid.')
    if final:
        for key in ('params', 'epochs', 'reason', 'desc'):
            if final.get(key) is None:
                notes.append(f'final_config.json: {key} missing.')
        for key in ('std_folds', 'n_runs', 'weights'):
            if cv.get(key) is None:
                notes.append(f'final_config.json: cv.{key} missing.')
        for key in ('mean_gain', 'std', 'n_pairs'):
            if ema.get(key) is None:
                notes.append(f'final_config.json: ema.{key} missing.')
    return {'name': name, 'params': number(final.get('params')), 'epochs': integer(final.get('epochs')),
            'reason': final.get('reason'), 'description': final.get('desc'),
            'model': mapping(final.get('model')), 'recipe': mapping(final.get('recipe')),
            'cv': {'mean_pct': acc(cv.get('mean')), 'std_folds_pct': acc(cv.get('std_folds')),
                   'per_fold_pct': fold_values, 'n_runs': integer(cv.get('n_runs')), 'weights': weights},
            'ema': {'keep': keep, 'mean_gain_pp': points(ema.get('mean_gain')),
                    'std_gain_pp': acc(ema.get('std')), 'n_pairs': integer(ema.get('n_pairs'))},
            'flip_cv': saved_flip if keep is True else None, 'saved_weights_flip_cv': saved_flip}


def decorate(ax, xlabel, ylabel=None):
    ax.set_xlabel(xlabel, color='#222222')
    if ylabel:
        ax.set_ylabel(ylabel, color='#222222')
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e6e6e6', linewidth=0.7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(colors='#222222')


def configuration_legend(ax, rows):
    from matplotlib.lines import Line2D

    names = [r['name'] for r in rows]
    if len(names) >= 2:
        ax.legend(handles=[Line2D([], [], marker='o', linestyle='None', markersize=8,
                                 markeredgecolor='white', markeredgewidth=0.6,
                                 color=COLORS.get(n, '#777777'), label=n) for n in names],
                  loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8)


def plot_cv(plt, tables):
    rows = [r for r in tables['configurations'] if r['n']]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for y, row in enumerate(rows):
        values = [v for v in row['per_fold_pct'] if v is not None]
        ax.scatter(values, [y] * len(values), s=64, color=COLORS[row['name']], edgecolors='white', linewidths=0.6)
        ax.plot(row['mean_pct'], y, marker='|', markersize=21, markeredgewidth=3, color='#222222')
    ax.set_yticks(range(len(rows)), [r['name'] for r in rows])
    ax.invert_yaxis()
    ax.margins(y=0.2)
    decorate(ax, 'Validation accuracy (%)')
    configuration_legend(ax, rows)
    return fig


def plot_paired(plt, tables):
    paired = tables['top_two']
    points = [(f, v) for f, v in enumerate(paired['per_fold_diffs_pp']) if v is not None]
    if not points:
        return None
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axvline(0, color='#999999', linewidth=1, linestyle='--')
    ax.scatter([v for _, v in points], [f for f, _ in points], s=70, edgecolors='white', linewidths=0.6,
               color=COLORS.get(paired.get('first'), '#2a78d6'), label='Fold difference')
    ax.plot(paired['gap_pp'], 5, '|', markersize=25, markeredgewidth=3, color='#222222', label='Mean difference')
    ax.set_yticks(range(6), [f'Fold {f}' for f in range(5)] + ['Mean'])
    ax.set_ylim(5.8, -0.8)
    decorate(ax, 'Validation accuracy difference (percentage points)')
    ax.set_title(f'{paired["first"]} minus\n{paired["second"]}', color='#222222', fontsize=11)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.21), ncol=2)
    return fig


def plot_curves(plt, tables):
    rows = [r for r in tables['curves'] if r['points']]
    if not rows:
        return None
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharey=True, squeeze=False)
    for ax, row in zip(axes.flat, rows):
        points = row['points']
        epoch = [p['epoch'] for p in points]
        def values(key):
            return [p[key] if p[key] is not None else np.nan for p in points]
        ax.fill_between(epoch, values('val_min_pct'), values('val_max_pct'), color=COLORS[row['name']], alpha=0.17)
        ax.plot(epoch, values('val_mean_pct'), color=COLORS[row['name']], linewidth=2, label='Validation mean (folds)')
        ax.plot(epoch, values('train_mean_pct'), color='#999999', linewidth=1, label='Augmented training mean')
        ax.set_ylim(90, 100)
        ax.set_title(row['name'], color='#222222', fontsize=10)
        decorate(ax, 'Epoch', 'Accuracy (%)')
        ax.legend(loc='lower right', fontsize=8)
    for ax in list(axes.flat)[len(rows):]:
        ax.set_visible(False)
    return fig


def plot_flip(plt, tables):
    rows = [r for r in tables['flip'] if r['name'] != 'Overall' and r['n']]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.axvline(0, color='#999999', linewidth=1, linestyle='--')
    for y, row in enumerate(rows):
        # A small deterministic vertical offset makes overlapping run dots visible.
        gains = [r['gain_pp'] for r in row['runs']]
        offsets = np.linspace(-0.13, 0.13, len(gains)) if len(gains) > 1 else [0]
        ax.scatter(gains, y + np.asarray(offsets), color=COLORS[row['name']], s=64,
                   edgecolors='white', linewidths=0.6)
    ax.set_yticks(range(len(rows)), [r['name'] for r in rows])
    ax.invert_yaxis()
    ax.margins(y=0.2)
    decorate(ax, 'Flip averaging gain (percentage points)')
    configuration_legend(ax, rows)
    return fig


def plot_confusion(plt, tables):
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    confusion = tables['confusion']
    if confusion is None:
        return None
    values = np.asarray(confusion['recall_pct'], dtype=float)
    off_diagonal = np.ma.array(values, mask=np.eye(10, dtype=bool))
    cmap = LinearSegmentedColormap.from_list('fashion_errors', ['#ffffff', '#2a78d6'])
    cmap.set_bad('#ffffff')
    norm = Normalize(vmin=0, vmax=max(float(off_diagonal.max()), 0.01))
    fig, ax = plt.subplots(figsize=(11, 9))
    shown = ax.imshow(off_diagonal, cmap=cmap, norm=norm)
    for t in range(10):
        for p in range(10):
            rgba = (1, 1, 1, 1) if t == p else cmap(norm(values[t, p]))
            luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            text = f'{values[t, p]:.2f}' if confusion['class_support'][t] else 'N/A'
            ax.text(p, t, text, ha='center', va='center', fontsize=8,
                    color='#ffffff' if luminance < 0.5 else '#222222')
    ax.set_xticks(range(10), CLASS_NAMES, rotation=40, ha='right')
    ax.set_yticks(range(10), CLASS_NAMES)
    ax.set_xlabel('Predicted class', color='#222222')
    ax.set_ylabel('True class', color='#222222')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.colorbar(shown, ax=ax, label='Share of true class (%); diagonal excluded')
    return fig


def write_figures(pipeline, tables, notes):
    plots = (('fig_cv_folds.png', plot_cv), ('fig_paired.png', plot_paired),
             ('fig_curves.png', plot_curves), ('fig_flip.png', plot_flip), ('fig_confusion.png', plot_confusion))
    written = []
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as error:
        notes.append(f'Figures unavailable ({type(error).__name__}: {error}).')
        return written
    for filename, plot in plots:
        fig = None
        previous = set(plt.get_fignums())
        try:
            fig = plot(plt, tables)
            if fig is None:
                notes.append(f'{filename}: skipped because usable inputs are not available yet.')
                continue
            fig.tight_layout()
            fig.savefig(pipeline / filename, dpi=150, bbox_inches='tight')
            written.append(filename)
        except Exception as error:
            notes.append(f'{filename}: could not be generated ({type(error).__name__}: {error}).')
        finally:
            if fig is not None:
                plt.close(fig)
            for n in set(plt.get_fignums()) - previous:
                plt.close(n)
    return written


def formatted(value, digits=2):
    value = number(value)
    return f'{value:.{digits}f}' if value is not None else 'N/A'


def vector(values):
    return ', '.join(formatted(v) for v in values)


def table(rows, columns):
    if not rows:
        return 'Not available yet.'
    display = []
    for row in rows:
        cells = {}
        for key, label, digits in columns:
            value = row.get(key)
            if digits is not None:
                value = formatted(value, digits)
            elif value is None:
                value = 'N/A'
            cells[label] = str(value).replace('|', '&#124;').replace('\n', ' ')
        display.append(cells)
    return markdown_table(pd.DataFrame(display), floatfmt='{:.2f}').replace('\\n', '\n')


def write_report(pipeline, tables):
    result, paired, timing = tables['result'], tables['top_two'], tables['time']
    lines = ['# Stage 5: five-fold cross-validation', '', f'Generated: {tables["generated_at"]}.', '',
             'Accuracies are percentages with two decimals; differences are percentage points. '
             'All standard deviations are sample standard deviations (ddof=1); fewer than two values gives N/A. '
             'Partial means are provisional and show their available counts. '
             'Numeric records: [stage5_results.json](stage5_results.json).', '']

    def section(title, explanation):
        lines.extend([f'## {title}', '', explanation, ''])

    def figure(filename):
        if filename in tables['figures']:
            lines.extend([f'![{filename[:-4].replace("_", " ")}]({filename})', ''])
        else:
            lines.extend([f'Figure `{filename}` not available yet.', ''])

    def show(rows, columns):
        lines.extend([table(rows, columns), ''])

    section('Result', 'The final choice and its CV accuracy come from final_config.json, including its EMA decision. '
            'The flip result averages seeds within each fold before computing the mean and standard deviation over folds.')
    cv, ema = result['cv'], result['ema']
    lines.extend([f'Configuration: **{result["name"] or "not chosen yet"}**; parameters: '
                  f'{formatted(result["params"], 0)}; epochs: {formatted(result["epochs"], 0)}. '
                  f'CV: **{formatted(cv["mean_pct"])} +/- {formatted(cv["std_folds_pct"])}%** '
                  f'({cv["weights"] or "weight choice unavailable"}; {cv["n_runs"] or 0} runs).', '',
                  f'Reason: {result["reason"] or "not available yet"}. '
                  f'EMA: {"kept" if ema["keep"] is True else "dropped" if ema["keep"] is False else "undecided"}; '
                  f'exact-pair gain {formatted(ema["mean_gain_pp"])} +/- {formatted(ema["std_gain_pp"])} points '
                  f'over {ema["n_pairs"] or 0} pairs.', '',
                  f'Recipe: {result["description"] or "not available yet"}.', ''])
    flip = result['saved_weights_flip_cv']
    prefix = 'CV with flip averaging' if result['flip_cv'] is not None else 'Saved EMA weights with flip averaging (final-weight CV unavailable)'
    lines.extend([f'{prefix}: {formatted(flip["mean_pct"])} +/- {formatted(flip["std_pct"])}% '
                  f'over {flip["n_runs"]}/15 runs; per-fold counts {flip["fold_n"]}.', ''])

    section('Five configurations, 5 folds, seed 0', 'The table ranks available seed-0 means, best first; an incomplete '
            'five-fold mean cannot enter the plan\'s selection. Stage-4 references use three hold-out seeds at the listed '
            'length: the two extra recipes use 60 epochs, whereas their CV runs use 120 epochs.')
    configurations = []
    for row in tables['configurations']:
        configurations.append(dict(row, accuracy=f'{formatted(row["mean_pct"])} +/- {formatted(row["std_pct"])}',
                                   folds=vector(row['per_fold_pct']),
                                   reference=f'{formatted(row["holdout"]["mean_pct"])} '
                                   f'(e{row["holdout"]["epochs"]}, n={row["holdout"]["n"]})',
                                   posthoc_n=f'{row["n_raw"]}/{row["n_float32"]}/{row["n_flip"]}'))
    show(configurations, [('name', 'Configuration', None), ('source', 'Source', None), ('description', 'Description', None),
         ('params', 'Params', 0), ('epochs', 'Epochs', 0), ('n', 'Folds', 0), ('accuracy', 'CV mean +/- std (%)', None),
         ('folds', 'Folds 0-4 (%)', None), ('mean_raw_pct', 'Raw mean (%)', 2), ('mean_float32_pct', 'Float32 mean (%)', 2),
         ('mean_flip_pct', 'Flip mean (%)', 2), ('posthoc_n', 'n raw / float32 / flip', None),
         ('reference', 'Stage-4 hold-out (%)', None), ('cv_minus_holdout_pp', 'CV minus hold-out (points)', 2),
         ('minutes_per_run', 'Minutes / run', 2)])
    figure('fig_cv_folds.png')
    lines.extend(['Dots are folds; the dark thick tick is the mean.', ''])

    section('Top two, 5 folds x 3 seeds', 'Fold means average seeds 0, 1 and 2; seed means average five folds. '
            'Differences pair the same fold and seed, then average within each fold; a tie requires a gap strictly '
            'smaller than the sample standard deviation of these five differences and goes to the simpler recipe.')
    show([dict(r, folds=vector(r['per_fold_pct']), seeds=vector(r['per_seed_pct']),
               fold_counts=str(r['fold_n']), seed_counts=str(r['seed_n'])) for r in paired['rows']],
         [('name', 'Configuration', None), ('n', 'Runs / 15', 0), ('mean_pct', 'Mean (%)', 2),
          ('std_folds_pct', 'Std over fold means (%)', 2), ('std_seeds_pct', 'Std over seed means (%)', 2),
          ('folds', 'Fold means 0-4 (%)', None), ('seeds', 'Seed means 0-2 (%)', None),
          ('fold_counts', 'Runs per fold', None), ('seed_counts', 'Runs per seed', None)])
    lines.extend([f'Paired differences ({paired.get("first", "N/A")} minus {paired.get("second", "N/A")}), '
                  f'folds 0-4: {vector(paired["per_fold_diffs_pp"])} points. '
                  f'Gap: {formatted(paired["gap_pp"])} points; paired std: {formatted(paired["paired_std_pp"])} points; '
                  f'{paired["n_pairs"]}/15 exact pairs. Tie: {paired["tie"] if paired["tie"] is not None else "undecided"}; '
                  f'winner: {paired["winner"] or "undecided (incomplete inputs)"}.', ''])
    figure('fig_paired.png')

    section('EMA against raw weights', 'Each difference uses the final EMA and raw validation accuracies from the '
            'same completed run, across all available folds and seeds. Missing raw accuracies do not count as pairs; '
            'the winner keeps EMA only when its mean gain strictly exceeds the standard deviation of its pairs.')
    show(tables['ema'], [('name', 'Configuration', None), ('n_pairs', 'Exact pairs', 0),
                        ('mean_gain_pp', 'EMA minus raw mean (points)', 2), ('std_gain_pp', 'Paired std (points)', 2)])

    section('Flip averaging', 'Every gain pairs averaged image/flip logits with the plain float32 prediction of the '
            'same saved weights, over all available folds and seeds. Overall values give each run equal weight; '
            'transition counts count image evaluations across runs, so repeated seeds repeat images.')
    show([dict(r, improved_pct=None if r['fraction_improved'] is None else r['fraction_improved'] * 100) for r in tables['flip']],
         [('name', 'Configuration', None), ('n', 'Pairs', 0), ('mean_gain_pp', 'Mean gain (points)', 2),
          ('std_gain_pp', 'Gain std (points)', 2), ('improved_pct', 'Runs improved (%)', 2),
          ('n_wrong_to_right', 'Wrong to right (images)', 0), ('n_right_to_wrong', 'Right to wrong (images)', 0),
          ('n_transition_runs', 'Runs with transition counts', 0)])
    lines.extend(['The decision remains open: flip averaging would go in Net.forward in eval mode, adds no '
                  'parameters, and the coursework document says to ask the TA first.', ''])
    figure('fig_flip.png')

    section('float32 against bf16', 'The signed difference is plain float32 accuracy minus the logged final accuracy '
            '(bf16 autocast in this plan), paired within the same run. The absolute difference measures the magnitude '
            'of numerical changes without cancellation.')
    show(tables['precision'], [('name', 'Configuration', None), ('n', 'Pairs', 0),
         ('mean_difference_pp', 'Float32 minus logged mean (points)', 2),
         ('mean_absolute_difference_pp', 'Mean absolute difference (points)', 2)])

    section('Training length', 'These summaries over all available folds and seeds check that the end of the curve is flat; the length itself '
            'came from stage 4\'s comparison, since stopping a scheduled run early is a different schedule. '
            'Checkpoints use the exact epoch ceil(fraction x planned epochs); train accuracy uses augmented images, '
            'and the train-validation gap averages exact run pairs.')
    show([dict(r, **{f'epoch_{k}': v for k, v in r['checkpoint_pct'].items()},
               counts=str(r['checkpoint_n'])) for r in tables['training_length']],
         [('name', 'Configuration', None), ('n', 'Runs', 0), ('mean_final_pct', 'Final val (%)', 2),
          ('mean_best_pct', 'Best-epoch val (%)', 2), ('mean_best_epoch', 'Mean best epoch', 2),
          ('epoch_50', 'Val at 50% (%)', 2), ('epoch_75', 'Val at 75% (%)', 2),
          ('epoch_90', 'Val at 90% (%)', 2), ('epoch_100', 'Val at 100% (%)', 2),
          ('counts', 'n at checkpoints', None), ('mean_final_train_pct', 'Final train (%)', 2),
          ('train_val_gap_pp', 'Train minus val (points)', 2)])
    figure('fig_curves.png')
    lines.extend(['Curves use seed 0 only. Validation lines show fold means with min-max bands; thin grey lines show augmented training '
                  'means. The shared accuracy axis is zoomed to 90-100%.', ''])

    section('Per-class recall', 'Predictions are pooled over disjoint seed-0 validation folds for each configuration, '
            'with labels read only from the training idx1 file. Confusions use the saved validation predictions '
            '(EMA and the run\'s original evaluation precision), and the five largest errors are ranked by count.')
    show([dict(r, **{f'class_{i}': v for i, v in enumerate(r['recall_pct'])}) for r in tables['per_class_recall']],
         [('name', 'Configuration', None), ('n_folds', 'Folds', 0), ('n_images', 'Pooled images', 0)] +
         [(f'class_{i}', label + ' (%)', 2) for i, label in enumerate(CLASS_NAMES)])
    show(tables['largest_confusions'], [('true', 'True class', None), ('predicted', 'Predicted class', None),
         ('count', 'Count', 0), ('share_true_class_pct', 'Share of true class (%)', 2)])
    figure('fig_confusion.png')
    lines.extend(['Cells are shares of the true class (row-normalised %). The diagonal is excluded from the colour '
                  'scale and shown on white so off-diagonal errors remain visible.', ''])

    section('Time and completeness', 'Completion counts summary.json files; readable counts exclude invalid summaries. '
            'Total GPU-hours sums saved train_time_s once per unique readable run, including concurrent and recovered runs, '
            'and excludes time spent in earlier failed attempts when no duration was saved.')
    show(timing['stages'], [('stage', 'Stage', None), ('planned', 'Planned', 0), ('completed', 'Completed', 0),
                           ('readable_completed', 'Readable completed', 0)])
    lines.extend([f'Total GPU-hours: {formatted(timing["total_gpu_hours"])} '
                  f'({timing["n_timed_runs"]}/{timing["readable_completed_runs"]} readable runs timed). '
                  f'First finished_at: {timing["first_finished_at"] or "N/A"}; '
                  f'last finished_at: {timing["last_finished_at"] or "N/A"}. '
                  f'Wall-clock hours: {formatted(timing["wall_clock_hours"])} '
                  f'(start {timing["started_at"] or "N/A"}; '
                  f'{"includes estimated starts" if timing["wall_clock_start_estimated"] else "recorded starts"}). '
                  f'Retried runs: {timing["n_retried_runs"]}.', ''])
    if timing['retried_runs']:
        show(timing['retried_runs'], [('run_id', 'Run', None), ('attempts', 'Attempts', 0),
                                    ('retries', 'Retries', 0), ('outcomes', 'Outcomes', None)])

    section('Notes', 'Missing, invalid, provisional or unusual inputs are listed below. Figure links refer only '
            'to files successfully generated by this invocation.')
    lines.extend([f'- {note}' for note in tables['notes']] or ['No missing or unusual inputs.'])
    (pipeline / 'stage5_results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def clean_numbers(value):
    if isinstance(value, dict):
        return {key: clean_numbers(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_numbers(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not math.isfinite(value) else value


def main(pipeline_dir=None, runs_dir=None):
    pipeline = Path(pipeline_dir) if pipeline_dir is not None else Path(PIPELINES_DIR) / PLAN
    runs = Path(runs_dir) if runs_dir is not None else Path(RUNS_DIR) / PLAN
    pipeline.mkdir(parents=True, exist_ok=True)
    notes = []
    records, stages = read_inputs(pipeline, runs, notes)
    decisions = {}
    for filename in ('selection', 'final_config'):
        value = load_json(pipeline / f'{filename}.json', notes)
        decisions[filename] = mapping(value)
        if value is not None and not isinstance(value, dict):
            notes.append(f'{filename}.json: expected an object; ignored.')
    selection, final = decisions['selection'], decisions['final_config']
    cells = unique_cells(records, notes)
    configurations = seed0_tables(records, cells, stage4_reference(pipeline, notes), notes)
    paired = top_two_tables(cells, selection, final, notes)
    ema, flip, precision = paired_tables(cells, notes)
    length, curves = length_tables(cells, notes)
    recall, confusion, largest = recall_tables(cells, final, notes)
    tables = {'generated_at': now_iso(), 'accuracy_unit': 'percent', 'gap_unit': 'percentage_points', 'std_ddof': 1,
              'class_names': list(CLASS_NAMES), 'configuration_colors': COLORS,
              'result': result_table(final, cells, notes), 'configurations': configurations, 'top_two': paired,
              'ema': ema, 'flip': flip, 'precision': precision, 'training_length': length, 'curves': curves,
              'per_class_recall': recall, 'confusion': confusion, 'largest_confusions': largest,
              'time': time_table(records, stages, notes)}
    tables['figures'] = write_figures(pipeline, tables, notes)
    tables['notes'] = list(dict.fromkeys(notes))
    tables = clean_numbers(tables)
    write_json(pipeline / 'stage5_results.json', tables)
    write_report(pipeline, tables)
    for filename in ['stage5_results.md', 'stage5_results.json'] + tables['figures']:
        print(pipeline / filename, flush=True)
    return tables


if __name__ == '__main__':
    main()
