"""Report stage 3 from saved manifests, summaries, metrics and OOF predictions.

Run from the repository root with .venv\\Scripts\\python -m experiments.stage3_report.
All generated files stay in logs/pipelines/stage3_arch/. Missing inputs are normal
while the pipeline is running; only readable completed summaries enter statistics.
"""

import json
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.aggregate import markdown_table
from experiments.common import PARAM_LIMIT, PIPELINES_DIR, RUNS_DIR, now_iso, read_json, write_json
from experiments.stage3_space import FAMILIES, describe


PLAN = 'stage3_arch'
STAGES = ('lr_check', 'search0', 'search1', 'search2', 'search3', 'confirm',
          'scaling', 'attention', 'cv', 'report')
SEARCH_STAGES = STAGES[:5]
LEARNING_RATES = (1e-3, 3e-3, 1e-2)
OUTPUT_DIR = os.path.join(PIPELINES_DIR, PLAN)
RUN_DIR = os.path.join(RUNS_DIR, PLAN)
REFERENCE_NAME = 'cnn16-32-64_std_lr1e-02_wd5e-03'
FAMILY_NAMES = dict(zip(FAMILIES, ('Plain CNN', 'ResNet', 'MobileNetV2', 'GhostNet',
                                  'ShuffleNetV2', 'ConvNeXt', 'ConvMixer', 'ViT')))
COLORS = dict(zip(FAMILIES, ('#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
                            '#9467bd', '#8c564b', '#e377c2', '#17becf')))
CLASS_NAMES = ('T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot')


def output_path(filename):
    return os.path.join(OUTPUT_DIR, filename)


def load_json(path):
    try:
        return read_json(path)
    except (OSError, ValueError, UnicodeError):
        return None


def number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError, OverflowError):
        return None


def finite_values(values):
    return np.array([value for value in map(number, values) if value is not None], dtype=float)


def average(values):
    values = finite_values(values)
    return float(values.mean()) if values.size else None


def median(values):
    values = finite_values(values)
    return float(np.median(values)) if values.size else None


def accuracy_stats(values):
    values = finite_values(values) * 100
    return {'mean_pct': float(values.mean()) if values.size else None,
            'std_pct': float(values.std(ddof=1)) if values.size > 1 else None,
            'n': int(values.size)}


def scaled(value):
    value = number(value)
    return value * 100 if value is not None else None


def family(run):
    return run.get('tags', {}).get('family') or run.get('model', {}).get('arch')


def learning_rate(run):
    return number(run.get('tags', {}).get('lr', run.get('train', {}).get('learning_rate')))


def params(run):
    return number(run.get('params', run.get('tags', {}).get('params')))


def description(run):
    return (run.get('tags', {}).get('desc') or run.get('desc')
            or (describe(run['model']) if run.get('model') else run.get('name', 'Unknown config')))


def merge_record(spec, summary, run_id):
    record = dict(spec, **(summary or {}))
    for key in ('tags', 'model', 'train'):
        record[key] = dict(spec.get(key) or {}, **((summary or {}).get(key) or {}))
    record.update(run_id=run_id, directory=os.path.join(RUN_DIR, run_id), completed=summary is not None)
    record.setdefault('name', run_id.split('__')[0])
    return record


def load_manifests(notes):
    manifests, stage_specs, specs, owners = {}, {}, {}, {}
    for index, stage in enumerate(STAGES):
        filename = f'stage{index}_{stage}_runs.json'
        planned = load_json(output_path(filename))
        if not isinstance(planned, list):
            planned = None
            notes.append(f'{stage}: planned run list not available yet ({filename}).')
        manifests[stage] = planned
        stage_specs[stage] = []
        for spec in planned or []:
            if not isinstance(spec, dict) or not spec.get('run_id'):
                notes.append(f'{filename}: invalid run spec skipped.')
                continue
            run_id = spec['run_id']
            stage_specs[stage].append(spec)
            specs.setdefault(run_id, spec)
            owners.setdefault(run_id, stage)
    return manifests, stage_specs, specs, owners


def load_inputs():
    notes = []
    manifests, stage_specs, specs, owners = load_manifests(notes)
    if os.path.isdir(RUN_DIR):
        for run_id in sorted(os.listdir(RUN_DIR)):
            directory = os.path.join(RUN_DIR, run_id)
            if not os.path.isdir(directory) or run_id in specs:
                continue
            config = load_json(os.path.join(directory, 'config.json'))
            if isinstance(config, dict) or os.path.isfile(os.path.join(directory, 'summary.json')):
                specs[run_id] = config if isinstance(config, dict) else {}

    records, completed_ids = {}, set()
    for run_id, spec in specs.items():
        path = os.path.join(RUN_DIR, run_id, 'summary.json')
        if os.path.isfile(path):
            completed_ids.add(run_id)
        summary = load_json(path)
        if not isinstance(summary, dict):
            summary = None
            if run_id in completed_ids:
                notes.append(f'{run_id}: summary.json is unreadable; excluded from statistics.')
        record = merge_record(spec, summary, run_id)
        records[run_id] = record
        if run_id not in owners:
            stage = record['tags'].get('stage', 'cv' if record.get('split') == 'cv' else None)
            if stage in stage_specs:
                stage_specs[stage].append(record)
                notes.append(f'{run_id}: recovered from run directory outside the available manifests ({stage}).')
            else:
                notes.append(f'{run_id}: first planning stage not available yet; included only in overall statistics.')
    accounting = run_accounting(manifests, stage_specs, owners, completed_ids)
    return {'records': records, 'stage_specs': stage_specs, 'accounting': accounting,
            'completed_ids': completed_ids, 'planned_ids': set(owners), 'notes': notes}


def run_accounting(manifests, stage_specs, owners, completed_ids):
    rows = []
    for stage in STAGES:
        ids = {run_id for run_id, owner in owners.items() if owner == stage}
        extra = {spec['run_id'] for spec in stage_specs[stage] if spec['run_id'] not in owners}
        known = manifests[stage] is not None
        rows.append({'stage': stage, 'planned': len(ids) if known else None,
                     'completed': len(ids & completed_ids) if known else len(extra & completed_ids),
                     'missing': len(ids - completed_ids) if known else None,
                     'missing_run_ids': sorted(ids - completed_ids) if known else None,
                     'unplanned_completed_run_ids': sorted(extra & completed_ids)})
    return rows


def stage_runs(data, stages):
    """Reuse results in every referring stage without counting a run twice."""
    result, seen = [], set()
    for stage in stages:
        for spec in data['stage_specs'][stage]:
            run_id = spec['run_id']
            if run_id in seen:
                continue
            seen.add(run_id)
            record = dict(data['records'][run_id])
            record['tags'] = dict(record['tags'], **spec.get('tags', {}))
            result.append(record)
    return result


def chosen_learning_rates(decisions):
    saved = decisions.get('family_lr')
    families = saved.get('families', {}) if isinstance(saved, dict) else {}
    return {key: number(value['lr']) for key, value in families.items()
            if isinstance(value, dict) and number(value.get('lr')) is not None}


def lr_table(data, chosen):
    runs = stage_runs(data, ['lr_check'])
    return [{'family': key, 'lr': lr, 'chosen': lr == chosen[key] if key in chosen else None,
             **accuracy_stats(run.get('final_val_acc') for run in runs
                              if run['completed'] and family(run) == key and learning_rate(run) == lr)}
            for key in FAMILIES for lr in LEARNING_RATES]


def search_tables(data, chosen):
    trials, summary, marginals = [], [], []
    for key in FAMILIES:
        if key not in chosen:
            continue
        runs = [run for run in stage_runs(data, SEARCH_STAGES)
                if family(run) == key and run.get('seed') == 0 and learning_rate(run) == chosen[key]
                and number(run['tags'].get('budget')) == PARAM_LIMIT]
        done = [run for run in runs if run['completed'] and number(run.get('final_val_acc')) is not None]
        accs = [scaled(run['final_val_acc']) for run in done]
        summary.append({'family': key, 'n_trials': len(runs), 'n_failed': len(runs) - len(done),
                        'n_completed': len(done), 'best_pct': max(accs) if accs else None,
                        'median_pct': median(accs), 'median_params': median(params(run) for run in done),
                        'median_time_per_epoch_s': median(run.get('time_per_epoch_s') for run in done)})
        for index, run in enumerate(runs, 1):
            trials.append({'family': key, 'trial': index, 'run_id': run['run_id'],
                           'shape': run['tags'].get('shape', {}), 'params': params(run),
                           'acc_pct': scaled(run.get('final_val_acc')) if run['completed'] else None})
        marginals.extend(shape_marginals(key, runs))
    return summary, trials, marginals


def value_order(value):
    numeric = number(value)
    return (0, numeric) if numeric is not None else (1, str(value))


def shape_marginals(key, runs):
    rows = []
    keys = sorted({name for run in runs for name in run['tags'].get('shape', {})})
    for shape_key in keys:
        values = {}
        for run in runs:
            shape = run['tags'].get('shape', {})
            if shape_key in shape:
                value = shape[shape_key]
                token = json.dumps(value, sort_keys=True)
                values.setdefault(token, (value, []))[1].append(run)
        for value, members in sorted(values.values(), key=lambda item: value_order(item[0])):
            stats = accuracy_stats(run.get('final_val_acc') for run in members if run['completed'])
            rows.append({'family': key, 'shape_key': shape_key, 'value': value,
                         'mean_pct': stats['mean_pct'], 'n': stats['n']})
    return rows


def configuration_rows(runs):
    grouped = {}
    for run in runs:
        grouped.setdefault(run['name'], []).append(run)
    rows = []
    for name, members in grouped.items():
        seeds = {str(run.get('seed')): run for run in members
                 if run['completed'] and number(run.get('final_val_acc')) is not None}
        first = next(iter(seeds.values()), members[0])
        seed_accs = {seed: scaled(run['final_val_acc']) for seed, run in seeds.items()}
        stats = accuracy_stats(run['final_val_acc'] for run in seeds.values())
        complete = set(seed_accs) == {'0', '1', '2'}
        rows.append({'name': name, 'family': family(first), 'desc': description(first),
                     'shape': first['tags'].get('shape', {}), 'model': first.get('model'),
                     'params': params(first), 'lr': learning_rate(first),
                     'budget': number(first['tags'].get('budget')), **stats,
                     'seeds': sorted(seed_accs), 'seed_accs_pct': seed_accs,
                     'complete_3_seeds': complete, 'seed0_acc_pct': seed_accs.get('0'),
                     'winner_curse_pp': seed_accs['0'] - stats['mean_pct'] if complete else None})
    return rows


def accuracy_order(row):
    mean = row.get('mean_pct')
    return (-(mean if mean is not None else -1), row.get('name', ''))


def decision_rows(decisions, filename, key):
    value = decisions.get(filename)
    value = value.get(key, []) if isinstance(value, dict) else value
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def ranking_tables(data, decisions, reference):
    confirmed = configuration_rows(stage_runs(data, ['confirm']))
    eligible = sorted([row for row in confirmed if row['complete_3_seeds']
                       and row['budget'] == PARAM_LIMIT], key=accuracy_order)
    by_name = {row['name']: row for row in eligible}
    ranking, seen = [], set()
    for saved in decision_rows(decisions, 'family_ranking', 'ranking') + eligible:
        row = by_name.get(saved.get('name'))
        if row is not None and row['family'] not in seen:
            ranking.append(dict(row, gap_stage2_holdout_pp=row['mean_pct'] - reference['holdout']['mean_pct']))
            seen.add(row['family'])
    top = []
    for key in FAMILIES:
        rows = [row for row in confirmed if row['family'] == key and row['budget'] == PARAM_LIMIT]
        rows.sort(key=lambda row: (not row['complete_3_seeds'], *accuracy_order(row)))
        for index, row in enumerate(rows[:3], 1):
            top.append(dict(row, rank=index if row['complete_3_seeds'] else None))
    return ranking, top, confirmed


def load_reference(notes):
    directory = os.path.join(RUNS_DIR, 'stage2_baselines')
    holdout = [load_json(os.path.join(directory, f'{REFERENCE_NAME}__holdout__s{seed}', 'summary.json'))
               for seed in (0, 1)]
    holdout = [run for run in holdout if isinstance(run, dict) and number(run.get('final_val_acc')) is not None]
    cv_runs = [load_json(os.path.join(directory, f'{REFERENCE_NAME}__cv{fold}__s0', 'summary.json'))
               for fold in range(5)]
    saved = load_json(os.path.join(PIPELINES_DIR, 'stage2_baselines', 'cv_summary.json'))
    cv_record = next((row for row in saved if isinstance(row, dict) and row.get('name') == REFERENCE_NAME),
                     None) if isinstance(saved, list) else None
    counts = [params(run) for run in holdout + cv_runs if isinstance(run, dict)]
    count = next((value for value in counts if value is not None), 24_058)
    if holdout:
        holdout_stats = dict(accuracy_stats(run['final_val_acc'] for run in holdout), source='summary.json')
    else:
        holdout_stats = dict(mean_pct=92.51, std_pct=None, n=2, source='documented fallback')
        notes.append('Stage-2 hold-out summaries not available yet; using the documented 92.51% (2 seeds).')
    if cv_record and number(cv_record.get('mean')) is not None:
        cv_stats = {'mean_pct': scaled(cv_record['mean']), 'std_pct': scaled(cv_record.get('std')),
                    'n': cv_record.get('count'), 'source': 'cv_summary.json'}
    else:
        cv_stats = dict(mean_pct=92.40, std_pct=0.43, n=5, source='documented fallback')
        notes.append('Stage-2 CV summary not available yet; using the documented 92.40 +/- 0.43% (5 folds).')
    if not any(value is not None for value in counts):
        notes.append('Stage-2 parameter count not available yet; using the documented 24,058 parameters.')
    folds = [scaled(run.get('final_val_acc')) if isinstance(run, dict) else None for run in cv_runs]
    reference = {'name': REFERENCE_NAME, 'desc': 'Stage-2 reference CNN 16-32-64', 'params': count,
                 'holdout': holdout_stats, 'cv': dict(cv_stats, fold_values_pct=folds,
                     final_train_acc_mean_pct=average(scaled(run.get('final_train_acc')) for run in cv_runs
                                                       if isinstance(run, dict)),
                     mean_time_per_epoch_s=average(run.get('time_per_epoch_s') for run in cv_runs
                                                   if isinstance(run, dict)))}
    return reference


def family_order(ranking):
    ordered = [row['family'] for row in ranking if row['family'] in FAMILIES]
    return ordered + [key for key in FAMILIES if key not in ordered]


def scaling_table(data, ranking):
    scaled_rows = configuration_rows(stage_runs(data, ['scaling']))
    rows = []
    for base in ranking:
        for budget in (25_000, 50_000, PARAM_LIMIT):
            candidates = [row for row in scaled_rows if row['family'] == base['family']
                          and row['budget'] == budget and row['shape'] == base['shape']]
            candidates.sort(key=lambda row: (not row['complete_3_seeds'], *accuracy_order(row)))
            row = base if budget == PARAM_LIMIT else (candidates[0] if candidates else None)
            rows.append(dict(row or {'family': base['family'], 'shape': base['shape'], 'params': None,
                                     'mean_pct': None, 'std_pct': None, 'n': 0}, budget=budget))
    return rows


def attention_table(data, ranking, confirmed):
    runs = stage_runs(data, ['attention'])
    variants = configuration_rows(runs)
    bases = {row['name']: row for row in confirmed}
    best = {row['family']: row for row in ranking}
    rows = []
    for key in FAMILIES:
        members = [row for row in variants if row['family'] == key]
        if not members:
            continue
        base_name = next((run['tags'].get('attention_of') for run in runs
                          if family(run) == key and run['tags'].get('attention_of')), None)
        base = bases.get(base_name) or best.get(key)
        if base is None:
            base = {'family': key, 'name': base_name, 'params': None, 'shape': {},
                    'mean_pct': None, 'std_pct': None, 'n': 0}
        base_mean = base['mean_pct']
        for role, row in [('base', base)] + [('variant', row) for row in members]:
            delta = row['mean_pct'] - base_mean if row['mean_pct'] is not None and base_mean is not None else None
            rows.append(dict(row, role=role, attention=row.get('shape', {}).get('attention') or 'none',
                             difference_to_base_pp=delta))
    return rows


def load_metrics(run, notes):
    try:
        metrics = pd.read_csv(os.path.join(run['directory'], 'metrics.csv'))
        if 'epoch' not in metrics:
            raise ValueError('epoch column is missing')
        metrics = metrics.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
        metrics = metrics.dropna(subset=['epoch']).sort_values('epoch')
        metrics = metrics.drop_duplicates('epoch', keep='last').reset_index(drop=True)
        if metrics.empty:
            raise ValueError('no epoch rows')
        return metrics
    except (OSError, ValueError, UnicodeError, pd.errors.ParserError) as error:
        notes.append(f'{run["run_id"]}: metrics not available yet ({error}).')
        return pd.DataFrame()


def cv_tables(data, decisions, notes):
    runs = stage_runs(data, ['cv'])
    candidates = decision_rows(decisions, 'candidates', 'candidates')
    names = [row['name'] for row in candidates if row.get('name')]
    if not names:
        names = list(dict.fromkeys(run['name'] for run in runs))
    rows, grouped = [], {}
    saved = {row.get('name'): row for row in candidates}
    for name in names:
        planned = [run for run in runs if run['name'] == name]
        by_fold = {}
        for run in planned:
            if run['completed'] and number(run.get('final_val_acc')) is not None and run.get('fold') in range(5):
                by_fold.setdefault(run['fold'], []).append(run)
        members = [group[0] for _, group in sorted(by_fold.items()) if len(group) == 1]
        if any(len(group) != 1 for group in by_fold.values()):
            notes.append(f'{name}: multiple completed runs for a fold; ambiguous folds excluded.')
        grouped[name] = members
        for run in members:
            run['metrics'] = load_metrics(run, notes)
        first = next(iter(members), planned[0] if planned else saved.get(name, {}))
        folds = {run['fold']: scaled(run['final_val_acc']) for run in members}
        rows.append({'name': name, 'family': family(first) or first.get('family'),
                     'desc': description(first), 'params': params(first),
                     **accuracy_stats(run['final_val_acc'] for run in members),
                     'fold_values_pct': [folds.get(fold) for fold in range(5)],
                     'final_train_acc_mean_pct': average(scaled(run.get('final_train_acc')) for run in members),
                     'n_train_acc': len(finite_values(run.get('final_train_acc') for run in members)),
                     'mean_time_per_epoch_s': average(run.get('time_per_epoch_s') for run in members),
                     'n_time': len(finite_values(run.get('time_per_epoch_s') for run in members))})
    return rows, grouped


def out_of_fold(grouped, notes):
    eligible = {}
    for name, members in grouped.items():
        if len(members) == 5 and {run['fold'] for run in members} == set(range(5)):
            eligible[name] = sorted(members, key=lambda run: run['fold'])
        else:
            notes.append(f'{name}: per-class recall not available yet ({len(members)}/5 completed folds).')
    if not eligible:
        return []
    try:
        import torchvision
        from experiments.splits import get_indices

        dataset = torchvision.datasets.FashionMNIST(root='./data', train=True, download=False)
        labels = dataset.targets.numpy()
        if labels.shape != (60_000,) or np.any((labels < 0) | (labels >= len(CLASS_NAMES))):
            raise ValueError('expected 60,000 training labels in the class range 0..9')
        indices = [get_indices('cv', fold, labels=labels)[1] for fold in range(5)]
        coverage = np.concatenate(indices)
        if not np.array_equal(np.sort(coverage), np.arange(len(labels))):
            raise ValueError('CV validation indices must cover every training image exactly once')
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        notes.append(f'Per-class recall not available yet: training labels or saved splits unavailable ({error}).')
        return []
    recalls = {}
    for name, members in eligible.items():
        try:
            predictions = np.full(len(labels), -1, dtype=np.int64)
            for run, val_idx in zip(members, indices):
                pred = np.load(os.path.join(run['directory'], 'val_predictions.npy'), allow_pickle=False)
                if pred.shape != (len(val_idx),) or not np.issubdtype(pred.dtype, np.integer):
                    raise ValueError(f'fold {run["fold"]}: incorrect prediction shape or dtype')
                if np.any((pred < 0) | (pred >= len(CLASS_NAMES))):
                    raise ValueError(f'fold {run["fold"]}: prediction outside the class range')
                predictions[val_idx] = pred
            recalls[name] = [float(np.mean(predictions[labels == index] == index) * 100)
                             for index in range(len(CLASS_NAMES))]
        except (OSError, ValueError, EOFError) as error:
            notes.append(f'{name}: per-class recall not available yet ({error}).')
    return [{'class_name': label, 'n_images': int(np.sum(labels == index)),
             **{name: recalls[name][index] if name in recalls else None for name in grouped}}
            for index, label in enumerate(CLASS_NAMES)] if recalls else []


def time_table(data):
    rows = []
    for key in FAMILIES:
        runs = [run for run in data['records'].values() if run['completed'] and family(run) == key]
        rows.append({'family': key, 'n': len(runs),
                     'median_time_per_epoch_s': median(run.get('time_per_epoch_s') for run in runs),
                     'n_time': len(finite_values(run.get('time_per_epoch_s') for run in runs)),
                     'median_params': median(params(run) for run in runs)})
    return rows


def save_figure(fig, filename, written):
    try:
        fig.tight_layout()
        fig.savefig(output_path(filename), dpi=150, bbox_inches='tight')
        written.append(filename)
    finally:
        plt.close(fig)


def decorate(ax, xlabel, ylabel, title):
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:.2f}'))
    ax.grid(alpha=0.2)


def plot_lr(data, rows, written):
    if not any(row['n'] for row in rows):
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    runs = stage_runs(data, ['lr_check'])
    for key in FAMILIES:
        cells = [row for row in rows if row['family'] == key and row['n']]
        if not cells:
            continue
        ax.plot([row['lr'] for row in cells], [row['mean_pct'] for row in cells],
                marker='o', color=COLORS[key], label=FAMILY_NAMES[key])
        seeds = [run for run in runs if family(run) == key and run['completed']
                 and number(run.get('final_val_acc')) is not None]
        ax.scatter([learning_rate(run) for run in seeds], [scaled(run['final_val_acc']) for run in seeds],
                   color=COLORS[key], s=18, alpha=0.5, zorder=3)
        for row in cells:
            if row['chosen']:
                ax.scatter([row['lr']], [row['mean_pct']], s=130, facecolors='none',
                           edgecolors=COLORS[key], linewidths=1.8, zorder=4)
    ax.scatter([], [], color='gray', s=18, label='Individual seed')
    ax.scatter([], [], s=100, facecolors='none', edgecolors='gray', label='Chosen LR')
    ax.set_xscale('log')
    ax.set_xticks(LEARNING_RATES, [f'{lr:g}' for lr in LEARNING_RATES])
    decorate(ax, 'Peak learning rate (log scale)', 'Final validation accuracy (%)', 'Default-shape LR check')
    ax.legend(fontsize=9, ncol=2)
    save_figure(fig, 'fig_lr_check.png', written)


def plot_search(trials, ranking, written):
    values = finite_values(row['acc_pct'] for row in trials)
    if not values.size:
        return
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), sharey=True, squeeze=False)
    padding = max(0.3, float(np.ptp(values)) * 0.06)
    for ax, key in zip(axes.flat, family_order(ranking)):
        rows = [row for row in trials if row['family'] == key]
        done = [row for row in rows if row['acc_pct'] is not None]
        if done:
            x, y = [row['trial'] for row in done], [row['acc_pct'] for row in done]
            ax.scatter(x, y, color=COLORS[key], s=24, label='Seed 0')
            best, progress = None, []
            for row in rows:
                if row['acc_pct'] is not None:
                    best = row['acc_pct'] if best is None else max(best, row['acc_pct'])
                if best is not None:
                    progress.append((row['trial'], best))
            ax.step([point[0] for point in progress], [point[1] for point in progress],
                    where='post', color=COLORS[key], label='Best so far')
        else:
            ax.text(0.5, 0.5, 'Not available yet', transform=ax.transAxes, ha='center')
        ax.set_ylim(float(values.min()) - padding, float(values.max()) + padding)
        ax.set_xlim(0.5, max(1.5, len(rows) + 0.5))
        decorate(ax, 'Trial in planning order', 'Final validation accuracy (%)', FAMILY_NAMES[key])
        if done:
            ax.legend(fontsize=8)
    save_figure(fig, 'fig_search_progress.png', written)


def reference_star(ax, reference):
    ax.scatter([reference['params']], [reference['holdout']['mean_pct']], marker='*',
               s=200, color='black', zorder=6, label='Stage-2 reference (hold-out)')


def plot_scaling(rows, reference, written):
    usable = [row for row in rows if row['n'] and row['params'] is not None and row['params'] > 0]
    if not usable:
        return
    fig, ax = plt.subplots(figsize=(11, 6))
    for key in FAMILIES:
        points = sorted([row for row in usable if row['family'] == key], key=lambda row: row['params'])
        if not points:
            continue
        ax.plot([row['params'] for row in points], [row['mean_pct'] for row in points],
                marker='o', color=COLORS[key], label=FAMILY_NAMES[key])
        errors = [row for row in points if row['std_pct'] is not None]
        if errors:
            ax.errorbar([row['params'] for row in errors], [row['mean_pct'] for row in errors],
                        yerr=[row['std_pct'] for row in errors], fmt='none', capsize=4, color=COLORS[key])
    reference_star(ax, reference)
    ax.set_xscale('log')
    decorate(ax, 'Parameters (log scale)', 'Final validation accuracy (%)', 'Best shape at each parameter budget')
    ax.legend(fontsize=9, ncol=2)
    save_figure(fig, 'fig_scaling.png', written)


def marker_size(n):
    return 25 + 22 * n


def plot_params(rows, reference, written):
    usable = [row for row in rows if row['n'] and row['params'] is not None and row['params'] > 0]
    if not usable:
        return
    fig, ax = plt.subplots(figsize=(12, 7))
    for key in FAMILIES:
        points = [row for row in usable if row['family'] == key]
        if points:
            ax.scatter([row['params'] for row in points], [row['mean_pct'] for row in points],
                       s=[marker_size(row['n']) for row in points], color=COLORS[key],
                       alpha=0.65, edgecolors='white', linewidths=0.5, label=FAMILY_NAMES[key])
    reference_star(ax, reference)
    ax.axvline(PARAM_LIMIT, color='gray', linestyle='--', linewidth=1.2, label='100,000-parameter limit')
    for n in (1, 2, 3):
        ax.scatter([], [], s=marker_size(n), facecolors='none', edgecolors='gray', label=f'n = {n} seeds')
    decorate(ax, 'Parameters', 'Mean final hold-out validation accuracy (%)',
             'Stage-3 architectures at each family\'s chosen learning rate')
    ax.ticklabel_format(style='plain', axis='x')
    ax.legend(fontsize=9, ncol=2, loc='best')
    save_figure(fig, 'fig_params_vs_acc.png', written)


def plot_cv(rows, grouped, written):
    curves = []
    for row in rows:
        members = grouped[row['name']]
        for metric, style, label in (('val_acc', '-', 'validation'), ('train_acc', '--', 'train (augmented)')):
            series = [run['metrics'].set_index('epoch')[metric].rename(run['run_id']) for run in members
                      if metric in run['metrics'] and run['metrics'][metric].notna().any()]
            if series:
                values = pd.concat(series, axis=1).sort_index().dropna(how='all')
                curves.append((row, style, label, values))
    if not curves:
        return
    fig, ax = plt.subplots(figsize=(12, 6))
    for row, style, label, values in curves:
        ax.plot(values.index.to_numpy(dtype=float), values.mean(axis=1).to_numpy(dtype=float),
                linestyle=style, color=COLORS.get(row['family'], 'gray'),
                label=f'{FAMILY_NAMES.get(row["family"], row["family"])}: {label}')
    ax.set_ylim(0.85, 1.0)
    decorate(ax, 'Epoch', 'Accuracy (%)', 'CV learning curves: mean over available folds at each epoch')
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1, decimals=2))
    ax.legend(fontsize=9)
    save_figure(fig, 'fig_cv_curves.png', written)


def formatted(value, digits=2):
    value = number(value)
    return f'{value:.{digits}f}' if value is not None else 'N/A'


def mean_std(row):
    return f'{formatted(row.get("mean_pct"))} +/- {formatted(row.get("std_pct"))}' if row.get('n') else 'N/A'


def markdown(rows, columns):
    if not rows:
        return 'Not available yet.'
    display = []
    for row in rows:
        cells = {}
        for key, label, digits in columns:
            value = row.get(key)
            if key == 'accuracy':
                value = mean_std(row)
            elif key == 'family':
                value = FAMILY_NAMES.get(value, value)
            elif digits is not None:
                value = formatted(value, digits)
            elif value is None:
                value = 'N/A'
            cells[label] = str(value).replace('|', '&#124;').replace('\n', ' ')
        display.append(cells)
    # aggregate.markdown_table currently uses literal backslash-n separators.
    return markdown_table(pd.DataFrame(display), floatfmt='{:.2f}').replace('\\n', '\n')


def figure_link(filename, written):
    if filename in written:
        return f'![{filename[:-4].replace("_", " ")}]({filename})'
    return f'Figure `{filename}` not available yet.'


def heading(title, explanation):
    return [f'## {title}', '', explanation, '']


def accounting_section(tables):
    lines = heading('1. Run accounting', 'Runs count under the first stage that planned them; reused runs '
                    'remain available to every referring stage. Completion means summary.json exists; '
                    'unreadable summaries are excluded from statistics.')
    lines += [markdown(tables['run_accounting'], [('stage', 'Stage', None), ('planned', 'Planned', None),
               ('completed', 'Completed', None), ('missing', 'Missing', None)]), '']
    for row in tables['run_accounting']:
        missing = row['missing_run_ids']
        text = 'not available yet (manifest missing)' if missing is None else (
            ', '.join(f'`{run_id}`' for run_id in missing) or 'none')
        lines.append(f'- {row["stage"]} missing run IDs: {text}.')
        if row['unplanned_completed_run_ids']:
            lines.append('- Completed outside available manifests: ' +
                         ', '.join(f'`{run_id}`' for run_id in row['unplanned_completed_run_ids']) + '.')
    if tables['input_notes']:
        lines += ['', 'Input availability:', '', *[f'- {note}' for note in tables['input_notes']]]
    return lines + ['']


def lr_section(tables, written):
    lines = heading('2. Learning-rate check', 'Default shapes at three peak learning rates: final accuracy '
                    'mean +/- sample std (%), with completed seed count. An asterisk marks the saved choice '
                    'in family_lr.json; missing choices are not inferred.')
    rows = []
    for key in FAMILIES:
        row = {'family': key}
        for cell in tables['lr_check']:
            if cell['family'] == key:
                row[f'{cell["lr"]:g}'] = f'{mean_std(cell)} (n={cell["n"]})' + (' *' if cell['chosen'] else '')
        rows.append(row)
    lines += [markdown(rows, [('family', 'Family', None)] + [(f'{lr:g}', f'LR {lr:g}', None)
                                                          for lr in LEARNING_RATES]), '',
              figure_link('fig_lr_check.png', written), '']
    return lines


def search_section(tables, written):
    lines = heading('3. Architecture search', 'Seed-0 trials in lr_check/search0–3 at the chosen family LR '
                    'and 100,000 budget, including the default once. As in the plan, n failed counts trials '
                    'without a usable final result, including pending/running trials in a partial report. '
                    'Parameter and timing medians use completed trials.')
    lines += [markdown(tables['search'], [('family', 'Family', None), ('n_trials', 'Trials', None),
              ('n_completed', 'Completed', None), ('n_failed', 'n failed / unfinished', None),
              ('best_pct', 'Best seed-0 (%)', 2), ('median_pct', 'Median seed-0 (%)', 2),
              ('median_params', 'Median params', 1), ('median_time_per_epoch_s', 'Median s/epoch', 2)]), '',
              figure_link('fig_search_progress.png', written), '',
              '### What the search learned', '',
              'Marginal seed-0 means (%) for every observed shape value, including attention only when '
              'present in tags.shape. These describe the sampled trials; other shape choices vary together.', '']
    for key in FAMILIES:
        rows = [row for row in tables['shape_marginals'] if row['family'] == key]
        if rows:
            display = [dict(row, value='none' if row['value'] is None else row['value']) for row in rows]
            lines += [f'### {FAMILY_NAMES[key]}', '', markdown(display, [('shape_key', 'Shape key', None),
                      ('value', 'Value', None), ('mean_pct', 'Mean seed-0 (%)', 2), ('n', 'n', None)]), '']
    if not tables['shape_marginals']:
        lines += ['Not available yet: chosen LRs and planned search trials are required.', '']
    return lines


def ranking_section(tables):
    lines = heading('4. Family ranking', 'Best 100,000-budget confirm config per family with all three '
                    'seeds complete. Saved family_ranking.json choices take priority when eligible; '
                    'other eligible families are computed from current summaries. Gaps use the stage-2 '
                    'hold-out reference, not its CV score.')
    columns = [('family', 'Family', None), ('desc', 'Description', None), ('params', 'Params', 0),
               ('lr_text', 'LR', None), ('accuracy', 'Final val mean +/- std (%)', None), ('n', 'n', None)]
    ranking = [dict(row, lr_text=f'{row["lr"]:g}') for row in tables['family_ranking']]
    lines += [markdown(ranking, columns + [('gap_stage2_holdout_pp', 'Gap to stage 2 (pp)', 2)]), '',
              '### Top three configs per family', '',
              'Only complete three-seed configs receive a rank. Partial confirmation means remain visible '
              'with n; the seed-0 minus three-seed mean gap is unavailable until all three seeds finish.', '']
    top = [dict(row, lr_text=f'{row["lr"]:g}' if row['lr'] is not None else 'N/A')
           for row in tables['top_configs']]
    lines += [markdown(top, [('rank', 'Within-family rank', None)] + columns +
                       [('seed0_acc_pct', 'Seed-0 (%)', 2), ('winner_curse_pp', 'Seed-0 minus mean (pp)', 2)]), '']
    missing = [FAMILY_NAMES[key] for key in FAMILIES
               if key not in {row['family'] for row in tables['family_ranking']}]
    if missing:
        lines += ['Three-seed family winner not available yet: ' + ', '.join(missing) + '.', '']
    return lines


def scaling_section(tables, written):
    lines = heading('5. Parameter scaling', 'Each confirmed family winner keeps its shape at 25k, 50k '
                    'and 100k budgets. Points use actual parameter counts; error bars are sample seed std. '
                    'Partial seed means are labelled by n, and a single seed has no error bar.')
    lines += [markdown(tables['scaling'], [('family', 'Family', None), ('budget', 'Budget', 0),
              ('params', 'Params', 0), ('accuracy', 'Final val mean +/- std (%)', None), ('n', 'n', None)]), '',
              figure_link('fig_scaling.png', written), '']
    return lines


def params_section(tables, written):
    reference = tables['stage2_reference']
    lines = heading('6. Parameters versus accuracy', 'Every hold-out config at its family\'s chosen LR '
                    'appears once, averaging its completed seeds. Marker area increases with seed count; '
                    'the dashed line marks the 100,000-parameter limit.')
    lines += [figure_link('fig_params_vs_acc.png', written), '',
              f'The black star is the stage-2 hold-out reference: {formatted(reference["holdout"]["mean_pct"])}% '
              f'(n={reference["holdout"]["n"]}; {formatted(reference["params"], 0)} parameters; '
              f'source: {reference["holdout"]["source"]}).', '']
    return lines


def attention_section(tables):
    lines = heading('7. Attention ablation', 'Confirmed bases and the planned attention variants, with '
                    'width refitted to the budget. Differences are percentage points relative to the base '
                    'and remain preliminary when n < 3. Differences below about 0.30 points are within '
                    'seed noise (typical seed std 0.10–0.20 points).')
    lines += [markdown(tables['attention'], [('family', 'Family', None), ('role', 'Config', None),
              ('attention', 'Attention', None), ('params', 'Params', 0),
              ('accuracy', 'Final val mean +/- std (%)', None), ('n', 'n', None),
              ('difference_to_base_pp', 'Difference to base (pp)', 2)]), '']
    return lines


def cv_section(tables, written):
    lines = heading('8. Five-fold cross-validation', 'Candidates follow candidates.json order (otherwise '
                    'CV planning order). Statistics use final epochs and available folds; n < 5 is partial. '
                    'Training accuracy is measured on augmented images. Curves average observed folds at '
                    'each epoch without interpolation; 85–100% corresponds to accuracy 0.85–1.00.')
    rows = list(tables['cv'])
    reference = tables['stage2_reference']
    rows.append(dict(reference['cv'], name=reference['name'], desc=reference['desc'], params=reference['params']))
    display = [dict(row, **{f'fold{fold}': value for fold, value in enumerate(row['fold_values_pct'])})
               for row in rows]
    columns = [('desc', 'Candidate', None), ('params', 'Params', 0),
               ('accuracy', 'Final val mean +/- std (%)', None), ('n', 'n folds', None)]
    columns += [(f'fold{fold}', f'Fold {fold} (%)', 2) for fold in range(5)]
    columns += [('final_train_acc_mean_pct', 'Final train mean (%)', 2),
                ('mean_time_per_epoch_s', 'Mean s/epoch', 2)]
    lines += [markdown(display, columns), '', f'Stage-2 reference CV source: {reference["cv"]["source"]}.', '']
    for row in tables['cv']:
        if row['n'] < 5:
            lines += [f'{row["name"]}: full five-fold result not available yet ({row["n"]}/5).', '']
    if not tables['cv']:
        lines += ['Stage-3 CV candidates not available yet.', '']
    lines += [figure_link('fig_cv_curves.png', written), '', '### Per-class recall', '',
              'Recall (%) combines out-of-fold predictions over all 60,000 training images. Exactly one '
              'completed run per fold, matching prediction lengths, valid class IDs and full coverage '
              'are required; no dataset download is attempted.', '']
    recalls = tables['per_class_recall_pct']
    columns = [('class_name', 'Class', None), ('n_images', 'Images', None)]
    columns += [(row['name'], row['name'], 2) for row in tables['cv']]
    lines += [markdown(recalls, columns), '']
    lines += [f'- {note}' for note in tables['oof_notes']]
    return lines + ['']


def time_section(tables):
    lines = heading('9. Time per epoch', 'Family medians over all readable completed runs, including CV '
                    'and all LRs and budgets. Reused run IDs count once. n time counts available timing '
                    'values; timings reflect the pipeline\'s concurrent execution and support stage-4 planning.')
    lines += [markdown(tables['time_per_epoch'], [('family', 'Family', None), ('n', 'Completed runs', None),
              ('n_time', 'n time', None), ('median_time_per_epoch_s', 'Median s/epoch', 2),
              ('median_params', 'Median params', 1)]), '']
    return lines


def write_report(tables, written):
    lines = ['# Stage 3 architecture-search results', '',
             f'Generated {tables["generated_at"]}. {tables["completed_runs"]} unique runs have a '
             f'summary.json completion marker; {tables["readable_completed_runs"]} have readable summaries. '
             f'Of {tables["planned_runs"]} unique runs in available manifests, '
             f'{tables["planned_completed_runs"]} are complete. All validation accuracies use final epochs '
             '(final_val_acc), shown as percentages with two decimals; gaps are percentage points. '
             'Seed/fold std is the sample standard deviation (ddof=1), unavailable for n < 2. '
             'n counts completed runs with a usable final accuracy behind each mean. N/A means not '
             'available yet; partial means are provisional. Tables as numeric records: '
             '[stage3_tables.json](stage3_tables.json).', '']
    lines += accounting_section(tables)
    lines += lr_section(tables, written)
    lines += search_section(tables, written)
    lines += ranking_section(tables)
    lines += scaling_section(tables, written)
    lines += params_section(tables, written)
    lines += attention_section(tables)
    lines += cv_section(tables, written)
    lines += time_section(tables)
    with open(output_path('stage3_results.md'), 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')


def clean_numbers(value):
    if isinstance(value, dict):
        return {key: clean_numbers(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_numbers(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main(pipeline_dir=None, runs_dir=None):
    # other folders: used by experiments.dry_run, which reports fake results in a temporary folder
    global OUTPUT_DIR, RUN_DIR
    OUTPUT_DIR, RUN_DIR = pipeline_dir or OUTPUT_DIR, runs_dir or RUN_DIR
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data = load_inputs()
    decisions = {name: load_json(output_path(f'{name}.json')) for name in
                 ('family_lr', 'search_summary', 'family_ranking', 'candidates', 'cv_summary')}
    for name, value in decisions.items():
        if value is None:
            data['notes'].append(f'{name}.json not available yet.')
    reference = load_reference(data['notes'])
    chosen = chosen_learning_rates(decisions)
    lr_rows = lr_table(data, chosen)
    search, trials, marginals = search_tables(data, chosen)
    ranking, top, confirmed = ranking_tables(data, decisions, reference)
    scaling = scaling_table(data, ranking)
    holdout = configuration_rows([run for run in data['records'].values()
                                  if run.get('split') == 'holdout' and family(run) in chosen
                                  and learning_rate(run) == chosen[family(run)]])
    cv, cv_grouped = cv_tables(data, decisions, data['notes'])
    oof_notes = []
    recalls = out_of_fold(cv_grouped, oof_notes)
    tables = clean_numbers({
        'generated_at': now_iso(), 'accuracy_unit': 'percent', 'gap_unit': 'percentage_points', 'std_ddof': 1,
        'completed_runs': len(data['completed_ids']), 'planned_runs': len(data['planned_ids']),
        'planned_completed_runs': len(data['planned_ids'] & data['completed_ids']),
        'readable_completed_runs': sum(run['completed'] for run in data['records'].values()),
        'decision_availability': {name: value is not None for name, value in decisions.items()},
        'chosen_learning_rates': chosen, 'stage2_reference': reference,
        'run_accounting': data['accounting'], 'lr_check': lr_rows,
        'search': search, 'search_trials': trials, 'shape_marginals': marginals,
        'family_ranking': ranking, 'top_configs': top, 'scaling': scaling,
        'holdout_configs': holdout, 'attention': attention_table(data, ranking, confirmed),
        'cv': cv, 'per_class_recall_pct': recalls, 'time_per_epoch': time_table(data),
        'input_notes': data['notes'], 'oof_notes': oof_notes,
    })
    written = []
    plot_lr(data, lr_rows, written)
    plot_search(trials, ranking, written)
    plot_scaling(scaling, reference, written)
    plot_params(holdout, reference, written)
    plot_cv(cv, cv_grouped, written)
    tables['figures'] = list(written)
    write_json(output_path('stage3_tables.json'), tables)
    write_report(tables, written)
    for filename in ['stage3_results.md', 'stage3_tables.json'] + written:
        print(output_path(filename))


if __name__ == '__main__':
    main()
