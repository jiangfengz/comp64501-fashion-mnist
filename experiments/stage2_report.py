"""Report stage 2 from saved run manifests, summaries, metrics and validation predictions.

Reads logs/runs/stage2_baselines/, logs/pipelines/stage2_baselines/, saved CV splits,
and (only for complete out-of-fold results) the Fashion-MNIST training labels.
Writes stage2_results.md, stage2_summary.json and PNG figures only to
logs/pipelines/stage2_baselines/. Run with python -m experiments.stage2_report.
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torchvision

from experiments.aggregate import markdown_table
from experiments.common import PIPELINES_DIR, RUNS_DIR, read_json, write_json
from experiments.splits import get_indices


PLAN = 'stage2_baselines'
STAGES = ('baselines', 'recipe', 'cv')
OUTPUT_DIR = os.path.join(PIPELINES_DIR, PLAN)
RUN_DIR = os.path.join(RUNS_DIR, PLAN)


def output_path(filename):
    return os.path.join(OUTPUT_DIR, filename)


def inferred_stage(spec):
    if spec.get('split') == 'cv':
        return 'cv'
    if spec.get('tags', {}).get('group') == 'recipe' or '_std_lr' in spec.get('name', ''):
        return 'recipe'
    return 'baselines'


def load_inputs():
    """Keep manifest completeness separate from availability of readable result files."""
    specs, membership, manifests, notes = {}, {}, {}, []
    for index, stage in enumerate(STAGES):
        filename = f'stage{index}_{stage}_runs.json'
        planned = read_json(output_path(filename))
        manifests[stage] = planned
        if planned is None:
            notes.append(f'{stage}: planned run list not available yet ({filename}).')
        for spec in planned or []:
            specs[spec['run_id']] = spec
            membership[spec['run_id']] = stage

    if os.path.isdir(RUN_DIR):
        for run_id in sorted(os.listdir(RUN_DIR)):
            directory = os.path.join(RUN_DIR, run_id)
            if os.path.isdir(directory) and run_id not in specs:
                specs[run_id] = read_json(os.path.join(directory, 'config.json'), {}) or {}

    runs = {stage: [] for stage in STAGES}
    completed_ids = set()
    for run_id, spec in sorted(specs.items()):
        directory = os.path.join(RUN_DIR, run_id)
        path = os.path.join(directory, 'summary.json')
        if not os.path.isfile(path):
            continue
        completed_ids.add(run_id)
        summary = read_json(path)
        if not isinstance(summary, dict):
            notes.append(f'{run_id}: summary.json exists but is unreadable; excluded from statistics.')
            continue
        record = dict(spec, **summary)
        record.update(run_id=run_id, directory=directory)
        stage = membership.get(run_id, inferred_stage(record))
        metrics_path = os.path.join(directory, 'metrics.csv')
        try:
            metrics = pd.read_csv(metrics_path)
            if 'epoch' not in metrics:
                raise ValueError('epoch column is missing')
            metrics = metrics.apply(pd.to_numeric, errors='coerce')
            metrics = metrics.dropna(subset=['epoch']).sort_values('epoch')
            metrics = metrics.drop_duplicates('epoch', keep='last').reset_index(drop=True)
            if metrics.empty:
                raise ValueError('no epoch rows')
        except (OSError, ValueError, pd.errors.ParserError) as error:
            metrics = pd.DataFrame()
            notes.append(f'{run_id}: metrics not available yet ({error}); curve statistics may be N/A.')
        record['metrics'] = metrics
        runs[stage].append(record)

    completeness = []
    for stage in STAGES:
        planned = manifests[stage]
        ids = {spec['run_id'] for spec in planned or []}
        missing = sorted(ids - completed_ids)
        extra = sorted(run['run_id'] for run in runs[stage] if run['run_id'] not in ids)
        completeness.append({
            'stage': stage, 'planned': len(ids) if planned is not None else None,
            'completed': len(ids & completed_ids) if planned is not None else len(runs[stage]),
            'missing_run_ids': missing, 'unplanned_completed_run_ids': extra,
        })
        if extra:
            notes.append(f'{stage}: completed runs outside the available manifest are included: {", ".join(extra)}.')
    return runs, specs, completeness, notes


def finite_values(values):
    values = np.array([float(value) for value in values if value is not None and pd.notna(value)], dtype=float)
    return values[np.isfinite(values)]


def mean(values):
    values = finite_values(values)
    return float(values.mean()) if values.size else None


def accuracy_stats(values):
    values = finite_values(values) * 100
    return {
        'mean_pct': float(values.mean()) if values.size else None,
        'std_pct': float(values.std(ddof=1)) if values.size > 1 else None,
        'min_pct': float(values.min()) if values.size else None,
        'max_pct': float(values.max()) if values.size else None,
    }


def groups(runs):
    result = {}
    for run in runs:
        result.setdefault(run['name'], []).append(run)
    return {name: result[name] for name in sorted(result)}


def min_loss_row(run):
    metrics = run['metrics']
    if 'val_loss' not in metrics or metrics['val_loss'].dropna().empty:
        return None
    return metrics.loc[metrics['val_loss'].idxmin()]


def epoch_value(run, epoch, column):
    metrics = run['metrics']
    if column not in metrics:
        return None
    values = metrics.loc[metrics['epoch'] == epoch, column].dropna()
    return float(values.iloc[0]) if len(values) else None


def sort_accuracy(rows):
    return sorted(rows, key=lambda row: (-(row['mean_pct'] if row['mean_pct'] is not None else -1), row['name']))


def baseline_table(runs):
    rows = []
    for name, members in groups(runs).items():
        minima = [min_loss_row(run) for run in members]
        gaps = [run['final_train_acc'] - run['final_val_acc'] for run in members
                if run.get('final_train_acc') is not None and run.get('final_val_acc') is not None]
        row = {
            'name': name, 'params': members[0].get('params'),
            'seeds_completed': len({run['seed'] for run in members}),
            'seeds': sorted({run['seed'] for run in members}),
            **accuracy_stats([run.get('final_val_acc') for run in members]),
            'best_val_acc_mean_pct': mean([scaled(run.get('best_val_acc')) for run in members]),
            'best_epoch_mean': mean([run.get('best_epoch') for run in members]),
            'final_train_acc_mean_pct': mean([scaled(run.get('final_train_acc')) for run in members]),
            'generalisation_gap_mean_pp': mean([100 * gap for gap in gaps]),
            'final_val_loss_mean': mean([run.get('final_val_loss') for run in members]),
            'min_val_loss_epoch_mean': mean([row['epoch'] for row in minima if row is not None]),
            'time_per_epoch_s_mean': mean([run.get('time_per_epoch_s') for run in members]),
        }
        rows.append(row)
    return sort_accuracy(rows)


def recipe_table(runs, specs):
    candidates = list(runs) + [spec for spec in specs.values() if inferred_stage(spec) == 'recipe']
    learning_rates = sorted({spec['train']['learning_rate'] for spec in candidates if spec.get('train')})
    weight_decays = sorted({spec['train']['weight_decay'] for spec in candidates if spec.get('train')})
    rows = []
    for lr in learning_rates:
        for wd in weight_decays:
            members = [run for run in runs if run['train']['learning_rate'] == lr
                       and run['train']['weight_decay'] == wd]
            rows.append({'learning_rate': lr, 'weight_decay': wd, 'seeds_completed': len(members),
                         **accuracy_stats([run.get('final_val_acc') for run in members])})
    return rows, learning_rates, weight_decays


def overfitting_table(runs):
    rows = []
    for name, members in groups([run for run in runs if run['name'].endswith('_plain_e60')]).items():
        per_seed = []
        for run in sorted(members, key=lambda run: run['seed']):
            minimum = min_loss_row(run)
            metrics = run['metrics']
            last = metrics.iloc[-1] if len(metrics) else None
            per_seed.append({
                'seed': run['seed'], 'run_id': run['run_id'],
                'min_val_loss_epoch': int(minimum['epoch']) if minimum is not None else None,
                'min_val_loss': float(minimum['val_loss']) if minimum is not None else None,
                'last_epoch': int(last['epoch']) if last is not None else None,
                'last_val_loss': float(last['val_loss']) if last is not None and 'val_loss' in last else None,
                **{f'val_acc_e{epoch}_pct': scaled(epoch_value(run, epoch, 'val_acc')) for epoch in (15, 30, 60)},
                'train_acc_e60_pct': scaled(epoch_value(run, 60, 'train_acc')),
            })
        keys = ('min_val_loss_epoch', 'min_val_loss', 'last_val_loss', 'val_acc_e15_pct',
                'val_acc_e30_pct', 'val_acc_e60_pct', 'train_acc_e60_pct')
        rows.append({'name': name, 'seeds_completed': len(members), 'per_seed': per_seed,
                     **{f'{key}_mean': mean([seed[key] for seed in per_seed]) for key in keys}})
    return rows


def scaled(value):
    return 100 * value if value is not None else None


def cv_table(runs):
    rows = []
    for name, members in groups(runs).items():
        per_fold = [{'fold': run['fold'], 'seed': run['seed'], 'final_val_acc_pct': scaled(run['final_val_acc'])}
                    for run in sorted(members, key=lambda run: (run['fold'], run['seed']))]
        rows.append({'name': name, 'params': members[0].get('params'),
                     'folds_completed': len({run['fold'] for run in members}), 'per_fold': per_fold,
                     **accuracy_stats([run.get('final_val_acc') for run in members])})
    return sort_accuracy(rows)


def out_of_fold(runs, specs):
    """Validate fold membership and image coverage before computing any OOF statistics."""
    grouped = groups(runs)
    names = sorted(set(grouped) | {spec['name'] for spec in specs.values() if spec.get('split') == 'cv'})
    notes, eligible = [], {}
    for name in names:
        members = grouped.get(name, [])
        folds = {run['fold'] for run in members}
        if len(members) != 5 or folds != set(range(5)):
            notes.append(f'{name}: per-class accuracy not available yet ({len(folds)}/5 folds; '
                         'exactly one completed run per fold is required).')
        else:
            eligible[name] = sorted(members, key=lambda run: run['fold'])
    if not eligible:
        return [], [], [], notes
    try:
        dataset = torchvision.datasets.FashionMNIST(root='./data', train=True, download=False)
        labels, class_names = dataset.targets.numpy(), list(dataset.classes)
        if labels.shape != (60_000,):
            raise ValueError('expected 60,000 training labels')
        indices = [get_indices('cv', fold, labels)[1] for fold in range(5)]
        coverage = np.concatenate(indices)
        if not np.array_equal(np.sort(coverage), np.arange(len(labels))):
            raise ValueError('CV validation indices do not cover every training image exactly once')
    except (OSError, RuntimeError, ValueError) as error:
        notes.append(f'Per-class accuracy not available yet: training labels or saved splits unavailable ({error}).')
        return [], [], [], notes

    recalls, confusions, pairs = {}, [], []
    n_classes = len(class_names)
    for name, members in eligible.items():
        try:
            predictions = []
            for run, val_idx in zip(members, indices):
                path = os.path.join(run['directory'], 'val_predictions.npy')
                pred = np.load(path, allow_pickle=False)
                if pred.shape != (len(val_idx),) or not np.issubdtype(pred.dtype, np.integer):
                    raise ValueError(f'fold {run["fold"]}: incorrect prediction shape or dtype')
                if np.any((pred < 0) | (pred >= n_classes)):
                    raise ValueError(f'fold {run["fold"]}: prediction outside the class range')
                predictions.append(pred.astype(np.int64))
            true = labels[coverage].astype(np.int64)
            pred = np.concatenate(predictions)
            counts = np.bincount(n_classes * true + pred, minlength=n_classes ** 2).reshape(n_classes, n_classes)
            row_pct = counts / counts.sum(axis=1, keepdims=True) * 100
            recalls[name] = list(np.diag(row_pct)) + [float(np.trace(counts) / counts.sum() * 100)]
            confusions.append({'name': name, 'class_names': class_names, 'counts': counts.tolist(),
                               'row_normalised_pct': row_pct.tolist(), 'n_images': int(counts.sum())})
            off_diagonal = [(i, j) for i in range(n_classes) for j in range(n_classes) if i != j]
            off_diagonal.sort(key=lambda pair: (-int(counts[pair]), pair))
            pairs.extend({'name': name, 'true_class': class_names[i], 'predicted_class': class_names[j],
                          'count': int(counts[i, j])} for i, j in off_diagonal[:8])
        except (OSError, ValueError, EOFError) as error:
            notes.append(f'{name}: per-class accuracy not available yet ({error}).')
    per_class = [{'class_name': label, **{name: float(values[i]) for name, values in recalls.items()}}
                 for i, label in enumerate(class_names + ['Overall'])] if recalls else []
    return per_class, pairs, confusions, notes


def curve(ax, runs, column, label, color=None):
    series = [run['metrics'].set_index('epoch')[column].rename(run['run_id']) for run in runs
              if column in run['metrics'] and run['metrics'][column].notna().any()]
    if not series:
        return False
    values = pd.concat(series, axis=1).sort_index().dropna(how='all')
    if column.endswith('_acc'):
        values = values * 100
    x = values.index.to_numpy(dtype=float)
    line, = ax.plot(x, values.mean(axis=1).to_numpy(), label=label, color=color)
    ax.fill_between(x, values.min(axis=1).to_numpy(), values.max(axis=1).to_numpy(),
                    color=line.get_color(), alpha=0.15)
    return True


def finish_axes(ax, ylabel, title):
    ax.set(xlabel='Epoch', ylabel=ylabel, title=title)
    ax.grid(alpha=0.2)
    if ax.lines:
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, 'Not available yet', transform=ax.transAxes, ha='center')


def save_figure(fig, filename, written):
    path = output_path(filename)
    try:
        fig.tight_layout()
        fig.savefig(path, dpi=120, bbox_inches='tight')
        written.append(path)
    finally:
        plt.close(fig)


def plot_curves(runs, specs, written):
    baseline_groups = groups(runs['baselines'])
    long_names = sorted({spec['name'] for spec in specs.values() if spec.get('name', '').endswith('_plain_e60')}
                        | {name for name in baseline_groups if name.endswith('_plain_e60')})
    if any(not run['metrics'].empty for name in long_names for run in baseline_groups.get(name, [])):
        fig, axes = plt.subplots(len(long_names), 2, figsize=(13, 4 * len(long_names)), squeeze=False)
        for row, name in enumerate(long_names):
            for col, metric in enumerate(('loss', 'acc')):
                ax = axes[row, col]
                for split, color in (('train', 'tab:blue'), ('val', 'tab:orange')):
                    curve(ax, baseline_groups.get(name, []), f'{split}_{metric}', split.title(), color)
                finish_axes(ax, 'Loss' if metric == 'loss' else 'Accuracy (%)', name)
        save_figure(fig, 'fig_curves_plain_e60.png', written)

    plain = [run for run in runs['baselines'] if run['name'].endswith('_plain')
             and run.get('split') == 'holdout' and run.get('train', {}).get('n_epochs') == 15]
    if any(not run['metrics'].empty for run in plain):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        for name, members in groups(plain).items():
            curve(axes[0], members, 'val_acc', name)
            curve(axes[1], members, 'val_loss', name)
        finish_axes(axes[0], 'Validation accuracy (%)', '15-epoch plain baselines')
        finish_axes(axes[1], 'Validation loss', '15-epoch plain baselines')
        save_figure(fig, 'fig_curves_plain15.png', written)

    if any(not run['metrics'].empty for run in runs['cv']):
        fig, ax = plt.subplots(figsize=(11, 6))
        for name, members in groups(runs['cv']).items():
            curve(ax, members, 'val_acc', name)
        finish_axes(ax, 'Validation accuracy (%)', '5-fold CV learning curves')
        save_figure(fig, 'fig_cv_curves.png', written)


def plot_grid(rows, learning_rates, weight_decays, chosen, written):
    if not any(row['mean_pct'] is not None for row in rows):
        return
    values = np.array([[next(row['mean_pct'] for row in rows if row['learning_rate'] == lr
                             and row['weight_decay'] == wd) for wd in weight_decays]
                       for lr in learning_rates], dtype=float)
    fig, ax = plt.subplots(figsize=(8, 6))
    artist = ax.imshow(np.ma.masked_invalid(values), cmap='Blues')
    ax.set_xticks(range(len(weight_decays)), [f'{wd:g}' for wd in weight_decays])
    ax.set_yticks(range(len(learning_rates)), [f'{lr:g}' for lr in learning_rates])
    ax.set(xlabel='Weight decay', ylabel='Learning rate', title='Recipe grid: mean final validation accuracy (%)')
    midpoint = (np.nanmin(values) + np.nanmax(values)) / 2
    for i, lr in enumerate(learning_rates):
        for j, wd in enumerate(weight_decays):
            value = values[i, j]
            ax.text(j, i, f'{value:.2f}' if np.isfinite(value) else 'N/A', ha='center', va='center',
                    color='white' if np.isfinite(value) and value > midpoint else 'black')
            if chosen and chosen.get('learning_rate') == lr and chosen.get('weight_decay') == wd:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor='crimson', linewidth=3))
    fig.colorbar(artist, ax=ax, label='Validation accuracy (%)', fraction=0.046, pad=0.04)
    save_figure(fig, 'fig_recipe_grid.png', written)


def plot_confusions(confusions, written):
    for result in confusions:
        values, names = np.array(result['row_normalised_pct']), result['class_names']
        fig, ax = plt.subplots(figsize=(11, 9))
        artist = ax.imshow(values, cmap='Blues', vmin=0, vmax=100)
        ax.set_xticks(range(len(names)), names, rotation=45, ha='right')
        ax.set_yticks(range(len(names)), names)
        ax.set(xlabel='Predicted class', ylabel='True class', title=f'{result["name"]}: out-of-fold confusion (%)')
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f'{values[i, j]:.1f}', ha='center', va='center', fontsize=8,
                        color='white' if values[i, j] > 55 else 'black')
        fig.colorbar(artist, ax=ax, label='Row percentage', fraction=0.046, pad=0.04)
        save_figure(fig, f'fig_confusion_{result["name"]}.png', written)


def formatted(value, digits=2):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return 'N/A'
    return f'{value:.{digits}f}'


def table(rows, columns):
    """Preformat numeric columns independently, retaining numbers in the JSON tables."""
    display = [{label: formatted(row.get(key), digits) if digits is not None else
                (row[key] if row.get(key) is not None else 'N/A')
                for key, label, digits in columns} for row in rows]
    return markdown_table(pd.DataFrame(display), floatfmt='{:.2f}')


def figure_link(filename, written):
    if output_path(filename) in written:
        return f'\n![{filename[:-4]}]({filename})\n'
    return f'\nFigure `{filename}` not available yet.\n'


def write_report(summary, written):
    lines = ['# Stage 2 baseline results', '', '## Completeness', '',
             table(summary['completeness'], [('stage', 'Stage', None), ('planned', 'Planned', None),
                                              ('completed', 'Completed', None)]), '']
    for row in summary['completeness']:
        missing = (', '.join(f'`{run_id}`' for run_id in row['missing_run_ids']) or 'none'
                   if row['planned'] is not None else 'unknown (planned list not available yet)')
        lines.append(f'- {row["stage"]} missing run IDs: {missing}.')
    lines += ['', *summary['input_notes'], '',
              'Completion means summary.json exists. Counts refer to the saved planned lists when available; '
              'a missing list has an unknown planned count. Only readable completed summaries enter statistics.', '',
              'Accuracies are percentages; gaps are percentage points. All standard deviations use ddof=1 '
              '(N/A for a single seed or fold). Missing metric values are N/A; means use available values. '
              'Curve bands show the minimum and maximum at each observed epoch, without interpolation.', '',
              '## Hold-out baselines', '']
    rows = summary['holdout_baselines']
    lines.append(table(rows, [
        ('name', 'Config', None), ('params', 'Params', None), ('seeds_completed', 'Seeds completed', None),
        ('mean_pct', 'Final val acc mean (%)', 2), ('std_pct', 'Std (%)', 2), ('min_pct', 'Min (%)', 2),
        ('max_pct', 'Max (%)', 2), ('best_val_acc_mean_pct', 'Best val acc mean (%)', 2),
        ('best_epoch_mean', 'Best epoch mean', 2), ('final_train_acc_mean_pct', 'Final train acc mean (%)', 2),
        ('generalisation_gap_mean_pp', 'Gap mean (pp)', 2), ('final_val_loss_mean', 'Final val loss mean', 4),
        ('min_val_loss_epoch_mean', 'Min val loss epoch mean', 2), ('time_per_epoch_s_mean', 'Time/epoch (s)', 2),
    ]) if rows else 'Not available yet: no completed baseline runs.')
    lines.append(figure_link('fig_curves_plain15.png', written))

    lines += ['## Recipe grid', '']
    grid = summary['recipe_grid']
    if any(row['seeds_completed'] for row in grid):
        grid_rows = []
        for lr in summary['recipe_learning_rates']:
            row = {'Learning rate': f'{lr:g}'}
            for wd in summary['recipe_weight_decays']:
                cell = next(cell for cell in grid if cell['learning_rate'] == lr and cell['weight_decay'] == wd)
                row[f'WD {wd:g}'] = (f'{formatted(cell["mean_pct"])} ± {formatted(cell["std_pct"])}'
                                      if cell['seeds_completed'] else 'N/A')
            grid_rows.append(row)
        lines.append(markdown_table(pd.DataFrame(grid_rows), floatfmt='{:.2f}'))
        missing_cells = [f'lr={cell["learning_rate"]:g}, wd={cell["weight_decay"]:g}'
                         for cell in grid if not cell['seeds_completed']]
        if missing_cells:
            lines += ['', 'Grid cells not available yet: ' + '; '.join(missing_cells) + '.']
    else:
        lines.append('Not available yet: no completed recipe runs.')
    chosen = summary['chosen_recipe']
    if chosen:
        lines += ['', f'Chosen pair: learning rate {chosen["learning_rate"]:g}, '
                  f'weight decay {chosen["weight_decay"]:g}; grid_edges: {chosen.get("grid_edges", [])}.']
    else:
        lines += ['', 'Chosen recipe not available yet: standard_recipe.json is missing or unreadable.']
    lines.append(figure_link('fig_recipe_grid.png', written))

    lines += ['## Overfitting (60-epoch plain runs)', '']
    rows = summary['overfitting']
    display = []
    for row in rows:
        per_seed = '; '.join(f'seed {seed["seed"]}: {formatted(seed["min_val_loss_epoch"], 0)}'
                             for seed in row['per_seed'])
        display.append(dict(row, min_epochs_per_seed=per_seed))
    lines.append(table(display, [
        ('name', 'Config', None), ('min_val_loss_epoch_mean', 'Min val loss epoch mean', 2),
        ('min_epochs_per_seed', 'Min val loss epoch per seed', None), ('min_val_loss_mean', 'Min val loss mean', 4),
        ('last_val_loss_mean', 'Last val loss mean', 4), ('val_acc_e15_pct_mean', 'Val acc e15 (%)', 2),
        ('val_acc_e30_pct_mean', 'Val acc e30 (%)', 2), ('val_acc_e60_pct_mean', 'Val acc e60 (%)', 2),
        ('train_acc_e60_pct_mean', 'Train acc e60 (%)', 2),
    ]) if rows else 'Not available yet: no completed 60-epoch plain runs.')
    lines.append(figure_link('fig_curves_plain_e60.png', written))

    lines += ['## 5-fold CV', '']
    rows = summary['cv']
    display = [dict(row, fold_values='; '.join(f'fold {fold["fold"]}: {formatted(fold["final_val_acc_pct"])}'
                                              for fold in row['per_fold'])) for row in rows]
    lines.append(table(display, [
        ('name', 'Config', None), ('params', 'Params', None), ('folds_completed', 'Folds completed', None),
        ('mean_pct', 'Mean (%)', 2), ('std_pct', 'Std (%)', 2), ('min_pct', 'Min (%)', 2), ('max_pct', 'Max (%)', 2),
        ('fold_values', 'Per-fold final val acc (%)', None),
    ]) if rows else 'Not available yet: no completed CV runs.')
    for row in rows:
        if row['folds_completed'] < 5:
            lines += ['', f'{row["name"]}: full 5-fold CV results not available yet ({row["folds_completed"]}/5).']
    lines.append(figure_link('fig_cv_curves.png', written))

    lines += ['## Per-class accuracy', '', *summary['oof_notes'], '']
    rows = summary['per_class_accuracy_pct']
    if rows:
        columns = [('class_name', 'Class', None)] + [(name, name, 2) for name in rows[0] if name != 'class_name']
        lines += ['Out-of-fold recall (%) over all 60,000 training images; Overall is image-weighted accuracy.', '',
                  table(rows, columns)]
    else:
        lines.append('Not available yet: complete, valid 5-fold out-of-fold predictions are required.')
    for result in summary['confusions']:
        name = result['name']
        pairs = [pair for pair in summary['top_confusions'] if pair['name'] == name]
        lines += ['', f'### {name}: eight most frequent off-diagonal pairs', '', table(pairs, [
            ('true_class', 'True class', None), ('predicted_class', 'Predicted class', None), ('count', 'Count', None),
        ]), figure_link(f'fig_confusion_{name}.png', written)]
    path = output_path('stage2_results.md')
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')
    written.append(path)


def clean_numbers(value):
    """JSON null represents unavailable numbers, including pandas/numpy NaNs."""
    if isinstance(value, dict):
        return {key: clean_numbers(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_numbers(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    runs, specs, completeness, notes = load_inputs()
    chosen = read_json(output_path('standard_recipe.json'))
    grid, learning_rates, weight_decays = recipe_table(runs['recipe'], specs)
    per_class, pairs, confusions, oof_notes = out_of_fold(runs['cv'], specs)
    summary = clean_numbers({
        'accuracy_unit': 'percent', 'std_ddof': 1, 'completeness': completeness,
        'missing_runs': [{'stage': row['stage'], 'run_ids': row['missing_run_ids']} for row in completeness],
        'holdout_baselines': baseline_table(runs['baselines']), 'recipe_grid': grid,
        'recipe_learning_rates': learning_rates, 'recipe_weight_decays': weight_decays,
        'chosen_recipe': chosen, 'overfitting': overfitting_table(runs['baselines']), 'cv': cv_table(runs['cv']),
        'per_class_accuracy_pct': per_class, 'top_confusions': pairs, 'confusions': confusions,
        'input_notes': notes, 'oof_notes': oof_notes,
    })
    written = []
    plot_curves(runs, specs, written)
    plot_grid(grid, learning_rates, weight_decays, chosen, written)
    plot_confusions(confusions, written)
    write_report(summary, written)
    path = output_path('stage2_summary.json')
    write_json(path, summary)
    written.append(path)
    for path in written:
        print(path)


if __name__ == '__main__':
    main()
