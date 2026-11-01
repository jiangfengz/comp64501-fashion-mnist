"""Report stage 4 from saved manifests, summaries, metrics and hold-out predictions.

Run from the repository root with .venv\\Scripts\\python -m experiments.stage4_report.
All generated files stay in logs/pipelines/stage4_recipe/. Missing inputs are normal
while the pipeline is running; only readable completed summaries enter statistics.
Search runs reused by confirmation belong to both stages and are counted once in time.
"""

import json
import math
import os
import struct

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.aggregate import markdown_table
from experiments.common import PIPELINES_DIR, REPO_ROOT, RUNS_DIR, now_iso, read_json, write_json
from experiments import stage4_space as space


PLAN = 'stage4_recipe'
SEARCH_STAGES = tuple(f'search{i}' for i in range(5))
STAGES = SEARCH_STAGES + ('confirm', 'ablation', 'long', 'report')
OUTPUT_DIR = os.path.join(PIPELINES_DIR, PLAN)
RUN_DIR = os.path.join(RUNS_DIR, PLAN)
CANDS = tuple(space.CANDIDATES)
CAND_NAMES = {'mbv2': 'MobileNetV2', 'ghost': 'GhostNet', 'shuffle': 'ShuffleNetV2'}
FAMILY_TO_CAND = {model['arch']: cand for cand, model in space.CANDIDATES.items()}
COLORS = {'mbv2': '#1f77b4', 'ghost': '#ff7f0e', 'shuffle': '#2ca02c'}
CLASS_NAMES = ('T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot')
UNCONDITIONAL = tuple(key for key in space.RECIPE_KEYS if key not in ('lr', 'weight_decay'))
CATEGORICAL = ('optimizer', 'batch_size', 'scheduler', 'crop_padding', 'hflip', 'auto', 'mix', 'ema')
# Fixed search-space ranges give comparable equal-width bins across candidates,
# including when Optuna is unavailable. These are the ranges in stage4_space.
BIN_RANGES = {'label_smoothing': (0.0, 0.15), 'erasing': (0.0, 0.5), 'dropout': (0.0, 0.3)}


def output_path(filename):
    return os.path.join(OUTPUT_DIR, filename)


def mapping(value):
    return value if isinstance(value, dict) else {}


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


def integer(value):
    value = number(value)
    return int(value) if value is not None and value.is_integer() else None


def finite_values(values):
    return np.array([value for value in map(number, values) if value is not None], dtype=float)


def average(values):
    values = finite_values(values)
    return float(values.mean()) if values.size else None


def accuracy_stats(values):
    values = finite_values(values) * 100
    return {'mean_pct': float(values.mean()) if values.size else None,
            'std_pct': float(values.std(ddof=1)) if values.size > 1 else None,
            'n': int(values.size)}


def scaled(value):
    value = number(value)
    return value * 100 if value is not None else None


def difference(left, right):
    left, right = number(left), number(right)
    return left - right if left is not None and right is not None else None


def recipe_metadata(value, fallback=None):
    """Do not silently fill missing recipe choices with baseline defaults."""
    value, fallback = mapping(value), mapping(fallback)
    try:
        raw = {key: value[key] for key in space.RECIPE_KEYS}
        numeric = ('lr', 'weight_decay', 'batch_size', 'crop_padding',
                   'label_smoothing', 'erasing', 'dropout')
        if any(number(raw[key]) is None for key in numeric):
            raise ValueError('non-finite recipe value')
        if any(not isinstance(raw[key], bool) for key in ('hflip', 'ema')):
            raise ValueError('invalid boolean recipe value')
        recipe = space.normalise(raw)
        return recipe, space.recipe_id(recipe), space.describe(recipe)
    except (KeyError, TypeError, ValueError, OverflowError):
        rid = fallback.get('recipe_id')
        return {}, str(rid) if rid is not None else None, str(fallback.get('desc') or 'Unknown recipe')


def candidate(value):
    tags = mapping(value.get('tags'))
    cand = tags.get('cand', value.get('cand'))
    if isinstance(cand, str) and cand in CANDS:
        return cand
    family = tags.get('family', value.get('family', mapping(value.get('model')).get('arch')))
    return FAMILY_TO_CAND.get(family) if isinstance(family, str) else None


def merge_spec(first, second):
    merged = dict(first, **second)
    for key in ('tags', 'model', 'train'):
        merged[key] = dict(mapping(first.get(key)), **mapping(second.get(key)))
    return merged


def usable(run):
    return run['completed'] and number(run.get('final_val_acc')) is not None


def load_inputs():
    notes, manifests, stage_ids, specs, memberships = [], {}, {}, {}, {}
    for index, stage in enumerate(STAGES):
        filename = f'stage{index}_{stage}_runs.json'
        planned = load_json(output_path(filename))
        if not isinstance(planned, list):
            planned = None
            notes.append(f'{stage}: planned run list not available yet ({filename}).')
        manifests[stage], stage_ids[stage] = planned, []
        for spec in planned or []:
            if not isinstance(spec, dict) or not isinstance(spec.get('run_id'), str) or not spec['run_id']:
                notes.append(f'{filename}: invalid run spec skipped.')
                continue
            run_id = spec['run_id']
            if run_id not in stage_ids[stage]:
                stage_ids[stage].append(run_id)
            memberships.setdefault(run_id, set()).add(stage)
            specs[run_id] = merge_spec(specs.get(run_id, {}), spec)
    planned_ids = set(specs)
    planned_by_stage = {stage: set(ids) for stage, ids in stage_ids.items()}
    try:
        directories = sorted(os.listdir(RUN_DIR)) if os.path.isdir(RUN_DIR) else []
    except OSError as error:
        notes.append(f'Run directory cannot be listed ({error}).')
        directories = []
    for run_id in directories:
        directory = os.path.join(RUN_DIR, run_id)
        if run_id in specs or not os.path.isdir(directory):
            continue
        config = load_json(os.path.join(directory, 'config.json'))
        if isinstance(config, dict) or os.path.isfile(os.path.join(directory, 'summary.json')):
            specs[run_id] = mapping(config)

    records, completed_ids = {}, set()
    for run_id, spec in specs.items():
        directory = os.path.join(RUN_DIR, run_id)
        path = os.path.join(directory, 'summary.json')
        if os.path.isfile(path):
            completed_ids.add(run_id)
        summary = load_json(path)
        completed = isinstance(summary, dict)
        if run_id in completed_ids and not completed:
            notes.append(f'{run_id}: unreadable summary.json excluded from statistics.')
        run = merge_spec(spec, mapping(summary))
        tags = run['tags']
        recipe, rid, desc = recipe_metadata(tags.get('recipe'), tags)
        run.update(run_id=run_id, directory=directory, completed=completed, cand=candidate(run),
                   recipe=recipe, recipe_id=rid, desc=desc, seed=integer(run.get('seed')),
                   epochs=integer(tags.get('epochs', run['train'].get('n_epochs', run.get('n_epochs')))))
        run['name'] = str(run.get('name') or run_id.split('__')[0])
        if run_id not in memberships:
            stage = tags.get('stage')
            if isinstance(stage, str) and stage in stage_ids:
                stage_ids[stage].append(run_id)
                memberships[run_id] = {stage}
                notes.append(f'{run_id}: recovered from its run folder outside the available manifests ({stage}).')
            else:
                memberships[run_id] = set()
                notes.append(f'{run_id}: stage unknown; included only in overall statistics.')
        run['stages'] = [stage for stage in STAGES if stage in memberships[run_id]]
        if not recipe:
            notes.append(f'{run_id}: recipe tags missing or invalid; recipe analysis may be unavailable.')
        if completed and not usable(run):
            notes.append(f'{run_id}: final_val_acc missing or non-finite; excluded from accuracy statistics.')
        records[run_id] = run

    accounting = []
    for stage in STAGES:
        ids, known = planned_by_stage[stage], manifests[stage] is not None
        extras = set(stage_ids[stage]) - ids
        accounting.append({'stage': stage, 'planned': len(ids) if known else None,
                           'completed': len(ids & completed_ids) if known else None,
                           'readable_completed': sum(records[rid]['completed'] for rid in ids) if known else None,
                           'missing': len(ids - completed_ids) if known else None,
                           'missing_run_ids': sorted(ids - completed_ids) if known else None,
                           'unplanned_completed_run_ids': sorted(extras & completed_ids)})
    return {'records': records, 'stage_ids': stage_ids, 'accounting': accounting,
            'planned_ids': planned_ids, 'completed_ids': completed_ids, 'notes': notes}


def stage_runs(data, stages):
    """One record per run ID, available to every stage whose manifest references it."""
    ids = dict.fromkeys(rid for stage in stages for rid in data['stage_ids'][stage])
    return [data['records'][rid] for rid in ids]


def search_tables(data):
    summary, trials = [], []
    runs = stage_runs(data, SEARCH_STAGES)
    for cand in CANDS:
        members = [run for run in runs if run['cand'] == cand and run['seed'] == 0 and run['epochs'] == 60]
        mine = []
        for index, run in enumerate(members, 1):
            mine.append({'cand': cand, 'trial': index, 'run_id': run['run_id'],
                         'trial_round': integer(run['tags'].get('trial_round')), 'recipe': run['recipe'],
                         'recipe_id': run['recipe_id'], 'desc': run['desc'],
                         'baseline': bool(run['recipe'] and run['recipe'] == space.normalise(space.BASELINE)),
                         'completed': run['completed'],
                         'acc_pct': scaled(run.get('final_val_acc')) if usable(run) else None})
        ranked = sorted([row for row in mine if row['acc_pct'] is not None],
                        key=lambda row: (-row['acc_pct'], row['recipe_id'] or row['run_id']))
        ranks = {row['run_id']: rank for rank, row in enumerate(ranked, 1)}
        for row in mine:
            row['rank'] = ranks.get(row['run_id'])
        baseline = next((row for row in mine if row['baseline'] and row['acc_pct'] is not None), None)
        summary.append({'cand': cand, 'n_trials': len(mine), 'n_completed': len(ranked),
                        'n_unfinished_or_invalid': len(mine) - len(ranked),
                        'best_pct': ranked[0]['acc_pct'] if ranked else None,
                        'baseline_seed0_pct': baseline['acc_pct'] if baseline else None,
                        'top10': ranked[:10]})
        trials.extend(mine)
    return summary, trials


def importance_tables(trials, notes):
    importances, correlations = [], []
    for cand in CANDS:
        done = [row for row in trials if row['cand'] == cand and row['acc_pct'] is not None and row['recipe']]
        for optimizer in ('adamw', 'sgd'):
            members = [row for row in done if row['recipe']['optimizer'] == optimizer]
            for choice in ('lr', 'weight_decay'):
                pairs = [(math.log10(value), row['acc_pct']) for row in members
                         if (value := number(row['recipe'].get(choice))) is not None and value > 0]
                rho = None
                if len(pairs) >= 5:
                    x, y = np.asarray(pairs, dtype=float).T
                    # Pearson correlation of average ranks is Spearman's rho, with ties handled.
                    xr, yr = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
                    if np.ptp(xr) > 0 and np.ptp(yr) > 0:
                        rho = number(np.corrcoef(xr, yr)[0, 1])
                    else:
                        notes.append(f'{cand}/{optimizer}: {choice} Spearman correlation undefined (constant ranks).')
                else:
                    notes.append(f'{cand}/{optimizer}: {choice} Spearman correlation skipped ({len(pairs)} < 5 trials).')
                correlations.append({'cand': cand, 'optimizer': optimizer, 'choice': choice,
                                     'transform': 'log10', 'n': len(pairs), 'spearman_rho': rho})
        if len(done) < 10:
            notes.append(f'{cand}: fANOVA skipped ({len(done)} < 10 completed seed-0 search trials).')
            continue
        try:
            import optuna

            dists = space.distributions()
            study = optuna.create_study(direction='maximize')
            params_list = [space.to_optuna(row['recipe']) for row in done]
            common = set.intersection(*(set(params) for params in params_list))
            names = [key for key in UNCONDITIONAL if key in common]
            if not names:
                raise ValueError('no unconditional parameters shared by every trial')
            for row, params in zip(done, params_list):
                study.add_trial(optuna.trial.create_trial(params=params,
                                distributions={key: dists[key] for key in params}, value=row['acc_pct'] / 100))
            values = optuna.importance.get_param_importances(
                study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=0), params=names)
            if not values or any(number(value) is None for value in values.values()):
                raise ValueError('fANOVA returned no finite importances')
            importances.extend({'cand': cand, 'param': key, 'importance_pct': float(value) * 100,
                                'n_trials': len(done)} for key, value in values.items())
        except Exception as error:
            # Optuna / sklearn may be absent, or the observed space may be degenerate mid-run.
            notes.append(f'{cand}: fANOVA not available ({type(error).__name__}: {error}).')
    return importances, correlations


def marginal_tables(trials):
    done = [row for row in trials if row['acc_pct'] is not None and row['recipe']]
    rows = []
    for choice in CATEGORICAL:
        values = {json.dumps(row['recipe'][choice], sort_keys=True): row['recipe'][choice] for row in done}
        for value in sorted(values.values(), key=lambda item: (number(item) is None,
                                                               number(item) if number(item) is not None else str(item))):
            for cand in CANDS:
                members = [row for row in done if row['cand'] == cand and row['recipe'][choice] == value]
                rows.append({'cand': cand, 'choice': choice, 'kind': 'categorical', 'value': value,
                             'mean_pct': average(row['acc_pct'] for row in members), 'n': len(members)})
    for choice, (low, high) in BIN_RANGES.items():
        edges = np.linspace(low, high, 4)
        for index in range(3):
            lower, upper = float(edges[index]), float(edges[index + 1])
            label = f'[{lower:.3g}, {upper:.3g}' + (']' if index == 2 else ')')
            for cand in CANDS:
                members = [row for row in done if row['cand'] == cand
                           and lower <= row['recipe'][choice]
                           and (row['recipe'][choice] <= upper if index == 2 else row['recipe'][choice] < upper)]
                rows.append({'cand': cand, 'choice': choice, 'kind': 'continuous_bin', 'value': label,
                             'lower': lower, 'upper': upper, 'upper_inclusive': index == 2,
                             'mean_pct': average(row['acc_pct'] for row in members), 'n': len(members)})
    return rows


def accuracy_order(row):
    mean = number(row.get('mean_pct'))
    return (-(mean if mean is not None else -1), row.get('name') or '')


def configuration_rows(runs, notes, ablation=False):
    grouped = {}
    for run in runs:
        if run['cand'] not in CANDS:
            continue
        key = (run['cand'], run['recipe_id'] or run['name'], run['epochs'])
        if ablation:
            key += (str(run['tags'].get('ablated') or 'unknown'), str(run['tags'].get('ablation_of') or ''))
        grouped.setdefault(key, []).append(run)
    rows = []
    for members in grouped.values():
        first = members[0]
        by_seed = {}
        for run in members:
            if usable(run) and run['seed'] in (0, 1, 2):
                by_seed.setdefault(str(run['seed']), []).append(run)
        seeds = {seed: group[0] for seed, group in by_seed.items() if len(group) == 1}
        if any(len(group) != 1 for group in by_seed.values()):
            notes.append(f'{first["name"]}: duplicate seed results are ambiguous and excluded.')
        stats = accuracy_stats(run['final_val_acc'] for run in seeds.values())
        train = accuracy_stats(run.get('final_train_acc') for run in seeds.values())
        rows.append({'cand': first['cand'], 'name': first['name'], 'recipe': first['recipe'],
                     'recipe_id': first['recipe_id'], 'desc': first['desc'], 'epochs': first['epochs'],
                     'params': average(run.get('params') for run in members if run['completed']), **stats,
                     'seeds': sorted(seeds), 'seed_accs_pct': {seed: scaled(run['final_val_acc']) for seed, run in seeds.items()},
                     'seed_run_ids': {seed: run['run_id'] for seed, run in seeds.items()},
                     'run_ids': [run['run_id'] for run in members],
                     'complete_3_seeds': set(seeds) == {'0', '1', '2'},
                     'final_train_acc_mean_pct': train['mean_pct'], 'n_train': train['n'],
                     'train_val_gap_pp': difference(train['mean_pct'], stats['mean_pct']),
                     'baseline': bool(first['recipe'] and first['recipe'] == space.normalise(space.BASELINE)),
                     'ablated': first['tags'].get('ablated'), 'ablation_of': first['tags'].get('ablation_of'),
                     'source': 'summary.json'})
    return rows


def decision_rows(decision, key):
    rows = decision.get(key, []) if isinstance(decision, dict) else decision
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def saved_configuration(saved, source):
    recipe, rid, desc = recipe_metadata(saved.get('recipe'), saved)
    accs = mapping(saved.get('accs'))
    seeds = {str(integer(seed)): value for seed, value in accs.items()
             if integer(seed) in (0, 1, 2) and number(value) is not None}
    stats = accuracy_stats(seeds.values())
    if not accs:
        # The plan normally saves accs; accept older decisions which kept only aggregates.
        stats = {'mean_pct': scaled(saved.get('mean')), 'std_pct': scaled(saved.get('std')),
                 'n': integer(saved.get('n_seeds')) or 0}
        if stats['n'] < 2:
            stats['std_pct'] = None
        if stats['n'] == 0 or stats['mean_pct'] is None:
            stats = {'mean_pct': None, 'std_pct': None, 'n': 0}
    return {'cand': candidate(saved), 'name': str(saved.get('name') or rid or 'Unknown configuration'),
            'recipe': recipe, 'recipe_id': rid, 'desc': desc, 'epochs': integer(saved.get('epochs')),
            'params': number(saved.get('params')), **stats, 'seeds': sorted(seeds),
            'seed_accs_pct': {seed: scaled(value) for seed, value in seeds.items()},
            'seed_run_ids': {}, 'run_ids': [],
            'complete_3_seeds': set(seeds) == {'0', '1', '2'} if accs else stats['n'] == 3,
            'final_train_acc_mean_pct': None, 'n_train': 0, 'train_val_gap_pp': None,
            'baseline': bool(recipe and recipe == space.normalise(space.BASELINE)), 'source': source}


def same_configuration(left, right):
    same_recipe = (left.get('recipe_id') == right.get('recipe_id') if left.get('recipe_id') and right.get('recipe_id')
                   else left.get('name') == right.get('name'))
    return left.get('cand') == right.get('cand') and left.get('epochs') == right.get('epochs') and same_recipe


def confirm_tables(data, decisions):
    notes = data['notes']
    rows = configuration_rows(stage_runs(data, ['confirm']), notes)
    selected = {}
    decision = mapping(decisions.get('recipes'))
    saved_rows = [(saved, True) for saved in decision_rows(decision, 'ranking')]
    saved_rows += [(saved, False) for saved in mapping(decision.get('baseline')).values() if isinstance(saved, dict)]
    for saved, is_selected in saved_rows:
        record = saved_configuration(saved, 'recipes.json')
        if record['cand'] not in CANDS:
            notes.append('recipes.json: entry without a recognised candidate skipped.')
            continue
        found = next((row for row in rows if same_configuration(row, record)), None)
        if found is None:
            rows.append(record)
            found = record
            notes.append(f'{record["name"]}: confirm statistics recovered from recipes.json; run summaries unavailable.')
        if is_selected:
            selected.setdefault(record['cand'], found)
    gains = []
    for cand in CANDS:
        mine = sorted([row for row in rows if row['cand'] == cand],
                      key=lambda row: (not row['complete_3_seeds'], *accuracy_order(row)))
        rank = 0
        for row in mine:
            if row['complete_3_seeds']:
                rank += 1
            row['rank'] = rank if row['complete_3_seeds'] else None
            row['selected'] = row is selected.get(cand)
        baseline = next((row for row in mine if row['baseline']), {})
        best = selected.get(cand, {})
        gains.append({'cand': cand, 'selected_recipe_id': best.get('recipe_id'),
                      'selected_mean_pct': best.get('mean_pct'), 'baseline_mean_pct': baseline.get('mean_pct'),
                      'gain_over_baseline_pp': difference(best.get('mean_pct'), baseline.get('mean_pct')),
                      'selected_n': best.get('n', 0), 'baseline_n': baseline.get('n', 0)})
    rows.sort(key=lambda row: (CANDS.index(row['cand']), not row['complete_3_seeds'], *accuracy_order(row)))
    return rows, selected, gains


def stage3_reference(notes):
    # Deliberately independent of OUTPUT_DIR: a dry-run folder is not the stage-3 pipeline.
    path = os.path.join(PIPELINES_DIR, 'stage3_arch', 'candidates.json')
    saved = load_json(path)
    references = []
    for cand in CANDS:
        match = next((row for row in decision_rows(saved, 'candidates') if candidate(row) == cand), {})
        accs = match.get('accs', {})
        if isinstance(accs, dict):
            seeds = {str(integer(seed)): value for seed, value in accs.items() if integer(seed) in (0, 1, 2)}
        elif isinstance(accs, list):
            seeds = {str(seed): value for seed, value in enumerate(accs[:3])}
        else:
            seeds = {}
        stats = accuracy_stats(seeds.values())
        references.append({'cand': cand, 'epochs': 30, 'name': match.get('name'),
                           'params': number(match.get('params')), **stats,
                           'seed_accs_pct': {seed: scaled(value) for seed, value in seeds.items()},
                           'source': path})
        if stats['n'] < 3:
            notes.append(f'{cand}: stage-3 30-epoch reference has {stats["n"]}/3 usable seed accuracies in {path}.')
    return references


def ablation_tables(data, confirmed, selected):
    variants = configuration_rows(stage_runs(data, ['ablation']), data['notes'], ablation=True)
    rows, bases = [], {}
    if not variants and selected:
        base = sorted(selected.values(), key=accuracy_order)[0]
        rows.append(dict(base, role='full', ablated='full recipe', difference_to_full_pp=0.0 if base['n'] else None,
                         difference_std_pp=0.0 if base['n'] > 1 else None, difference_n=base['n']))
        data['notes'].append('Ablation variants not available yet, or the selected recipe has no active components to ablate.')
    for variant in variants:
        base = next((row for row in confirmed if row['cand'] == variant['cand']
                     and row['name'] == variant['ablation_of']), None)
        base = base or selected.get(variant['cand'])
        key = (variant['cand'], variant['ablation_of'] or (base or {}).get('name'))
        if key not in bases:
            bases[key] = base
            if base:
                rows.append(dict(base, role='full', ablated='full recipe', difference_to_full_pp=0.0 if base['n'] else None,
                                 difference_std_pp=0.0 if base['n'] > 1 else None, difference_n=base['n']))
            else:
                data['notes'].append(f'{variant["name"]}: full recipe confirm result not available yet.')
        base_accs = mapping((base or {}).get('seed_accs_pct'))
        deltas = [value - base_accs[seed] for seed, value in variant['seed_accs_pct'].items() if seed in base_accs]
        values = finite_values(deltas)
        rows.append(dict(variant, role='variant',
                         difference_to_full_pp=difference(variant['mean_pct'], (base or {}).get('mean_pct')),
                         difference_std_pp=float(values.std(ddof=1)) if values.size > 1 else None,
                         difference_n=int(values.size)))
    return rows


def long_tables(data, confirmed, selected, handoff_saved):
    configs = confirmed + configuration_rows(stage_runs(data, ['long']), data['notes'])
    handoff_decisions = [saved_configuration(row, 'handoff.json') for row in decision_rows(handoff_saved, 'candidates')]
    targets = dict(selected)
    for cand in CANDS:
        if cand in targets:
            continue
        target = next((row for row in handoff_decisions if row['cand'] == cand), None)
        if target is None:
            options = {row['recipe_id']: row for row in configs if row['cand'] == cand
                       and row['epochs'] in (120, 200) and row['recipe_id']}
            target = next(iter(options.values())) if len(options) == 1 else None
        if target is not None:
            targets[cand] = target
            data['notes'].append(f'{cand}: recipes.json choice unavailable; long-training recipe recovered from later inputs.')
    rows = []
    for cand in CANDS:
        target = targets.get(cand, {})
        mine = []
        for epochs in (60, 120, 200):
            row = next((row for row in configs if row['cand'] == cand and row['epochs'] == epochs
                        and target.get('recipe_id') and row['recipe_id'] == target['recipe_id']), None)
            if row is None:
                saved = next((row for row in handoff_decisions if row['cand'] == cand and row['epochs'] == epochs
                              and target.get('recipe_id') == row['recipe_id']), None)
                row = saved or {'cand': cand, 'epochs': epochs, 'recipe_id': target.get('recipe_id'),
                                'name': '', 'mean_pct': None, 'std_pct': None, 'n': 0, 'complete_3_seeds': False,
                                'final_train_acc_mean_pct': None, 'n_train': 0, 'train_val_gap_pp': None}
            mine.append(dict(row, best=False))
        eligible = sorted([row for row in mine if row['complete_3_seeds'] and row['mean_pct'] is not None],
                          key=lambda row: (-row['mean_pct'], row['epochs']))
        if eligible:
            eligible[0]['best'] = True
        rows.extend(mine)
    handoff = []
    for saved in handoff_decisions:
        if saved['cand'] not in CANDS:
            data['notes'].append('handoff.json: entry without a recognised candidate skipped.')
            continue
        actual = next((row for row in configs if same_configuration(row, saved)), None)
        row = dict(actual or saved)
        row['selection_source'] = 'handoff.json'
        if actual is None:
            data['notes'].append(f'{saved["name"]}: handoff statistics recovered from handoff.json; run summaries unavailable.')
        handoff.append(row)
    return rows, handoff


def matching_runs(data, config):
    return [run for run in data['records'].values() if run['cand'] == config['cand']
            and run['recipe_id'] == config.get('recipe_id') and config.get('recipe_id')
            and run['epochs'] == config.get('epochs') and run['seed'] in (0, 1, 2)]


def load_holdout_labels(notes):
    raw_path = os.path.join(REPO_ROOT, 'data', 'FashionMNIST', 'raw', 'train-labels-idx1-ubyte')
    try:
        with open(raw_path, 'rb') as handle:
            header = handle.read(8)
            if len(header) != 8:
                raise ValueError('incomplete idx1 header')
            magic, count = struct.unpack('>II', header)
            labels = np.frombuffer(handle.read(), dtype=np.uint8).astype(np.int64)
        if magic != 2049 or count != 60_000 or labels.shape != (count,):
            raise ValueError('expected an idx1 file with 60,000 labels')
        if np.any(labels >= len(CLASS_NAMES)):
            raise ValueError('label outside 0..9')
    except (OSError, ValueError) as raw_error:
        try:
            from torchvision.datasets import FashionMNIST

            dataset = FashionMNIST(root='./data', train=True, download=False)
            labels = np.asarray(dataset.targets, dtype=np.int64)
            if labels.shape != (60_000,) or np.any((labels < 0) | (labels >= len(CLASS_NAMES))):
                raise ValueError('expected 60,000 labels in 0..9')
        except Exception as error:
            notes.append(f'Per-class recall skipped: raw labels unavailable ({raw_error}); '
                         f'torchvision fallback unavailable ({type(error).__name__}: {error}).')
            return None
    try:
        from experiments.splits import get_indices

        _, val_idx = get_indices('holdout', None, labels=labels)
        if (val_idx.ndim != 1 or not len(val_idx) or len(np.unique(val_idx)) != len(val_idx)
                or np.any((val_idx < 0) | (val_idx >= len(labels)))):
            raise ValueError('invalid or empty hold-out indices')
        return labels[val_idx]
    except Exception as error:
        notes.append(f'Per-class recall skipped: hold-out split unavailable ({type(error).__name__}: {error}).')
        return None


def recall_tables(data, handoff):
    notes, groups = data['notes'], []
    if not handoff:
        notes.append('Per-class recall: handoff configurations not available yet.')
        return [], []
    for config in handoff:
        runs = [run for run in matching_runs(data, config) if run['completed']]
        by_seed = {}
        for run in runs:
            by_seed.setdefault(run['seed'], []).append(run)
        eligible = []
        for seed in (0, 1, 2):
            group = by_seed.get(seed, [])
            if len(group) != 1:
                notes.append(f'{config["name"]}: recall seed {seed} unavailable or ambiguous.')
            elif not os.path.isfile(os.path.join(group[0]['directory'], 'val_predictions.npy')):
                notes.append(f'{group[0]["run_id"]}: val_predictions.npy not available yet.')
            else:
                eligible.append(group[0])
        groups.append((config, eligible))
    if not any(runs for _, runs in groups):
        return [], []
    labels = load_holdout_labels(notes)
    if labels is None:
        return [], []
    details, class_rows = [], []
    counts = [int(np.sum(labels == index)) for index in range(len(CLASS_NAMES))]
    for config, runs in groups:
        seed_recalls = {}
        for run in runs:
            try:
                predictions = np.load(os.path.join(run['directory'], 'val_predictions.npy'), allow_pickle=False)
                if predictions.shape != labels.shape or not np.issubdtype(predictions.dtype, np.integer):
                    raise ValueError('incorrect prediction shape or dtype')
                if np.any((predictions < 0) | (predictions >= len(CLASS_NAMES))):
                    raise ValueError('prediction outside 0..9')
                seed_recalls[str(run['seed'])] = [float(np.mean(predictions[labels == index] == index) * 100)
                                                 if counts[index] else None for index in range(len(CLASS_NAMES))]
            except Exception as error:
                notes.append(f'{run["run_id"]}: per-class recall unavailable ({type(error).__name__}: {error}).')
        recalls = [average(values[index] for values in seed_recalls.values()) for index in range(len(CLASS_NAMES))]
        details.append({'cand': config['cand'], 'recipe_id': config['recipe_id'], 'epochs': config['epochs'],
                        'n_seeds': len(seed_recalls), 'recall_pct': recalls, 'seed_recalls_pct': seed_recalls})
    for index, label in enumerate(CLASS_NAMES):
        class_rows.append({'class_name': label, 'n_images': counts[index],
                           **{row['cand']: row['recall_pct'][index] for row in details}})
    return class_rows, details


def curve_tables(data, handoff):
    rows = []
    if not handoff:
        data['notes'].append('Learning curves: handoff configurations not available yet.')
        return rows
    for config in handoff:
        for epochs in (60, 120, 200):
            target = dict(config, epochs=epochs)
            runs = [run for run in matching_runs(data, target) if run['seed'] == 0]
            if len(runs) != 1:
                data['notes'].append(f'{config["cand"]}/{epochs} epochs: seed-0 curve run unavailable or ambiguous.')
                continue
            run = runs[0]
            try:
                metrics = pd.read_csv(os.path.join(run['directory'], 'metrics.csv'))
                if 'epoch' not in metrics:
                    raise ValueError('epoch column missing')
                metrics = metrics.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
                metrics = metrics.dropna(subset=['epoch']).sort_values('epoch').drop_duplicates('epoch', keep='last')
                if metrics.empty:
                    raise ValueError('no finite epoch rows')
                columns = [col for col in ('train_acc', 'val_acc', 'val_acc_raw') if col in metrics]
                if not columns or not metrics[columns].notna().any().any():
                    raise ValueError('no usable accuracy columns')
                for col in ('train_acc', 'val_acc'):
                    if col not in metrics or not metrics[col].notna().any():
                        data['notes'].append(f'{run["run_id"]}: {col} curve unavailable.')
                points = [{'epoch': float(row['epoch']),
                           **{f'{col}_pct': scaled(row.get(col)) for col in ('train_acc', 'val_acc', 'val_acc_raw')}}
                          for _, row in metrics.iterrows()]
                rows.append({'cand': config['cand'], 'recipe_id': config['recipe_id'], 'epochs': epochs,
                             'handoff_epochs': config['epochs'], 'run_id': run['run_id'],
                             'completed': run['completed'], 'ema': bool(run['recipe'].get('ema')), 'points': points})
            except Exception as error:
                data['notes'].append(f'{run["run_id"]}: metrics unavailable ({type(error).__name__}: {error}).')
    return rows


def time_tables(data):
    runs = [run for run in data['records'].values() if run['completed']]
    durations = finite_values(run.get('train_time_s') for run in runs)
    durations = durations[durations >= 0]
    rows = []
    for cand in CANDS:
        members = [run for run in runs if run['cand'] == cand]
        times = finite_values(run.get('time_per_epoch_s') for run in members)
        times = times[times >= 0]
        rows.append({'cand': cand, 'n_completed': len(members), 'n_time': int(times.size),
                     'mean_time_per_epoch_s': float(times.mean()) if times.size else None})
        if len(times) < len(members):
            data['notes'].append(f'{cand}: per-epoch timing covers {len(times)}/{len(members)} completed runs.')
    if len(durations) < len(runs):
        data['notes'].append(f'Total training time covers {len(durations)}/{len(runs)} readable completed runs; '
                             'other train_time_s values are missing or invalid.')
    return {'total_training_hours': float(durations.sum() / 3600) if durations.size else None,
            'n_timed_runs': int(durations.size), 'n_completed_runs': len(runs), 'per_candidate': rows}


def decorate(ax, xlabel, ylabel, title):
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:.2f}'))
    ax.grid(alpha=0.2)


def plot_search(trials):
    if not any(row['acc_pct'] is not None for row in trials):
        return None
    fig, axes = plt.subplots(1, len(CANDS), figsize=(17, 5), squeeze=False)
    for ax, cand in zip(axes[0], CANDS):
        mine = [row for row in trials if row['cand'] == cand and row['acc_pct'] is not None]
        if mine:
            x, y = [row['trial'] for row in mine], [row['acc_pct'] for row in mine]
            ax.scatter(x, y, color=COLORS[cand], alpha=0.6, s=23, label='Seed 0')
            ax.plot(x, np.maximum.accumulate(y), color=COLORS[cand], linewidth=1.7, label='Running best')
            base = [row for row in mine if row['baseline']]
            if base:
                ax.scatter([row['trial'] for row in base], [row['acc_pct'] for row in base],
                           marker='*', s=190, facecolors='none', edgecolors=COLORS[cand],
                           linewidths=1.8, label='Stage-3 recipe', zorder=5)
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, 'No completed trials yet', ha='center', transform=ax.transAxes)
        decorate(ax, 'Planned trial number', 'Final validation accuracy (%)', CAND_NAMES[cand])
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    return fig


def plot_importance(rows):
    if not rows:
        return None
    fig, axes = plt.subplots(1, len(CANDS), figsize=(17, 6), squeeze=False)
    for ax, cand in zip(axes[0], CANDS):
        mine = sorted([row for row in rows if row['cand'] == cand], key=lambda row: row['importance_pct'])
        if mine:
            ax.barh([row['param'] for row in mine], [row['importance_pct'] for row in mine], color=COLORS[cand])
        else:
            ax.text(0.5, 0.5, 'fANOVA unavailable', ha='center', transform=ax.transAxes)
        ax.set(xlabel='fANOVA importance (%)', title=CAND_NAMES[cand])
        ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:.2f}'))
        ax.grid(axis='x', alpha=0.2)
    return fig


def plot_hparams(trials):
    done = [row for row in trials if row['acc_pct'] is not None and row['recipe']]
    if not done:
        return None
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    choices = ('lr', 'weight_decay', 'label_smoothing', 'erasing', 'dropout')
    markers = {'adamw': 'o', 'sgd': '^'}
    y = [row['acc_pct'] for row in done]
    lower, upper = float(np.percentile(y, 25)) - 1, max(y) + 0.3
    for ax, choice in zip(axes.flat, choices):
        for cand in CANDS:
            for optimizer, marker in markers.items():
                members = [row for row in done if row['cand'] == cand and row['recipe']['optimizer'] == optimizer
                           and number(row['recipe'].get(choice)) is not None
                           and (choice not in ('lr', 'weight_decay') or row['recipe'][choice] > 0)]
                x = [row['recipe'][choice] for row in members]
                if choice in ('lr', 'weight_decay'):
                    x = np.log10(x)
                ax.scatter(x, [row['acc_pct'] for row in members], color=COLORS[cand], marker=marker, s=26, alpha=0.65)
        xlabel = f'log10({choice})' if choice in ('lr', 'weight_decay') else choice.replace('_', ' ')
        decorate(ax, xlabel, 'Final validation accuracy (%)', xlabel)
        ax.set_ylim(lower, upper)
    legend = axes.flat[-1]
    legend.axis('off')
    for cand in CANDS:
        legend.scatter([], [], color=COLORS[cand], label=CAND_NAMES[cand])
    for optimizer, marker in markers.items():
        legend.scatter([], [], color='gray', marker=marker, label=optimizer)
    legend.legend(loc='center', frameon=False, fontsize=12)
    return fig


def plot_ablation(rows):
    variants = [row for row in rows if row['role'] == 'variant' and row['difference_to_full_pp'] is not None]
    if not variants:
        return None
    fig, ax = plt.subplots(figsize=(10, max(4, 0.5 * len(variants) + 1.5)))
    positions = np.arange(len(variants))
    ax.barh(positions, [row['difference_to_full_pp'] for row in variants],
            color=[COLORS[row['cand']] for row in variants], alpha=0.8)
    for index, row in enumerate(variants):
        if row['difference_std_pp'] is not None:
            ax.errorbar(row['difference_to_full_pp'], index, xerr=row['difference_std_pp'],
                        color=COLORS[row['cand']], capsize=4, fmt='none')
    ax.set_yticks(positions, [f'{row["cand"]}: off {row["ablated"]} (n={row["n"]})' for row in variants])
    ax.invert_yaxis()
    ax.axvspan(-0.2, 0.2, color='gray', alpha=0.1, label='About seed noise')
    ax.axvline(0, color='gray', linewidth=1)
    ax.set(xlabel='Validation difference to full recipe (points)', title='Ablation: mean difference; bars = paired-seed std')
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:.2f}'))
    ax.grid(axis='x', alpha=0.2)
    ax.legend(fontsize=9)
    return fig


def plot_epochs(rows, reference):
    if not any(row.get('mean_pct') is not None for row in rows + reference):
        return None
    fig, ax = plt.subplots(figsize=(11, 6))
    for cand in CANDS:
        mine = sorted([row for row in rows if row['cand'] == cand and row['mean_pct'] is not None],
                      key=lambda row: row['epochs'])
        if mine:
            ax.plot([row['epochs'] for row in mine], [row['mean_pct'] for row in mine],
                    color=COLORS[cand], marker='o', label=CAND_NAMES[cand])
        for row in mine:
            if row['std_pct'] is not None:
                ax.errorbar(row['epochs'], row['mean_pct'], yerr=row['std_pct'], color=COLORS[cand], capsize=4, fmt='none')
            ax.annotate(f'n={row["n"]}', (row['epochs'], row['mean_pct']), xytext=(4, 6), textcoords='offset points', fontsize=8)
            if row.get('best'):
                ax.scatter([row['epochs']], [row['mean_pct']], facecolors='none', edgecolors=COLORS[cand], s=150, linewidths=1.6)
        ref = next((row for row in reference if row['cand'] == cand and row['mean_pct'] is not None), None)
        if ref:
            ax.errorbar(30, ref['mean_pct'], yerr=ref['std_pct'], color=COLORS[cand], marker='D',
                        capsize=4, linestyle='none', label=f'{CAND_NAMES[cand]}: stage 3')
    ax.set_xticks([30, 60, 120, 200])
    decorate(ax, 'Training epochs', 'Final validation accuracy (%)', 'Epoch budgets: mean +/- sample seed std')
    ax.legend(fontsize=9, ncol=2)
    return fig


def plot_curves(rows):
    if not rows:
        return None
    fig, axes = plt.subplots(1, len(CANDS), figsize=(19, 6), squeeze=False)
    alphas = {60: 0.45, 120: 0.7, 200: 1.0}
    for ax, cand in zip(axes[0], CANDS):
        mine = [row for row in rows if row['cand'] == cand]
        for row in mine:
            for metric, style, label in (('val_acc_pct', '-', 'val'), ('train_acc_pct', '--', 'train')):
                points = [point for point in row['points'] if point[metric] is not None]
                if points:
                    ax.plot([point['epoch'] for point in points], [point[metric] for point in points],
                            linestyle=style, color=COLORS[cand], alpha=alphas[row['epochs']],
                            label=f'{row["epochs"]} ep: {label}', linewidth=1.2)
            if row['ema'] and row['epochs'] == row['handoff_epochs']:
                raw = [point for point in row['points'] if point['val_acc_raw_pct'] is not None]
                if raw:
                    ax.plot([point['epoch'] for point in raw], [point['val_acc_raw_pct'] for point in raw],
                            linestyle=':', color=COLORS[cand], linewidth=1, label=f'{row["epochs"]} ep: val raw')
        if mine:
            ax.legend(fontsize=8, ncol=2, loc='lower right')
        else:
            ax.text(0.5, 0.5, 'Curves unavailable', ha='center', transform=ax.transAxes)
        decorate(ax, 'Absolute epoch (seed 0)', 'Accuracy (%)', CAND_NAMES[cand])
    return fig


def write_figures(tables, notes):
    written = []
    plots = [('fig_search_progress.png', lambda: plot_search(tables['search_trials'])),
             ('fig_importance.png', lambda: plot_importance(tables['importance'])),
             ('fig_hparams.png', lambda: plot_hparams(tables['search_trials'])),
             ('fig_ablation.png', lambda: plot_ablation(tables['ablation'])),
             ('fig_epochs.png', lambda: plot_epochs(tables['long_training'], tables['stage3_reference'])),
             ('fig_curves.png', lambda: plot_curves(tables['curves']))]
    for filename, plot in plots:
        fig = None
        previous = set(plt.get_fignums())
        try:
            fig = plot()
            if fig is None:
                notes.append(f'{filename}: skipped because usable inputs are not available yet.')
                continue
            fig.tight_layout()
            fig.savefig(output_path(filename), dpi=150, bbox_inches='tight')
            written.append(filename)
        except Exception as error:
            notes.append(f'{filename}: could not be generated ({type(error).__name__}: {error}).')
        finally:
            if fig is not None:
                plt.close(fig)
            for figure_number in set(plt.get_fignums()) - previous:
                plt.close(figure_number)
    return written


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
            elif key == 'cand':
                value = CAND_NAMES.get(value, value)
            elif digits is not None:
                value = formatted(value, digits)
            elif value is None:
                value = 'N/A'
            cells[label] = str(value).replace('|', '&#124;').replace('\n', ' ')
        display.append(cells)
    # aggregate.markdown_table uses literal backslash-n separators in this repo.
    return markdown_table(pd.DataFrame(display), floatfmt='{:.2f}').replace('\\n', '\n')


def figure_link(filename, written):
    if filename in written:
        return f'![{filename[:-4].replace("_", " ")}]({filename})'
    return f'Figure `{filename}` not available yet.'


def heading(title, explanation):
    return [f'## {title}', '', explanation, '']


def marginal_display(rows, choice):
    grouped = {}
    for row in rows:
        if row['choice'] != choice:
            continue
        value = row['value']
        label = str(value).lower() if isinstance(value, bool) else str(value)
        display = grouped.setdefault(label, {'value': label})
        display[row['cand']] = f'{formatted(row["mean_pct"])} (n={row["n"]})'
    return list(grouped.values())


def write_report(tables, written):
    lines = ['# Stage 4: training recipe experiment', '', f'Generated: {tables["generated_at"]}.', '',
             f'{tables["planned_completed_runs"]}/{tables["planned_runs"]} unique planned runs have summary.json. '
             f'{tables["readable_completed_runs"]} completed summaries are readable, including recovered runs. '
             'Validation results use final_val_acc, in percent with two decimals. Gaps are percentage points. '
             'Std is the sample standard deviation (ddof=1); n < 2 has no std. '
             'Means with fewer than three seeds are provisional. N/A means unavailable. '
             'Numeric records are in [stage4_tables.json](stage4_tables.json).', '']
    lines += heading('Run accounting', 'A reused seed-0 search run counts in both search and confirm. '
                     'Overall run totals and training time count each run ID once. Completion here means '
                     'summary.json exists; unreadable summaries do not enter statistics. Unavailable manifests have N/A counts.')
    lines += [markdown(tables['run_accounting'], [('stage', 'Stage', None), ('planned', 'Planned', None),
              ('completed', 'Completed', None), ('readable_completed', 'Readable', None), ('missing', 'Missing', None)]), '']
    for row in tables['run_accounting']:
        missing = row['missing_run_ids']
        text = 'manifest unavailable' if missing is None else (', '.join(f'`{rid}`' for rid in missing) or 'none')
        lines.append(f'- {row["stage"]} missing run IDs: {text}.')
        if row['unplanned_completed_run_ids']:
            lines.append(f'- {row["stage"]} completed outside available manifests: ' +
                         ', '.join(f'`{rid}`' for rid in row['unplanned_completed_run_ids']) + '.')
    lines += ['']
    lines += heading('Search', 'Seed-0 trials at 60 epochs in search0 through search4. '
                     'Trial numbers follow manifest order, including unfinished trials.')
    lines += [markdown(tables['search'], [('cand', 'Candidate', None), ('n_trials', 'Trials', None),
              ('n_completed', 'Usable completed', None), ('best_pct', 'Best seed-0 (%)', 2),
              ('baseline_seed0_pct', 'Stage-3 recipe seed-0 (%)', 2)]), '',
              figure_link('fig_search_progress.png', written), '', figure_link('fig_hparams.png', written), '',
              'The hyperparameter scatter plots clip low outliers below the 25th percentile minus 1 point.', '']
    for search in tables['search']:
        lines += [f'### {CAND_NAMES[search["cand"]]}: top 10 trials', '',
                  markdown(search['top10'], [('rank', 'Rank', None), ('acc_pct', 'Final val (%)', 2),
                  ('desc', 'Recipe', None), ('recipe_id', 'Recipe ID', None)]), '']

    lines += heading('Hyperparameter importance', 'fANOVA uses completed seed-0 search trials, with at least '
                     '10 trials per candidate, a rebuilt Optuna study and evaluator seed 0. Only choices present '
                     'in every trial enter importance. Conditional lr and weight decay are assessed separately '
                     'within each optimiser using Spearman correlation of their log10 values with accuracy (n >= 5).')
    lines += [markdown(tables['importance'], [('cand', 'Candidate', None), ('param', 'Parameter', None),
              ('importance_pct', 'fANOVA importance (%)', 2), ('n_trials', 'Trials', None)]), '',
              figure_link('fig_importance.png', written), '',
              markdown(tables['correlations'], [('cand', 'Candidate', None), ('optimizer', 'Optimiser', None),
              ('choice', 'Choice (log10)', None), ('spearman_rho', 'Spearman rho', 2), ('n', 'Trials', None)]), '']

    lines += heading('Marginal effects', 'These are confounded observational averages over TPE trials, '
                     'not controlled comparisons. Cells show mean seed-0 validation accuracy (%) and count. '
                     'Continuous choices use three equal-width bins over their search-space ranges; '
                     'only the last bin includes its upper edge.')
    for choice in CATEGORICAL + tuple(BIN_RANGES):
        lines += [f'### {choice}', '', markdown(marginal_display(tables['marginals'], choice),
                  [('value', 'Value / bin', None)] + [(cand, CAND_NAMES[cand] + ' (%)', None) for cand in CANDS]), '']

    lines += heading('Confirm', 'Every planned confirmation recipe is shown. Results use seeds 0, 1 and 2; '
                     'only complete three-seed results receive a rank. Bold marks the saved per-candidate choice '
                     'from recipes.json. Gains compare that recipe with the stage-3 recipe rerun at 60 epochs.')
    display = []
    for row in tables['confirm']:
        view = dict(row, accuracy=mean_std(row), baseline_text='yes' if row['baseline'] else 'no')
        # Pre-format cells so both the recipe and its accuracy visibly mark the saved choice.
        view['acc_text'] = f'**{mean_std(row)}**' if row.get('selected') else mean_std(row)
        view['desc_text'] = f'**{row["desc"]}**' if row.get('selected') else row['desc']
        display.append(view)
    lines += [markdown(display, [('cand', 'Candidate', None), ('rank', 'Rank', None),
              ('desc_text', 'Recipe', None), ('recipe_id', 'Recipe ID', None), ('acc_text', 'Val mean +/- std (%)', None),
              ('n', 'n seeds', None), ('baseline_text', 'Stage-3 recipe', None)]), '',
              markdown(tables['confirm_gains'], [('cand', 'Candidate', None), ('selected_mean_pct', 'Selected at 60 (%)', 2),
              ('selected_n', 'n selected', None), ('baseline_mean_pct', 'Stage-3 recipe at 60 (%)', 2),
              ('baseline_n', 'n baseline', None), ('gain_over_baseline_pp', 'Gain (points)', 2)]), '',
              '### Stage-3 30-epoch reference', '',
              'The same models under the stage-3 recipe, recomputed from the three accs in the real '
              'logs/pipelines/stage3_arch/candidates.json. These are hold-out seed results.', '',
              markdown(tables['stage3_reference'], [('cand', 'Candidate', None), ('epochs', 'Epochs', None),
              ('accuracy', 'Val mean +/- std (%)', None), ('n', 'n seeds', None)]), '']

    lines += heading('Ablation', 'The full recipe uses its three-seed confirm result. Each variant switches off '
                     'the tagged component. Differences under about 0.20 points are within seed noise. '
                     'Error bars are sample std of matched-seed differences, available with at least two pairs; '
                     'the displayed difference is variant mean minus full mean.')
    lines += [markdown(tables['ablation'], [('cand', 'Candidate', None), ('ablated', 'Component off', None),
              ('accuracy', 'Val mean +/- std (%)', None), ('n', 'n seeds', None),
              ('difference_to_full_pp', 'Difference to full (points)', 2),
              ('difference_std_pp', 'Paired difference std (points)', 2), ('difference_n', 'n pairs', None)]), '',
              figure_link('fig_ablation.png', written), '']

    lines += heading('Long training', 'The selected recipe is compared at 60, 120 and 200 epochs. '
                     'Bold marks the epoch count with the highest complete three-seed mean (ties favour fewer epochs). '
                     'Final train accuracy is measured on augmented images. Its mean uses available train values '
                     'from the validation seeds; the train minus validation gap can be negative under augmentation. '
                     'The 30-epoch diamond in the figure uses the stage-3 recipe.')
    display = [dict(row, epochs_text=f'**{row["epochs"]}**' if row['best'] else str(row['epochs']))
               for row in tables['long_training']]
    lines += [markdown(display, [('cand', 'Candidate', None), ('epochs_text', 'Epochs', None),
              ('accuracy', 'Val mean +/- std (%)', None), ('n', 'n val seeds', None),
              ('final_train_acc_mean_pct', 'Final train (%)', 2), ('n_train', 'n train seeds', None),
              ('train_val_gap_pp', 'Train minus val (points)', 2)]), '', figure_link('fig_epochs.png', written), '',
              '### Handoff', '', 'Saved configurations from handoff.json, with current run statistics when available.', '',
              markdown(tables['handoff'], [('cand', 'Candidate', None), ('epochs', 'Epochs', None),
              ('accuracy', 'Val mean +/- std (%)', None), ('n', 'n seeds', None),
              ('desc', 'Recipe', None), ('params', 'Params', 0)]), '', figure_link('fig_curves.png', written), '',
              'Curves use seed 0 of each handoff recipe at each available epoch budget. Solid lines show '
              'validation accuracy (EMA when enabled); dashed lines show augmented train accuracy. '
              'A dotted raw validation curve is shown for the selected EMA epoch budget when available. '
              'Opacity increases with epoch budget. Raw validation values are also kept in the JSON curves.', '']

    lines += heading('Per-class recall', 'Recall on the hold-out validation images is computed separately '
                     'from each available seed prediction file, then averaged over seeds for each handoff configuration. '
                     'Labels come from the raw training idx1 file or a local torchvision dataset; no download is attempted.')
    lines += [markdown(tables['recall_configurations'], [('cand', 'Candidate', None), ('epochs', 'Epochs', None),
              ('recipe_id', 'Recipe ID', None), ('n_seeds', 'n prediction seeds', None)]), '',
              markdown(tables['per_class_recall_pct'], [('class_name', 'Class', None), ('n_images', 'Images', None)] +
              [(cand, CAND_NAMES[cand] + ' (%)', 2) for cand in CANDS]), '']

    time = tables['time']
    lines += heading('Time', f'Total training time: {formatted(time["total_training_hours"])} hours from '
                     f'{time["n_timed_runs"]}/{time["n_completed_runs"]} readable completed runs. '
                     'This sums run training times, including concurrent runs; it is not wall-clock duration. '
                     'Per-epoch means give each available run one observation.')
    lines += [markdown(time['per_candidate'], [('cand', 'Candidate', None), ('n_completed', 'Completed runs', None),
              ('mean_time_per_epoch_s', 'Mean seconds / epoch', 2), ('n_time', 'n timed runs', None)]), '']
    lines += heading('Notes', 'Missing, invalid or incomplete inputs are listed here. Figures link only to files '
                     'successfully generated by this invocation.')
    lines += [f'- {note}' for note in tables['notes']] or ['No missing inputs.']
    with open(output_path('stage4_results.md'), 'w', encoding='utf-8') as handle:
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
    # Explicit overrides support experiments.dry_run; each call resets the defaults.
    global OUTPUT_DIR, RUN_DIR
    OUTPUT_DIR = os.fspath(pipeline_dir) if pipeline_dir is not None else os.path.join(PIPELINES_DIR, PLAN)
    RUN_DIR = os.fspath(runs_dir) if runs_dir is not None else os.path.join(RUNS_DIR, PLAN)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data = load_inputs()
    decisions = {name: load_json(output_path(f'{name}.json')) for name in ('search_summary', 'recipes', 'handoff')}
    for name, value in decisions.items():
        if not isinstance(value, dict):
            data['notes'].append(f'{name}.json not available yet or invalid.')
    search, trials = search_tables(data)
    importance, correlations = importance_tables(trials, data['notes'])
    confirmed, selected, gains = confirm_tables(data, decisions)
    reference = stage3_reference(data['notes'])
    ablation = ablation_tables(data, confirmed, selected)
    long, handoff = long_tables(data, confirmed, selected, decisions.get('handoff'))
    recalls, recall_configs = recall_tables(data, handoff)
    curves = curve_tables(data, handoff)
    timing = time_tables(data)
    tables = {'generated_at': now_iso(), 'accuracy_unit': 'percent', 'gap_unit': 'percentage_points',
              'std_ddof': 1, 'importance_unit': 'percent', 'correlation_unit': 'dimensionless',
              'planned_runs': len(data['planned_ids']), 'completed_runs': len(data['completed_ids']),
              'planned_completed_runs': len(data['planned_ids'] & data['completed_ids']),
              'readable_completed_runs': sum(run['completed'] for run in data['records'].values()),
              'missing_run_ids': sorted(data['planned_ids'] - data['completed_ids']),
              'decision_availability': {name: isinstance(value, dict) for name, value in decisions.items()},
              'run_accounting': data['accounting'], 'search': search, 'search_trials': trials,
              'importance': importance, 'correlations': correlations, 'marginals': marginal_tables(trials),
              'confirm': confirmed, 'confirm_gains': gains, 'stage3_reference': reference,
              'ablation': ablation, 'long_training': long, 'handoff': handoff,
              'per_class_recall_pct': recalls, 'recall_configurations': recall_configs,
              'curves': curves, 'time': timing}
    written = write_figures(tables, data['notes'])
    tables['figures'] = written
    tables['notes'] = list(dict.fromkeys(data['notes']))
    tables = clean_numbers(tables)
    write_json(output_path('stage4_tables.json'), tables)
    write_report(tables, written)
    for filename in ['stage4_results.md', 'stage4_tables.json'] + written:
        print(output_path(filename))


if __name__ == '__main__':
    main()
