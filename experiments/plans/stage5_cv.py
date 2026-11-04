"""
Stage 5: 5-fold cross-validation of stage 4's best recipes, then the final choice of model and recipe.

Stage 4 compared recipes on the one hold-out split it also tuned them on, so its numbers are optimistic and could not
separate the three models (95.55-95.66 %). This stage scores them on the 5 independent folds instead.

- 'cv' (seed 0, 5 folds, 25 runs): stage 4's three handoff configurations at their chosen lengths, plus two simpler,
  mid-range recipes at 120 epochs, which only get chosen if they tie.
- 'seeds' (seeds 1 and 2, 5 folds, 20 runs): the two best means of 'cv' again, to check that the gap is not luck.
- decision (written to final_config.json, automatic, rules below).
- 'report': extra evaluation of the saved weights (float32 as the marker runs it, and flip averaging at inference; no
  training), tables and figures (experiments/posthoc_eval.py, experiments/stage5_report.py).

EMA stays on in every run: it does not affect training (the update only reads the weights), and the raw weights are
evaluated too (final_val_acc_raw), so one run gives both answers. Whether the final model keeps EMA is decided from these
pairs, with no extra training.

Decision rules, fixed before any result was seen:
1. Rank by the 5-fold mean of final_val_acc. The two best go to 'seeds'.
2. After 'seeds' compare the two on the mean over folds and seeds. A tie is a gap smaller than one standard deviation of
   the per-fold paired differences (folds are shared, so fold difficulty is not noise between the configurations; the
   plain fold std of about 0.3 points would call almost anything a tie). A tie goes to the earlier one in SIMPLICITY.
3. EMA is kept only if its mean gain over the winner's 15 pairs exceeds one standard deviation of those pairs.
4. The final number of epochs is the length that was cross-validated. The lengths were compared in stage 4 (60 / 120 /
   200 epochs, 3 seeds, hold-out); curves under a OneCycle or cosine schedule cannot pick a length, because stopping
   early is a different schedule from training for fewer epochs. The report shows the curves to check the end is flat.
"""
import numpy as np

from experiments import stage4_space as space
from experiments.common import venv_python
from experiments.pipeline import Pause, Stage, make_run

PLAN = 'stage5_cv'

FOLDS = range(5)
SEEDS_EXTRA = (1, 2)
SEEDS = (0, *SEEDS_EXTRA)

# Literal copies from stage 4, so this plan does not depend on later edits of its files; ids are checked below.
CONFIGS = [
    {'cand': 'ghost', 'epochs': 120, 'recipe_id': 'b8de1dae', 'source': 'stage 4 handoff',
     'recipe': {'optimizer': 'adamw', 'lr': 0.00308, 'weight_decay': 0.0955, 'batch_size': 64, 'scheduler': 'cosine',
                'label_smoothing': 0.022, 'crop_padding': 2, 'hflip': True, 'auto': 'none', 'erasing': 0.283,
                'mix': 'mixup', 'ema': True, 'dropout': 0.011}},
    {'cand': 'mbv2', 'epochs': 200, 'recipe_id': 'e3416c4c', 'source': 'stage 4 handoff',
     'recipe': {'optimizer': 'sgd', 'lr': 0.0204, 'weight_decay': 0.00195, 'batch_size': 128, 'scheduler': 'onecycle',
                'label_smoothing': 0.066, 'crop_padding': 2, 'hflip': True, 'auto': 'none', 'erasing': 0.262,
                'mix': 'none', 'ema': True, 'dropout': 0.121}},
    {'cand': 'shuffle', 'epochs': 200, 'recipe_id': 'b3a5f97b', 'source': 'stage 4 handoff',
     'recipe': {'optimizer': 'adamw', 'lr': 0.0142, 'weight_decay': 0.0225, 'batch_size': 128, 'scheduler': 'onecycle',
                'label_smoothing': 0.139, 'crop_padding': 2, 'hflip': True, 'auto': 'none', 'erasing': 0.367,
                'mix': 'none', 'ema': True, 'dropout': 0.025}},
    {'cand': 'ghost', 'epochs': 120, 'recipe_id': '2f852c3d', 'source': 'mid-range recipe from the stage 4 search',
     'recipe': {'optimizer': 'adamw', 'lr': 0.0173, 'weight_decay': 0.0144, 'batch_size': 128, 'scheduler': 'cosine',
                'label_smoothing': 0.013, 'crop_padding': 1, 'hflip': True, 'auto': 'none', 'erasing': 0.293,
                'mix': 'none', 'ema': True, 'dropout': 0.064}},
    {'cand': 'mbv2', 'epochs': 120, 'recipe_id': 'd863a9c0', 'source': "stage 4's hand-written 'modern' recipe",
     'recipe': {'optimizer': 'adamw', 'lr': 0.01, 'weight_decay': 0.005, 'batch_size': 128, 'scheduler': 'onecycle',
                'label_smoothing': 0.1, 'crop_padding': 2, 'hflip': True, 'auto': 'none', 'erasing': 0.25,
                'mix': 'none', 'ema': True, 'dropout': 0.0}},
]
for _c in CONFIGS:
    if space.recipe_id(_c['recipe']) != _c['recipe_id']:
        raise ValueError(f"Recipe {_c['recipe_id']} does not match its stage 4 id: {space.recipe_id(_c['recipe'])}")


def config_name(cfg):
    return space.run_name(cfg['cand'], cfg['recipe'], cfg['epochs'])


BY_NAME = {config_name(c): c for c in CONFIGS}

# Simplest and easiest to explain first, decided before the results: round numbers, a textbook model and no MixUp, then
# mid-range values, then the tuned recipes on the search-range edges, then MixUp with batch 64 on top of them.
SIMPLICITY = ['mbv2-d863a9c0_e120', 'ghost-2f852c3d_e120', 'mbv2-e3416c4c_e200', 'shuffle-b3a5f97b_e200',
              'ghost-b8de1dae_e120']
if set(SIMPLICITY) != set(BY_NAME):
    raise ValueError('SIMPLICITY must list every configuration exactly once')


def run_for(cfg, fold, seed, stage):
    recipe = space.normalise(cfg['recipe'])
    return make_run(config_name(cfg), space.to_model(cfg['cand'], recipe), space.to_train(cfg['cand'], recipe, cfg['epochs']),
                    split='cv', fold=fold, seed=seed, expected_minutes=space.expected_minutes(cfg['cand'], cfg['epochs']),
                    tags={'cand': cfg['cand'], 'family': space.CANDIDATES[cfg['cand']]['arch'], 'recipe': recipe,
                          'recipe_id': cfg['recipe_id'], 'epochs': cfg['epochs'], 'stage': stage,
                          'source': cfg['source'], 'desc': space.describe(recipe)})


def interleave(groups):
    """Round-robin over the configurations, so the runs sharing the GPU are usually different models (see stage 4)."""
    out = []
    for i in range(max((len(g) for g in groups), default=0)):
        out += [g[i] for g in groups if i < len(g)]
    return out


def results(ctx, stages):
    """{config name: {(fold, seed): summary}} of the completed runs of the given stages."""
    table = {}
    for stage in stages:
        for spec in ctx.specs(stage):
            summary = ctx.summary(spec)
            if summary is not None:
                table.setdefault(spec['name'], {})[(spec['fold'], spec['seed'])] = summary
    return table


def stats(values):
    values = np.array(values, dtype=float)
    return {'mean': float(values.mean()), 'std': float(values.std(ddof=1)) if len(values) > 1 else None}


def raw_acc(summary):
    raw = summary.get('final_val_acc_raw')
    return summary['final_val_acc'] if raw is None else raw


# ---- cv --------------------------------------------------------------------------------------------------------
def cv_runs(ctx):
    return interleave([[run_for(cfg, fold, 0, 'cv') for fold in FOLDS] for cfg in CONFIGS])


def pick_top2(ctx):
    table = results(ctx, ['cv'])
    ranking, excluded = [], []
    for name in BY_NAME:
        runs = table.get(name, {})
        if len(runs) < len(FOLDS):   # a mean over fewer folds is not comparable: the folds differ in difficulty
            excluded.append({'name': name, 'folds_done': len(runs)})
            continue
        accs = [runs[(fold, 0)]['final_val_acc'] for fold in FOLDS]
        ranking.append({'name': name, **stats(accs), 'per_fold': accs,
                        'mean_raw': float(np.mean([raw_acc(runs[(fold, 0)]) for fold in FOLDS])),
                        'params': runs[(0, 0)]['params'], 'desc': space.describe(BY_NAME[name]['recipe'])})
    ranking.sort(key=lambda r: (-r['mean'], SIMPLICITY.index(r['name'])))
    ctx.save_json('selection', {'rule': 'highest 5-fold mean of final_val_acc, seed 0; ties go to the simpler one',
                                'ranking': ranking, 'excluded': excluded, 'top2': [r['name'] for r in ranking[:2]]})
    for row in ranking:
        ctx.log(f"cv {row['name']}: {row['mean']:.4f} +/- {row['std']:.4f} ({row['desc']})")
    if excluded:
        ctx.log(f'cv: left out of the ranking for missing folds: {excluded}')
    if len(ranking) < 2:
        return Pause(f'only {len(ranking)} configuration(s) have all 5 folds; a person must look at the failed runs')
    return None


# ---- seeds -----------------------------------------------------------------------------------------------------
def seeds_runs(ctx):
    top2 = ctx.load_json('selection')['top2']
    return interleave([[run_for(BY_NAME[name], fold, seed, 'seeds') for seed in SEEDS_EXTRA for fold in FOLDS]
                       for name in top2])


def decide(ctx):
    top2 = ctx.load_json('selection')['top2']
    table = results(ctx, ['cv', 'seeds'])
    rows = {}
    for name in top2:
        runs = table.get(name, {})
        if len(runs) < len(FOLDS) * len(SEEDS):
            return Pause(f'{name} has {len(runs)} of {len(FOLDS) * len(SEEDS)} runs; a person must look at the failed runs')
        by_fold = [float(np.mean([runs[(fold, seed)]['final_val_acc'] for seed in SEEDS])) for fold in FOLDS]
        by_seed = [float(np.mean([runs[(fold, seed)]['final_val_acc'] for fold in FOLDS])) for seed in SEEDS]
        rows[name] = {'name': name, 'mean': float(np.mean(by_fold)), 'std_folds': stats(by_fold)['std'],
                      'std_seeds': stats(by_seed)['std'], 'per_fold': by_fold, 'per_seed': by_seed,
                      'params': runs[(0, 0)]['params'], 'desc': space.describe(BY_NAME[name]['recipe'])}
    first, second = sorted(rows.values(), key=lambda r: (-r['mean'], SIMPLICITY.index(r['name'])))
    diffs = np.array(first['per_fold']) - np.array(second['per_fold'])
    gap, paired_std = float(diffs.mean()), float(diffs.std(ddof=1))
    tie = gap < paired_std
    winner = min((first, second), key=lambda r: SIMPLICITY.index(r['name'])) if tie else first
    reason = (f'tie (gap {gap * 100:.3f} points < paired std {paired_std * 100:.3f}): the simpler one' if tie else
              f'highest mean (gap {gap * 100:.3f} points >= paired std {paired_std * 100:.3f})')

    # EMA: same training, two sets of weights, so these are exact pairs
    cfg, runs = BY_NAME[winner['name']], table[winner['name']]
    pairs = np.array([s['final_val_acc'] - raw_acc(s) for s in runs.values()])
    ema_gain, ema_std = float(pairs.mean()), float(pairs.std(ddof=1))
    keep_ema = ema_gain > ema_std
    recipe = space.normalise(dict(cfg['recipe'], ema=keep_ema))
    by_fold = [float(np.mean([(runs[(fold, seed)]['final_val_acc'] if keep_ema else raw_acc(runs[(fold, seed)]))
                              for seed in SEEDS])) for fold in FOLDS]
    ctx.save_json('final_config', {
        'rule': __doc__.split('Decision rules, fixed before any result was seen:')[1].strip(),
        'name': winner['name'], 'cand': cfg['cand'], 'epochs': cfg['epochs'], 'reason': reason,
        'recipe': recipe, 'desc': space.describe(recipe),
        'model': space.to_model(cfg['cand'], recipe), 'train': space.to_train(cfg['cand'], recipe, cfg['epochs']),
        'params': winner['params'],
        'cv': {'mean': float(np.mean(by_fold)), 'std_folds': stats(by_fold)['std'], 'per_fold': by_fold,
               'n_runs': len(runs), 'weights': 'EMA' if keep_ema else 'raw'},
        'comparison': {'first': first, 'second': second, 'gap': gap, 'paired_std': paired_std, 'tie': tie,
                       'per_fold_diffs': diffs.tolist()},
        'ema': {'keep': keep_ema, 'mean_gain': ema_gain, 'std': ema_std, 'n_pairs': int(len(pairs))},
    })
    ctx.log(f"FINAL {winner['name']}: {np.mean(by_fold):.4f} +/- {stats(by_fold)['std']:.4f} over folds, {reason}; "
            f"EMA {'kept' if keep_ema else 'dropped'} (gain {ema_gain * 100:+.3f} +/- {ema_std * 100:.3f} points)")
    return None


# ---- report ----------------------------------------------------------------------------------------------------
def report(ctx):
    # subprocesses: torch stays out of the orchestrator, and a report bug must not fail a finished pipeline
    for module, minutes in (('posthoc_eval', 30), ('stage5_report', 15)):
        code = ctx.run_command([venv_python(), '-m', f'experiments.{module}'], minutes * 60, module)
        ctx.log(f'{module}: exit code {code}' + ('' if code == 0 else
                f'; see logs/pipelines/{PLAN}/{module}.log, then rerun .venv\\Scripts\\python -m experiments.{module}'))


def stages():
    return [Stage('cv', runs=cv_runs, after=pick_top2, later_minutes=440),
            Stage('seeds', runs=seeds_runs, after=decide),
            Stage('report', runs=[], after=report)]
