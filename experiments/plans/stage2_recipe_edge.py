"""
Stage 2, follow-up: the recipe grid of stage2_baselines picked the largest learning rate it tried
(lr 1e-2, wd 5e-3, 92.51 % hold-out), so the best rate may lie above the grid. This plan extends it.

- 'edge' (hold-out, 2 seeds): the small CNN under the standard recipe at lr 2e-2 and 5e-2 x the same three
  weight decays; and the MLP-120 under the standard recipe at lr 1e-3 and 3e-3 (in stage2_baselines its
  standard-recipe CV used the CNN's lr 1e-2, which is far too high for the MLP), so that the MLP baseline
  also gets a fair standard-recipe number.
- after 'edge': the best (lr, wd) over the full 5 x 3 grid (both plans), saved as standard_recipe.json here,
  and the full grid as recipe_grid_full.md.
- 'cv': 5-fold CV of the new best pair, only if it differs from the pair already cross-validated in
  stage2_baselines; and of the better MLP pair.
"""
import os

import pandas as pd

from experiments.aggregate import markdown_table
from experiments.common import PIPELINES_DIR, RUNS_DIR, read_json
from experiments.pipeline import Stage, cv_runs, make_run
from experiments.plans.stage2_baselines import MODELS, WEIGHT_DECAYS, standard, standard_name

PLAN = 'stage2_recipe_edge'

CNN_RATES = (2e-2, 5e-2)
MLP_RATES = (1e-3, 3e-3)
MLP_WD = 5e-3
FIRST_CHOICE = os.path.join(PIPELINES_DIR, 'stage2_baselines', 'standard_recipe.json')


def edge_runs(ctx):
    runs = [make_run(standard_name('cnn16-32-64', lr, wd), MODELS['cnn16-32-64'], standard(lr, wd), split='holdout',
                     seed=s, expected_minutes=5, tags={'group': 'recipe', 'recipe': 'standard', 'lr': lr, 'wd': wd})
            for lr in CNN_RATES for wd in WEIGHT_DECAYS for s in (0, 1)]
    runs += [make_run(standard_name('mlp120', lr, MLP_WD), MODELS['mlp120'], standard(lr, MLP_WD), split='holdout',
                      seed=s, expected_minutes=5, tags={'group': 'mlp_recipe', 'recipe': 'standard', 'lr': lr,
                                                        'wd': MLP_WD})
             for lr in MLP_RATES for s in (0, 1)]
    return runs


def holdout_table(plan, prefix):
    rows = []
    for path in sorted(os.listdir(os.path.join(RUNS_DIR, plan))):
        summary = read_json(os.path.join(RUNS_DIR, plan, path, 'summary.json'))
        if summary and summary['split'] == 'holdout' and summary['name'].startswith(prefix):
            rows.append({'lr': summary['train']['learning_rate'], 'wd': summary['train']['weight_decay'],
                         'seed': summary['seed'], 'acc': summary['final_val_acc']})
    return pd.DataFrame(rows)


def pick(ctx):
    # automatic rule as in stage2_baselines: highest mean final hold-out val acc over 2 seeds, full grid
    cnn = pd.concat([holdout_table('stage2_baselines', 'cnn16-32-64_std_'), holdout_table(PLAN, 'cnn16-32-64_std_')])
    grid = cnn.groupby(['lr', 'wd']).acc.agg(['mean', 'std', 'count']).reset_index()
    best = grid.sort_values('mean', ascending=False).iloc[0]
    lr, wd = float(best['lr']), float(best['wd'])
    rates = sorted(grid.lr.unique())
    mlp = holdout_table(PLAN, 'mlp120_std_').groupby('lr').acc.agg(['mean', 'std', 'count']).reset_index()
    mlp_best = mlp.sort_values('mean', ascending=False).iloc[0]
    ctx.save_json('standard_recipe', {
        'rule': 'highest mean final hold-out val acc over 2 seeds, cnn16-32-64, lr {1e-3..5e-2} x wd {5e-4, 5e-3, 5e-2}',
        'learning_rate': lr, 'weight_decay': wd, 'train': standard(lr, wd),
        'best_mean': float(best['mean']), 'best_std': float(best['std']),
        'lr_at_edge': lr in (rates[0], rates[-1]), 'grid': grid.to_dict(orient='records'),
        'mlp_learning_rate': float(mlp_best['lr']), 'mlp_weight_decay': MLP_WD, 'mlp_grid': mlp.to_dict(orient='records')})
    table = grid.pivot(index='lr', columns='wd', values='mean') * 100
    table.index = [f'{v:g}' for v in table.index]
    lines = ['# Standard-recipe grid, cnn16-32-64 (hold-out, mean final val acc %, 2 seeds)', '',
             markdown_table(table.rename_axis('lr').reset_index().rename(columns=lambda c: c if c == 'lr' else f'wd {c:g}'),
                            floatfmt='{:.2f}'),
             '', f'Chosen: lr {lr:g}, wd {wd:g} ({best["mean"] * 100:.2f} +/- {best["std"] * 100:.2f}).', '',
             '# MLP-120, standard recipe (wd 5e-3)', '', markdown_table(mlp, floatfmt='{:.4f}')]
    with open(os.path.join(ctx.pipeline_dir, 'recipe_grid_full.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    ctx.log(f'standard recipe over the full grid: lr {lr:g}, wd {wd:g} ({best["mean"]:.4f}); '
            f'MLP best lr {mlp_best["lr"]:g} ({mlp_best["mean"]:.4f})')


def cv_stage_runs(ctx):
    chosen = ctx.load_json('standard_recipe')
    first = read_json(FIRST_CHOICE)
    lr, wd = chosen['learning_rate'], chosen['weight_decay']
    runs = []
    if (lr, wd) != (first['learning_rate'], first['weight_decay']):   # otherwise already cross-validated
        runs += cv_runs(standard_name('cnn16-32-64', lr, wd), MODELS['cnn16-32-64'], standard(lr, wd), seed=0,
                        expected_minutes=5, tags={'group': 'baseline', 'recipe': 'standard', 'lr': lr, 'wd': wd})
    mlp_lr = chosen['mlp_learning_rate']
    runs += cv_runs(standard_name('mlp120', mlp_lr, MLP_WD), MODELS['mlp120'], standard(mlp_lr, MLP_WD), seed=0,
                    expected_minutes=5, tags={'group': 'baseline', 'recipe': 'standard', 'lr': mlp_lr, 'wd': MLP_WD})
    return runs


def summarise_cv(ctx):
    table = ctx.cv_table('cv')
    ctx.save_json('cv_summary', table.reset_index().to_dict(orient='records'))
    ctx.log('CV summary:\n' + table.to_string())


def stages():
    return [Stage('edge', runs=edge_runs, after=pick),
            Stage('cv', runs=cv_stage_runs, after=summarise_cv)]
