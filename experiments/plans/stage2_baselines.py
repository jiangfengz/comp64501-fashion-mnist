"""
Stage 2: baselines, the reference numbers every later improvement is compared with.

- 'baselines' (hold-out, 3 seeds): the two baselines of the plan, trained the plain way (Adam, constant
  lr 1e-3, batch 128, 15 epochs, no augmentation, no weight decay):
    mlp120        the starter MLP shrunk to 120 hidden units (95,410 parameters): what no convolution gives
    cnn16-32-64   3 blocks of Conv3x3-BN-ReLU-MaxPool, global average pooling, 64->10 (24,058 parameters)
  plus mlp128 = the starter MLP as given (101,770 parameters, over the limit; reference only) and 60-epoch
  versions of both baselines (2 seeds) to see where overfitting starts.
- 'recipe' (hold-out, 2 seeds): the small CNN under stage 3's "standard recipe" (AdamW, OneCycle, 30 epochs,
  basic augmentation), on a 3x3 grid of peak learning rate x weight decay. The after-hook picks the best pair
  (highest mean final val acc) and saves it as standard_recipe.json, the recipe stage 3 starts from.
- 'cv' (5 folds, seed 0): both baselines, plain and with the chosen standard recipe: mean +/- std over folds.
- 'report': tables and figures (experiments/stage2_report.py).
"""
from experiments.pipeline import Stage, cv_runs, make_run

PLAN = 'stage2_baselines'

SPEED = {'num_workers': 4, 'amp': True}
# the plain recipe of the plan (stage 2, item 2)
PLAIN = {'n_epochs': 15, 'batch_size': 128, 'learning_rate': 1e-3, 'optimizer': 'adam', 'weight_decay': 0.0,
         'scheduler': None, 'augment': 'none', **SPEED}
PLAIN_LONG = dict(PLAIN, n_epochs=60)
# stage 3's standard recipe, without its learning rate and weight decay (chosen in the 'recipe' stage)
STANDARD = {'n_epochs': 30, 'batch_size': 128, 'optimizer': 'adamw', 'scheduler': 'onecycle', 'augment': 'basic',
            **SPEED}
LEARNING_RATES = (1e-3, 3e-3, 1e-2)
WEIGHT_DECAYS = (5e-4, 5e-3, 5e-2)

MODELS = {
    'mlp128': {'arch': 'mlp', 'hidden_size': 128},   # starter model, 101,770 parameters: reference only
    'mlp120': {'arch': 'mlp', 'hidden_size': 120},
    'cnn16-32-64': {'arch': 'simple_cnn', 'channels': [16, 32, 64]},
}
BASELINES = ('mlp120', 'cnn16-32-64')


def standard(lr, wd):
    return dict(STANDARD, learning_rate=lr, weight_decay=wd)


def standard_name(model, lr, wd):
    return f'{model}_std_lr{lr:.0e}_wd{wd:.0e}'


def baseline_runs(ctx):
    runs = []
    for model in ('mlp128',) + BASELINES:
        runs += [make_run(f'{model}_plain', MODELS[model], PLAIN, split='holdout', seed=s, expected_minutes=3,
                          max_params=None if model == 'mlp128' else 100_000,
                          tags={'group': 'reference' if model == 'mlp128' else 'baseline', 'recipe': 'plain'})
                 for s in (0, 1, 2)]
    for model in BASELINES:
        runs += [make_run(f'{model}_plain_e60', MODELS[model], PLAIN_LONG, split='holdout', seed=s,
                          expected_minutes=8, tags={'group': 'overfitting', 'recipe': 'plain'})
                 for s in (0, 1)]
    return runs


def recipe_runs(ctx):
    model = 'cnn16-32-64'
    return [make_run(standard_name(model, lr, wd), MODELS[model], standard(lr, wd), split='holdout', seed=s,
                     expected_minutes=5, tags={'group': 'recipe', 'recipe': 'standard', 'lr': lr, 'wd': wd})
            for lr in LEARNING_RATES for wd in WEIGHT_DECAYS for s in (0, 1)]


def pick_recipe(ctx):
    # automatic rule: the (lr, wd) pair with the highest mean final-epoch hold-out val acc over the 2 seeds
    df = ctx.table('recipe')
    df['lr'] = df.train.apply(lambda t: t['learning_rate'])
    df['wd'] = df.train.apply(lambda t: t['weight_decay'])
    grid = df.groupby(['lr', 'wd']).final_val_acc.agg(['mean', 'std', 'count']).reset_index()
    best = grid.sort_values('mean', ascending=False).iloc[0]
    lr, wd = float(best['lr']), float(best['wd'])
    edges = []   # a best value at the edge of the grid means a better one may lie outside it
    if lr in (min(LEARNING_RATES), max(LEARNING_RATES)):
        edges.append(f'lr {lr:g} at the edge of the grid')
    if wd in (min(WEIGHT_DECAYS), max(WEIGHT_DECAYS)):
        edges.append(f'wd {wd:g} at the edge of the grid')
    ctx.save_json('standard_recipe', {
        'rule': 'highest mean final hold-out val acc over 2 seeds, cnn16-32-64, 3x3 grid of lr x wd',
        'learning_rate': lr, 'weight_decay': wd, 'train': standard(lr, wd),
        'best_mean': float(best['mean']), 'best_std': float(best['std']),
        'grid_edges': edges, 'grid': grid.to_dict(orient='records')})
    ctx.log(f'standard recipe: lr {lr:g}, wd {wd:g} ({best["mean"]:.4f}); {"; ".join(edges) or "inside the grid"}')


def cv_stage_runs(ctx):
    chosen = ctx.load_json('standard_recipe')
    lr, wd = chosen['learning_rate'], chosen['weight_decay']
    runs = []
    for model in BASELINES:
        runs += cv_runs(f'{model}_plain', MODELS[model], PLAIN, seed=0, expected_minutes=3,
                        tags={'group': 'baseline', 'recipe': 'plain'})
        runs += cv_runs(standard_name(model, lr, wd), MODELS[model], standard(lr, wd), seed=0, expected_minutes=5,
                        tags={'group': 'baseline', 'recipe': 'standard', 'lr': lr, 'wd': wd})
    return runs


def summarise_cv(ctx):
    table = ctx.cv_table('cv')
    ctx.save_json('cv_summary', table.reset_index().to_dict(orient='records'))
    ctx.log('CV summary:\n' + table.to_string())


def report(ctx):
    try:
        from experiments import stage2_report
    except ImportError as e:   # written while the runs train; if missing, run it by hand afterwards
        ctx.log(f'REPORT NOT WRITTEN: experiments/stage2_report.py not importable ({e}); '
                'run .venv\\Scripts\\python -m experiments.stage2_report')
        return
    stage2_report.main()
    ctx.log('stage 2 report written: logs/pipelines/stage2_baselines/stage2_results.md')


def stages():
    return [Stage('baselines', runs=baseline_runs),
            Stage('recipe', runs=recipe_runs, after=pick_recipe),
            Stage('cv', runs=cv_stage_runs, after=summarise_cv),
            Stage('report', runs=[], after=report)]
