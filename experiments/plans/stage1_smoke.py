"""
Stage 1 smoke test of the whole pipeline (a few minutes): hold-out screening of two tiny models,
an automatic pick of the better one, then 5-fold CV of that one, and a CV summary.
The numbers mean nothing (2-3 epochs); this only checks that every piece works end to end.
"""
from experiments.pipeline import Stage, cv_runs, make_run

PLAN = 'stage1_smoke'

TRAIN = {'n_epochs': 3, 'batch_size': 128, 'learning_rate': 2e-3, 'optimizer': 'adamw', 'weight_decay': 5e-4,
         'scheduler': 'onecycle', 'augment': 'basic', 'num_workers': 2, 'amp': True}
CANDIDATES = {
    'mlp120': {'arch': 'mlp', 'hidden_size': 120},
    'cnn16-32-64': {'arch': 'simple_cnn', 'channels': [16, 32, 64]},
}


def screen(ctx):
    return [make_run(name, model, TRAIN, split='holdout', seed=0, expected_minutes=1)
            for name, model in CANDIDATES.items()]


def pick_best(ctx):
    # automatic rule: highest final-epoch hold-out validation accuracy
    df = ctx.table('screen')
    best = df.sort_values('final_val_acc', ascending=False).iloc[0]
    ctx.save_json('selection', {'rule': 'highest final hold-out val acc', 'best': best['name'],
                                'scores': dict(zip(df['name'], df['final_val_acc']))})
    ctx.log(f"selected {best['name']} ({best['final_val_acc']:.4f})")


def cross_validate(ctx):
    best = ctx.load_json('selection')['best']
    train = dict(TRAIN, n_epochs=2)
    return cv_runs(best, CANDIDATES[best], train, seed=0, expected_minutes=1)


def summarise_cv(ctx):
    table = ctx.cv_table('cv')
    ctx.save_json('cv_summary', table.reset_index().to_dict(orient='records'))
    ctx.log('CV summary:\n' + table.to_string())


def stages():
    return [Stage('screen', runs=screen, after=pick_best),
            Stage('cv', runs=cross_validate, after=summarise_cv)]
