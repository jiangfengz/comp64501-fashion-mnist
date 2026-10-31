"""
Stage 3: architecture search, the most accurate model family and shape within 100,000 parameters.

Every model is trained with stage 2's standard recipe (AdamW, OneCycle, wd 5e-3, 30 epochs, batch 128, basic
augmentation) on the hold-out split. Eight families (experiments/stage3_space.py, models in
submission/architectures.py): plain CNN, ResNet, MobileNetV2, GhostNet, ShuffleNetV2, ConvNeXt, ConvMixer, ViT.
For every shape the width is set to the largest that fits the budget, so shapes are compared at equal size.

- 'lr_check' (2 seeds): each family's default shape at peak lr 1e-3, 3e-3 and 1e-2. lr 1e-2 was tuned on a
  24k CNN; transformer-like families often want less, so each family is searched at its own best rate.
- 'search0'-'search3' (seed 0): Optuna TPE over each family's shape space, 8 + 5 + 5 + 5 new shapes per family
  (+ the default = 24 trials; the 12-shape plain-CNN space is simply run in full). Each round's proposals
  come from all earlier results, so the rounds run one after another, all families in parallel within a round.
- 'confirm': each family's 3 best shapes get seeds 1 and 2 (3 seeds in all), against the winner's curse of a
  1-seed search. The family's best = highest 3-seed mean.
- 'scaling' (3 seeds): each family's best shape refitted to 25k and 50k parameters: what the budget buys.
- 'attention' (3 seeds): the 2 best convolutional families' best shapes with SE / ECA / CBAM in every block
  (width refitted to 100k).
- 'cv' (5 folds): the best configuration of each of the 3 best families (attention variants included),
  against stage 2's reference (CNN 16-32-64, 92.40 +/- 0.43 %).
- 'report': tables and figures (experiments/stage3_report.py).
"""
import numpy as np

from experiments import stage3_space as space
from experiments.pipeline import Stage, cv_runs, make_run

PLAN = 'stage3_arch'

BUDGET = 100_000
# num_workers 3, not stage 2's 4: each DataLoader worker commits about 1.6 GB (Windows spawns it and it imports
# torch), and with the desktop's ~24 GB in use only 2 runs x 3 workers fit safely under the 49 GB commit limit
STANDARD = {'n_epochs': 30, 'batch_size': 128, 'optimizer': 'adamw', 'weight_decay': 5e-3, 'scheduler': 'onecycle',
            'augment': 'basic', 'num_workers': 3, 'amp': True}
LEARNING_RATES = (1e-3, 3e-3, 1e-2)
ROUNDS = (8, 5, 5, 5)          # new shapes per family in search0..search3
TOP_CONFIRM = 3
SCALING_BUDGETS = (25_000, 50_000)
N_ATTENTION_FAMILIES = 2
N_CV = 3
CONFIRM_SEEDS = (0, 1, 2)
# minutes for one 30-epoch run of the family's SLOWEST shape, 2 runs sharing the GPU, from the stage 3 smoke test
# (plans/stage3_smoke.py: steady epoch 4.8-9.5 s for the default shapes; slowest shapes: ConvMixer patch 1,
# depth 12, kernel 9: 52 s; ViT with 196 tokens, depth 8: 31 s; ShuffleNetV2 4-4-4 k5: 18 s). Timeout = 3x.
EXPECTED_MINUTES = {'simple_cnn': 6, 'resnet': 6, 'mobilenetv2': 9, 'ghostnet': 10, 'shufflenetv2': 11,
                    'convnext': 9, 'convmixer': 28, 'vit': 17}


def train(lr):
    return dict(STANDARD, learning_rate=lr)


def run_for(model, params, shape, lr, seed, stage, budget=BUDGET, split='holdout', fold=None, **tags):
    family = model['arch']
    name = f'{space.model_id(model)}_lr{lr:.0e}'
    return make_run(name, model, train(lr), split=split, fold=fold, seed=seed,
                    expected_minutes=EXPECTED_MINUTES[family],
                    tags={'family': family, 'shape': shape, 'budget': budget, 'lr': lr, 'stage': stage,
                          'params': params, 'desc': space.describe(model), **tags})


def results(ctx, stages):
    """(spec, summary or None) of every planned run of the given stages, in a fixed order."""
    return [(spec, ctx.summary(spec)) for stage in stages for spec in ctx.specs(stage)]


# ---- lr check ---------------------------------------------------------------------------------------------
def lr_check_runs(ctx):
    runs = []
    for family in space.FAMILIES:
        shape = space.DEFAULT_SHAPE[family]
        model, params = space.fit_width(family, shape, BUDGET)
        runs += [run_for(model, params, shape, lr, seed, 'lr_check', default=True)
                 for lr in LEARNING_RATES for seed in (0, 1)]
    return runs


def pick_lr(ctx):
    # automatic rule: per family, the peak lr with the highest mean final hold-out val acc over the 2 seeds
    chosen = {}
    for family in space.FAMILIES:
        accs = {lr: [s['final_val_acc'] for spec, s in results(ctx, ['lr_check'])
                     if s and spec['tags']['family'] == family and spec['tags']['lr'] == lr]
                for lr in LEARNING_RATES}
        means = {lr: float(np.mean(a)) for lr, a in accs.items() if a}
        if not means:
            ctx.log(f'lr check: no completed run for {family}; family dropped from the search')
            continue
        best = max(means, key=means.get)
        chosen[family] = {'lr': best, 'means': {f'{lr:g}': m for lr, m in means.items()},
                          'n_runs': {f'{lr:g}': len(a) for lr, a in accs.items()},
                          'at_edge': best in (min(LEARNING_RATES), max(LEARNING_RATES))}
        ctx.log(f'lr check {family}: ' + ', '.join(f'{lr:g} {m:.4f}' for lr, m in means.items())
                + f' -> {best:g}')
    ctx.save_json('family_lr', {'rule': 'highest mean final hold-out val acc over 2 seeds, default shape',
                                'families': chosen})


def family_lr(ctx):
    return {f: v['lr'] for f, v in ctx.load_json('family_lr')['families'].items()}


# ---- search ------------------------------------------------------------------------------------------------
def seed0_trials(ctx, family, stages):
    """(shape, model, final val acc or None) of the seed-0 runs of a family at its chosen lr."""
    lr = family_lr(ctx)[family]
    out = []
    for spec, summary in results(ctx, stages):
        tags = spec['tags']
        if tags['family'] == family and spec['seed'] == 0 and tags['lr'] == lr and tags['budget'] == BUDGET:
            out.append((tags['shape'], spec['model'], tags['params'], summary['final_val_acc'] if summary else None))
    return out


def search_runs(round_index):
    def runs(ctx):
        out = []
        earlier = ['lr_check'] + [f'search{r}' for r in range(round_index)]
        seen = {spec['run_id'] for spec, _ in results(ctx, earlier)}
        for i, (family, lr) in enumerate(sorted(family_lr(ctx).items())):
            history = [(shape, value) for shape, _, _, value in seed0_trials(ctx, family, earlier)]
            proposals = space.propose(family, history, ROUNDS[round_index], seed=64501 + 100 * round_index + i,
                                      budget=BUDGET)
            for shape, model, params in proposals:
                spec = run_for(model, params, shape, lr, 0, f'search{round_index}', trial_round=round_index)
                if spec['run_id'] in seen:   # two shapes that give the same model: run it once
                    ctx.log(f"search{round_index}: {spec['run_id']} already planned; not repeated")
                    continue
                seen.add(spec['run_id'])
                out.append(spec)
        return out
    return runs


SEARCH_STAGES = [f'search{r}' for r in range(len(ROUNDS))]


def search_summary(ctx):
    table = {}
    for family in family_lr(ctx):
        trials = seed0_trials(ctx, family, ['lr_check'] + SEARCH_STAGES)
        done = sorted([t for t in trials if t[3] is not None], key=lambda t: -t[3])
        table[family] = {'n_trials': len(trials), 'n_failed': sum(t[3] is None for t in trials),
                         'best': [{'model': m, 'params': p, 'acc': a, 'desc': space.describe(m)}
                                  for _, m, p, a in done[:5]]}
        if done:
            ctx.log(f'search {family}: {len(trials)} trials, best seed-0 {done[0][3]:.4f} {space.describe(done[0][1])}')
    ctx.save_json('search_summary', table)


# ---- confirm -----------------------------------------------------------------------------------------------
def confirm_runs(ctx):
    runs = []
    for family, lr in sorted(family_lr(ctx).items()):
        done = [t for t in seed0_trials(ctx, family, ['lr_check'] + SEARCH_STAGES) if t[3] is not None]
        done.sort(key=lambda t: (-t[3], space.model_id(t[1])))
        for rank, (shape, model, params, _) in enumerate(done[:TOP_CONFIRM]):
            runs += [run_for(model, params, shape, lr, seed, 'confirm', rank=rank) for seed in CONFIRM_SEEDS]
    return runs


def seed_table(ctx, stages):
    """Per model config (name): family, model, shape, params, mean / std / count of final val acc over seeds."""
    rows = {}
    for spec, summary in results(ctx, stages):
        if summary is None or spec['split'] != 'holdout':
            continue
        row = rows.setdefault(spec['name'], {'name': spec['name'], 'family': spec['tags']['family'],
                                             'model': spec['model'], 'shape': spec['tags']['shape'],
                                             'lr': spec['tags']['lr'], 'params': summary['params'],
                                             'budget': spec['tags']['budget'], 'accs': {}})
        row['accs'][summary['seed']] = summary['final_val_acc']
    for row in rows.values():
        accs = list(row['accs'].values())
        row.update(mean=float(np.mean(accs)), std=float(np.std(accs, ddof=1)) if len(accs) > 1 else None,
                   n_seeds=len(accs))
    return sorted(rows.values(), key=lambda r: (-r['mean'], r['name']))


def best_per_family(rows, n_seeds=len(CONFIRM_SEEDS)):
    best = {}
    for row in rows:   # rows are sorted by mean, best first
        if row['n_seeds'] >= n_seeds and row['budget'] == BUDGET:
            best.setdefault(row['family'], row)
    return best


def summarise_confirm(ctx):
    best = best_per_family(seed_table(ctx, ['confirm']))
    ranking = sorted(best.values(), key=lambda r: -r['mean'])
    ctx.save_json('family_ranking', {'rule': 'per family, the confirmed config with the highest 3-seed mean',
                                     'ranking': ranking})
    for r in ranking:
        ctx.log(f"family {r['family']}: {r['mean']:.4f} +/- {r['std'] or 0:.4f} ({r['params']} params) "
                f"{space.describe(r['model'])}")


# ---- scaling -----------------------------------------------------------------------------------------------
def scaling_runs(ctx):
    runs = []
    for r in ctx.load_json('family_ranking')['ranking']:
        for budget in SCALING_BUDGETS:
            fit = space.fit_width(r['family'], r['shape'], budget)
            if fit is None:
                ctx.log(f"scaling: {r['family']} best shape does not fit {budget}; skipped")
                continue
            runs += [run_for(*fit, r['shape'], r['lr'], seed, 'scaling', budget=budget)
                     for seed in CONFIRM_SEEDS]
    return runs


# ---- attention ---------------------------------------------------------------------------------------------
def attention_runs(ctx):
    ranking = [r for r in ctx.load_json('family_ranking')['ranking'] if r['family'] in space.ATTENTION_FAMILIES]
    variants = [(r, dict(r['shape'], attention=kind)) for r in ranking[:N_ATTENTION_FAMILIES]
                for kind in space.ATTENTION_KINDS if kind != r['shape'].get('attention')]
    space.ensure_fits([(r['family'], shape, BUDGET) for r, shape in variants])   # one subprocess for all
    runs = []
    for r, shape in variants:
        fit = space.fit_width(r['family'], shape, BUDGET)
        if fit is None:
            continue
        runs += [run_for(*fit, shape, r['lr'], seed, 'attention', attention_of=r['name']) for seed in CONFIRM_SEEDS]
    return runs


def pick_candidates(ctx):
    # automatic rule: the best 3-seed config of each family (confirm + attention), the N_CV best families
    best = best_per_family(seed_table(ctx, ['confirm', 'attention']))
    ranking = sorted(best.values(), key=lambda r: -r['mean'])
    ctx.save_json('candidates', {'rule': 'best 3-seed hold-out config of each family (attention variants '
                                         f'included); the {N_CV} best families go to CV',
                                 'candidates': ranking[:N_CV], 'all_families': ranking})
    for r in ranking[:N_CV]:
        ctx.log(f"candidate {r['name']}: {r['mean']:.4f} ({r['params']} params) {space.describe(r['model'])}")


# ---- cv ----------------------------------------------------------------------------------------------------
def cv_stage_runs(ctx):
    runs = []
    for r in ctx.load_json('candidates')['candidates']:
        name = f"{space.model_id(r['model'])}_lr{r['lr']:.0e}"
        runs += cv_runs(name, r['model'], train(r['lr']), seed=0, expected_minutes=EXPECTED_MINUTES[r['family']],
                        tags={'family': r['family'], 'shape': r['shape'], 'budget': BUDGET, 'lr': r['lr'],
                              'stage': 'cv', 'params': r['params'], 'desc': space.describe(r['model'])})
    return runs


def summarise_cv(ctx):
    table = ctx.cv_table('cv')
    ctx.save_json('cv_summary', table.reset_index().to_dict(orient='records'))
    ctx.log('CV summary:\n' + table.to_string())


def report(ctx):
    try:
        from experiments import stage3_report
    except ImportError as e:   # written while the runs train; if missing, run it by hand afterwards
        ctx.log(f'REPORT NOT WRITTEN: experiments/stage3_report.py not importable ({e}); '
                'run .venv\\Scripts\\python -m experiments.stage3_report')
        return
    stage3_report.main(ctx.pipeline_dir, ctx.runs_dir)
    ctx.log('stage 3 report written: logs/pipelines/stage3_arch/stage3_results.md')


def stages():
    return ([Stage('lr_check', runs=lr_check_runs, after=pick_lr)]
            + [Stage(name, runs=search_runs(r), after=search_summary if r == len(ROUNDS) - 1 else None)
               for r, name in enumerate(SEARCH_STAGES)]
            + [Stage('confirm', runs=confirm_runs, after=summarise_confirm),
               Stage('scaling', runs=scaling_runs),
               Stage('attention', runs=attention_runs, after=pick_candidates),
               Stage('cv', runs=cv_stage_runs, after=summarise_cv),
               Stage('report', runs=[], after=report)])
