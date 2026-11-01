"""
Stage 4: the training recipe of each stage-3 candidate (MobileNetV2, GhostNet, ShuffleNetV2), on the hold-out split.

Stage 3 compared shapes under one fixed recipe (AdamW, OneCycle peak lr 1e-2, wd 5e-3, batch 128, crop + flip,
30 epochs). Its models overfit a little (augmented train 96-97 % vs val 94.4-94.7 %) and lr 1e-2 was the edge of
its grid, so this stage searches the optimiser, schedule, augmentation and regularisation together
(experiments/stage4_space.py) and then trains longer.

- 'search0'-'search4' (seed 0, 60 epochs): Optuna TPE per candidate, 13 + 7 + 7 + 7 + 7 = 41 recipes. Round 0 =
  stage 3's recipe, a common modern guess (label smoothing 0.1, random erasing 0.25, EMA) and 11 random recipes;
  each later round's proposals come from all earlier results, so the rounds run one after another (the three
  candidates in parallel within a round).
- 'confirm': each candidate's 3 best recipes and stage 3's recipe get seeds 1 and 2 (3 seeds in all), against the
  winner's curse of a 1-seed search. A candidate's best recipe = highest 3-seed mean.
- 'ablation' (3 seeds): the best candidate's best recipe with one component at a time switched off (and all
  regularisers off together): what each part is worth.
- 'long' (3 seeds): each candidate's best recipe at 120 and 200 epochs. The epoch count with the highest 3-seed
  mean (60 from 'confirm') is handed to stage 5's cross-validation.
- 'report': tables and figures (experiments/stage4_report.py).
"""
import numpy as np

from experiments import stage4_space as space
from experiments.pipeline import Stage, make_run

PLAN = 'stage4_recipe'

SEARCH_EPOCHS = 60
ROUNDS = (13, 7, 7, 7, 7)       # new recipes per candidate in search0..search4
N_STARTUP = 13                  # TPE samples at random until this many trials have completed
TOP_CONFIRM = 3
SEEDS = (0, 1, 2)
LONG_EPOCHS = (120, 200)
CANDS = list(space.CANDIDATES)  # mbv2, ghost, shuffle
SEARCH_STAGES = [f'search{r}' for r in range(len(ROUNDS))]


def run_for(cand, recipe, epochs, seed, stage, **tags):
    recipe = space.normalise(recipe)
    return make_run(space.run_name(cand, recipe, epochs), space.to_model(cand, recipe),
                    space.to_train(cand, recipe, epochs), split='holdout', seed=seed,
                    expected_minutes=space.expected_minutes(cand, epochs),
                    tags={'cand': cand, 'family': space.CANDIDATES[cand]['arch'], 'recipe': recipe,
                          'recipe_id': space.recipe_id(recipe), 'epochs': epochs, 'stage': stage,
                          'desc': space.describe(recipe), **tags})


def interleave(groups):
    """Round-robin merge of per-candidate run lists, so the runs sharing the GPU are usually different models: three
    MobileNetV2 runs at once took 25-31 s per epoch each, against 14-19 s next to a GhostNet and a ShuffleNetV2.
    The order within each candidate (and so every hook's input) is unchanged."""
    out = []
    for i in range(max((len(g) for g in groups), default=0)):
        out += [g[i] for g in groups if i < len(g)]
    return out


def results(ctx, stages):
    """(spec, summary or None) of every planned run of the given stages, in a fixed order."""
    return [(spec, ctx.summary(spec)) for stage in stages for spec in ctx.specs(stage)]


def seed_table(ctx, stages):
    """Per run name (candidate x recipe x epochs): mean / std / count of the final val acc over seeds."""
    rows = {}
    for spec, summary in results(ctx, stages):
        if summary is None:
            continue
        tags = spec['tags']
        row = rows.setdefault(spec['name'], {'name': spec['name'], 'cand': tags['cand'], 'recipe': tags['recipe'],
                                             'recipe_id': tags['recipe_id'], 'epochs': tags['epochs'],
                                             'desc': tags['desc'], 'params': summary['params'], 'accs': {}})
        row['accs'][str(summary['seed'])] = summary['final_val_acc']
    for row in rows.values():
        accs = list(row['accs'].values())
        row.update(mean=float(np.mean(accs)), std=float(np.std(accs, ddof=1)) if len(accs) > 1 else None,
                   n_seeds=len(accs))
    return sorted(rows.values(), key=lambda r: (-r['mean'], r['name']))


# ---- search ------------------------------------------------------------------------------------------------
def seed0_trials(ctx, cand, stages):
    """(recipe, final val acc or None) of a candidate's seed-0 search runs."""
    return [(spec['tags']['recipe'], summary['final_val_acc'] if summary else None)
            for spec, summary in results(ctx, stages)
            if spec['tags']['cand'] == cand and spec['seed'] == 0 and spec['tags']['epochs'] == SEARCH_EPOCHS]


def search_runs(round_index):
    def runs(ctx):
        groups = []
        earlier = SEARCH_STAGES[:round_index]
        for i, cand in enumerate(CANDS):
            fixed = [space.BASELINE, space.MODERN] if round_index == 0 else []
            proposals = space.propose(seed0_trials(ctx, cand, earlier), ROUNDS[round_index],
                                      seed=64501 + 100 * round_index + i, fixed=fixed, n_startup=N_STARTUP)
            groups.append([run_for(cand, recipe, SEARCH_EPOCHS, 0, f'search{round_index}', trial_round=round_index,
                                   baseline=space.recipe_key(recipe) == space.recipe_key(space.BASELINE))
                           for recipe in proposals])
        return interleave(groups)
    return runs


def search_summary(ctx):
    table = {}
    for cand in CANDS:
        trials = seed0_trials(ctx, cand, SEARCH_STAGES)
        done = sorted([t for t in trials if t[1] is not None], key=lambda t: -t[1])
        table[cand] = {'n_trials': len(trials), 'n_failed': sum(t[1] is None for t in trials),
                       'best': [{'recipe': r, 'acc': a, 'desc': space.describe(r)} for r, a in done[:5]]}
        if done:
            ctx.log(f'search {cand}: {len(trials)} trials, best seed-0 {done[0][1]:.4f} {space.describe(done[0][0])}')
    ctx.save_json('search_summary', table)


# ---- confirm -----------------------------------------------------------------------------------------------
def confirm_runs(ctx):
    groups = []
    for cand in CANDS:
        runs = []
        done = [t for t in seed0_trials(ctx, cand, SEARCH_STAGES) if t[1] is not None]
        done.sort(key=lambda t: (-t[1], space.recipe_id(t[0])))
        top = [r for r, _ in done[:TOP_CONFIRM]]
        if space.recipe_key(space.BASELINE) not in {space.recipe_key(r) for r in top}:
            top.append(space.BASELINE)   # stage 3's recipe at 60 epochs: what the search bought
        for rank, recipe in enumerate(top):
            runs += [run_for(cand, recipe, SEARCH_EPOCHS, seed, 'confirm', rank=rank) for seed in SEEDS]
        groups.append(runs)
    return interleave(groups)


def summarise_confirm(ctx):
    # automatic rule: per candidate, the confirmed recipe with the highest 3-seed mean (stage 3's recipe included:
    # if nothing the search found beats it, it stays)
    rows = [r for r in seed_table(ctx, ['confirm']) if r['n_seeds'] == len(SEEDS)]
    best = {}
    for row in rows:   # sorted by mean, best first
        best.setdefault(row['cand'], row)
    baseline = {r['cand']: r for r in rows if r['recipe_id'] == space.recipe_id(space.BASELINE)}
    ranking = sorted(best.values(), key=lambda r: -r['mean'])
    ctx.save_json('recipes', {'rule': f'per candidate, the confirmed recipe with the highest 3-seed mean at '
                                      f'{SEARCH_EPOCHS} epochs', 'ranking': ranking, 'baseline': baseline})
    for r in ranking:
        b = baseline.get(r['cand'])
        ctx.log(f"best recipe {r['cand']}: {r['mean']:.4f} +/- {r['std'] or 0:.4f} {r['desc']}"
                + (f" (stage 3 recipe: {b['mean']:.4f})" if b else ''))


def best_recipes(ctx):
    return {r['cand']: r for r in ctx.load_json('recipes')['ranking']}


# ---- ablation ----------------------------------------------------------------------------------------------
REGULARISERS = {   # component -> the recipe with it switched off (None: not on in this recipe)
    'mix': lambda r: dict(r, mix='none') if r['mix'] != 'none' else None,
    'erasing': lambda r: dict(r, erasing=0.0) if r['erasing'] > 0 else None,
    'label_smoothing': lambda r: dict(r, label_smoothing=0.0) if r['label_smoothing'] > 0 else None,
    'ema': lambda r: dict(r, ema=False) if r['ema'] else None,
    'auto': lambda r: dict(r, auto='none') if r['auto'] != 'none' else None,
    'dropout': lambda r: dict(r, dropout=0.0) if r['dropout'] > 0 else None,
    'hflip': lambda r: dict(r, hflip=False) if r['hflip'] else None,
}
ALL_OFF = {'mix': 'none', 'erasing': 0.0, 'label_smoothing': 0.0, 'ema': False, 'auto': 'none', 'dropout': 0.0}


def ablation_runs(ctx):
    top = ctx.load_json('recipes')['ranking'][0]
    cand, recipe = top['cand'], top['recipe']
    variants = [(name, off(recipe)) for name, off in REGULARISERS.items()]
    variants = [(name, v) for name, v in variants if v is not None]
    all_off = dict(recipe, **ALL_OFF)
    if space.recipe_key(all_off) != space.recipe_key(recipe) and len(variants) > 1:
        variants.append(('all_regularisers', all_off))
    runs = []
    for name, variant in variants:
        runs += [run_for(cand, variant, SEARCH_EPOCHS, seed, 'ablation', ablated=name, ablation_of=top['name'])
                 for seed in SEEDS]
    return runs


# ---- long training -----------------------------------------------------------------------------------------
def long_runs(ctx):
    # longest runs first, so the stage does not end with one long run alone on the GPU
    groups = [[run_for(cand, row['recipe'], epochs, seed, 'long') for epochs in sorted(LONG_EPOCHS, reverse=True)
               for seed in SEEDS] for cand, row in sorted(best_recipes(ctx).items())]
    return interleave(groups)


def summarise_long(ctx):
    # automatic rule: per candidate, the epoch count with the highest 3-seed mean (60 from confirm, 120, 200)
    best = best_recipes(ctx)
    rows = [r for r in seed_table(ctx, ['confirm', 'long'])
            if r['cand'] in best and r['recipe_id'] == best[r['cand']]['recipe_id'] and r['n_seeds'] == len(SEEDS)]
    handoff = []
    for cand in CANDS:
        mine = sorted([r for r in rows if r['cand'] == cand], key=lambda r: (-r['mean'], r['epochs']))
        if not mine:
            continue
        pick = mine[0]
        handoff.append(dict(pick, model=space.to_model(cand, pick['recipe']),
                            train=space.to_train(cand, pick['recipe'], pick['epochs']),
                            by_epochs={str(r['epochs']): {'mean': r['mean'], 'std': r['std']} for r in mine}))
        ctx.log(f"handoff {cand}: {pick['epochs']} epochs, {pick['mean']:.4f} +/- {pick['std'] or 0:.4f} "
                + ', '.join(f"{r['epochs']} ep {r['mean']:.4f}" for r in sorted(mine, key=lambda r: r['epochs'])))
    handoff.sort(key=lambda r: -r['mean'])
    ctx.save_json('handoff', {'rule': 'per candidate: best 3-seed recipe at 60 epochs, then the epoch count '
                                      '(60 / 120 / 200) with the highest 3-seed mean', 'candidates': handoff})


def report(ctx):
    try:
        from experiments import stage4_report
    except ImportError as e:
        ctx.log(f'REPORT NOT WRITTEN: experiments/stage4_report.py not importable ({e}); '
                'run .venv\\Scripts\\python -m experiments.stage4_report')
        return
    try:   # a report bug must not mark the finished runs as a failed pipeline; the report can be rerun by hand
        stage4_report.main(ctx.pipeline_dir, ctx.runs_dir)
    except Exception as e:
        ctx.log(f'REPORT FAILED ({type(e).__name__}: {e}); fix and run .venv\\Scripts\\python -m experiments.stage4_report')
        return
    ctx.log('stage 4 report written: logs/pipelines/stage4_recipe/stage4_results.md')


def stages():
    return ([Stage(name, runs=search_runs(r), after=search_summary if r == len(ROUNDS) - 1 else None)
             for r, name in enumerate(SEARCH_STAGES)]
            + [Stage('confirm', runs=confirm_runs, after=summarise_confirm),
               Stage('ablation', runs=ablation_runs),
               Stage('long', runs=long_runs, after=summarise_long),
               Stage('report', runs=[], after=report)])
