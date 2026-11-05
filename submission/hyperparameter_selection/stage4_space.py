"""
Stage 4 search space: the training recipe (optimiser, schedule, augmentation, regularisation) of each stage-3
candidate, searched with Optuna's TPE sampler in rounds.

    .venv/Scripts/python -m experiments.stage4_space      # prints the candidates and a few sample recipes

A recipe is a flat dict of the searched choices (RECIPE_KEYS; lr and weight decay are conditional on the
optimiser). to_train() / to_model() turn it into train_fashion_model / Net keyword arguments, so plans and the
report work from the same definition. Like stage3_space.propose, propose() rebuilds the study from saved
results with a fixed seed, so a resumed pipeline gets the same proposals. Torch is not imported here (the
orchestrator imports this file).
"""
import json
import math

from experiments.common import config_hash

# The three stage-3 candidates (logs/pipelines/stage3_arch/candidates.json; 5-fold CV under stage 3's recipe)
CANDIDATES = {
    'mbv2': {'arch': 'mobilenetv2', 'widths': [20, 28, 42], 'blocks': [2, 3, 2], 'strides': [1, 2, 2],
             'expansion': 6, 'kernel_size': 5, 'stem_width': 16, 'activation': 'relu6'},     # 98,450, 94.68
    'ghost': {'arch': 'ghostnet', 'widths': [44, 88, 174], 'blocks': [2, 3, 1], 'strides': [1, 2, 2],
              'expansion': 2, 'kernel_size': 3, 'stem_width': 16, 'attention': 'eca'},       # 99,857, 94.57
    'shuffle': {'arch': 'shufflenetv2', 'widths': [48, 96, 194], 'blocks': [1, 4, 3], 'strides': [1, 2, 2],
                'kernel_size': 3, 'stem_width': 16},                                         # 99,578, 94.38
}
# channels_last memory format: 37 % faster steps for MobileNetV2 with bf16 (13.6 vs 21.5 ms per batch of 128),
# 10-15 % slower for GhostNet and ShuffleNetV2 (stage 4 benchmark, one run alone on the RTX 4070 Laptop)
CHANNELS_LAST = {'mbv2': True, 'ghost': False, 'shuffle': False}
# minutes per epoch with 3 runs sharing the GPU (plans/stage4_speed.py: 13.8-18.9 s MobileNetV2, 21.2-26.2 s
# GhostNet, 11.0-19.9 s ShuffleNetV2, stage 3's recipe to the heaviest), rounded up; plus ~2 min to start
# (worker start-up, cuDNN autotuning: the first epoch took 33-115 s)
MINUTES_PER_EPOCH = {'mbv2': 0.35, 'ghost': 0.45, 'shuffle': 0.35}
STARTUP_MINUTES = 2

# These ~100k-parameter models are limited by the CPU queuing GPU kernels, not by data loading: alone on the GPU,
# ShuffleNetV2 with the heaviest augmentation ran 10.5 s per epoch with 2, 3 or 6 workers. One worker makes about
# 4,300 heavily augmented images per second (enough for a 12 s epoch) and saves 1.6 GB of commit per worker, which
# lets 3 runs share the GPU (4.75 vs 3.44 epochs per minute for 2 runs with 2 workers).
NUM_WORKERS = 1
EMA_DECAY = 0.999   # per step: about 1,000 steps (2.6 epochs at batch 128) of averaging
WARMUP_FRACTION = 0.05   # cosine schedule: linear warm-up over the first 5 % of the epochs

RECIPE_KEYS = ['optimizer', 'lr', 'weight_decay', 'batch_size', 'scheduler', 'label_smoothing', 'crop_padding',
               'hflip', 'auto', 'erasing', 'mix', 'ema', 'dropout']

# stage 3's recipe (stage 2's standard recipe), the reference every search starts from
BASELINE = {'optimizer': 'adamw', 'lr': 1e-2, 'weight_decay': 5e-3, 'batch_size': 128, 'scheduler': 'onecycle',
            'label_smoothing': 0.0, 'crop_padding': 2, 'hflip': True, 'auto': 'none', 'erasing': 0.0,
            'mix': 'none', 'ema': False, 'dropout': 0.0}
# a common modern guess, also planted in the first round: label smoothing, random erasing, weight averaging
MODERN = dict(BASELINE, label_smoothing=0.1, erasing=0.25, ema=True)


def distributions():
    """Optuna distributions of every recipe choice. lr / weight decay have one range per optimiser:
    AdamW's decay is decoupled (multiplied by the lr), SGD's is an L2 penalty, so their scales differ."""
    from optuna.distributions import CategoricalDistribution as Cat, FloatDistribution as Float
    return {
        'optimizer': Cat(['adamw', 'sgd']),
        'lr_adamw': Float(3e-3, 6e-2, log=True),      # stage 3: 1e-2 was the best and the edge of its grid
        'wd_adamw': Float(5e-4, 1e-1, log=True),
        'lr_sgd': Float(2e-2, 5e-1, log=True),
        'wd_sgd': Float(1e-5, 2e-3, log=True),
        'batch_size': Cat([64, 128, 256]),
        'scheduler': Cat(['onecycle', 'cosine']),
        'label_smoothing': Float(0.0, 0.15),
        'crop_padding': Cat([1, 2, 3, 4]),
        'hflip': Cat([True, False]),
        'auto': Cat(['none', 'trivial']),
        'erasing': Float(0.0, 0.5),
        'mix': Cat(['none', 'mixup', 'cutmix']),
        'ema': Cat([False, True]),
        'dropout': Float(0.0, 0.3),
    }


def to_optuna(recipe):
    """Recipe -> Optuna params (lr / weight decay under the optimiser's own names)."""
    params = {k: v for k, v in recipe.items() if k not in ('lr', 'weight_decay')}
    params[f"lr_{recipe['optimizer']}"] = recipe['lr']
    params[f"wd_{recipe['optimizer']}"] = recipe['weight_decay']
    return params


def from_optuna(params):
    recipe = {k: v for k, v in params.items() if not k.startswith(('lr_', 'wd_'))}
    recipe['lr'] = params[f"lr_{params['optimizer']}"]
    recipe['weight_decay'] = params[f"wd_{params['optimizer']}"]
    return normalise({k: recipe[k] for k in RECIPE_KEYS})


def normalise(recipe):
    """Round the continuous choices (3 significant digits / 3 decimals), so recipes are readable and a rounded
    recipe that is proposed again is recognised as already tried."""
    r = dict(recipe)
    for k in ('lr', 'weight_decay'):
        r[k] = float(f'{r[k]:.3g}')
    for k in ('label_smoothing', 'erasing', 'dropout'):
        r[k] = round(float(r[k]), 3)
    r['batch_size'], r['crop_padding'] = int(r['batch_size']), int(r['crop_padding'])
    r['hflip'], r['ema'] = bool(r['hflip']), bool(r['ema'])
    return r


def recipe_key(recipe):
    return json.dumps(normalise(recipe), sort_keys=True)


def recipe_id(recipe):
    return config_hash(normalise(recipe))[:8]


def run_name(cand, recipe, epochs):
    return f'{cand}-{recipe_id(recipe)}_e{epochs}'


def to_model(cand, recipe):
    return dict(CANDIDATES[cand], dropout=recipe['dropout'])


def to_train(cand, recipe, epochs):
    r = normalise(recipe)
    augment = {'crop_padding': r['crop_padding'], 'hflip': r['hflip'],
               'auto': None if r['auto'] == 'none' else r['auto'], 'erasing': r['erasing']}
    return {
        'n_epochs': epochs, 'batch_size': r['batch_size'], 'learning_rate': r['lr'],
        'optimizer': r['optimizer'], 'weight_decay': r['weight_decay'], 'momentum': 0.9,
        'scheduler': r['scheduler'],
        'warmup_epochs': max(1, round(WARMUP_FRACTION * epochs)) if r['scheduler'] == 'cosine' else 0,
        'label_smoothing': r['label_smoothing'], 'augment': augment,
        'mix': None if r['mix'] == 'none' else r['mix'],
        'ema': EMA_DECAY if r['ema'] else None,
        'num_workers': NUM_WORKERS, 'amp': True, 'channels_last': CHANNELS_LAST[cand],
    }


def expected_minutes(cand, epochs):
    return math.ceil(MINUTES_PER_EPOCH[cand] * epochs + STARTUP_MINUTES)


def describe(recipe):
    r = normalise(recipe)
    parts = [f"{r['optimizer']} lr {r['lr']:g} wd {r['weight_decay']:g}", f"bs {r['batch_size']}", r['scheduler']]
    if r['label_smoothing']:
        parts.append(f"ls {r['label_smoothing']:g}")
    parts.append(f"crop {r['crop_padding']}" + (' + flip' if r['hflip'] else ''))
    if r['auto'] != 'none':
        parts.append(r['auto'])
    if r['erasing']:
        parts.append(f"erase {r['erasing']:g}")
    if r['mix'] != 'none':
        parts.append(r['mix'])
    if r['ema']:
        parts.append('ema')
    if r['dropout']:
        parts.append(f"drop {r['dropout']:g}")
    return ', '.join(parts)


def suggest(trial):
    """Define-by-run version of distributions(): only the chosen optimiser's lr / weight decay are sampled."""
    from optuna.distributions import CategoricalDistribution
    params = {}
    for name, dist in distributions().items():
        if name.startswith(('lr_', 'wd_')) and not name.endswith(params['optimizer']):
            continue
        if isinstance(dist, CategoricalDistribution):
            params[name] = trial.suggest_categorical(name, dist.choices)
        else:
            params[name] = trial.suggest_float(name, dist.low, dist.high, log=dist.log)
    return params


def propose(history, n, seed, fixed=(), n_startup=13):
    """
    n new recipes, chosen by TPE from the recipes tried so far (the `fixed` recipes come first and count
    towards n).

    history: list of (recipe, final val acc), None for a run that failed. The study is rebuilt from the history
    on every call with a fixed seed, so the same history always gives the same proposals. Until n_startup
    trials have completed, TPE samples at random. A proposal that repeats a tried recipe is told its known value
    and not run again.
    """
    import warnings

    import optuna
    from optuna.trial import TrialState, create_trial
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings('ignore', category=optuna.exceptions.ExperimentalWarning)   # `group`

    dists = distributions()
    tried = {}
    for recipe, value in history:
        tried.setdefault(recipe_key(recipe), value)
    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=n_startup, multivariate=True, group=True,
                                         constant_liar=True)   # spreads out the proposals of one batch
    study = optuna.create_study(direction='maximize', sampler=sampler)
    for key, value in tried.items():
        params = to_optuna(json.loads(key))
        trial_dists = {k: dists[k] for k in params}
        if value is None:
            study.add_trial(create_trial(params=params, distributions=trial_dists, state=TrialState.FAIL))
        else:
            study.add_trial(create_trial(params=params, distributions=trial_dists, value=value))

    proposals, pending = [], set()
    for recipe in fixed:
        key = recipe_key(recipe)
        if key not in tried and key not in pending and len(proposals) < n:
            pending.add(key)
            proposals.append(normalise(recipe))
    for _ in range(50 * n):
        if len(proposals) >= n:
            break
        trial = study.ask()
        recipe = from_optuna(suggest(trial))
        key = recipe_key(recipe)
        if key in tried and tried[key] is not None:
            study.tell(trial, tried[key])      # already run: give TPE its result, don't run it again
        elif key in tried or key in pending:
            study.tell(trial, state=TrialState.FAIL)
        else:
            pending.add(key)                   # left running: constant_liar treats it as a bad result
            proposals.append(recipe)
    return proposals


def main():
    for cand, model in CANDIDATES.items():
        print(f"{cand:8s} {model['arch']:13s} channels_last={CHANNELS_LAST[cand]} "
              f"~{expected_minutes(cand, 60)} min per 60 epochs")
    print('baseline:', describe(BASELINE))
    print('modern:  ', describe(MODERN))
    for recipe in propose([], 5, seed=1, fixed=[BASELINE, MODERN]):
        print(recipe_id(recipe), describe(recipe))
        print('   ', to_train('mbv2', recipe, 60))


if __name__ == '__main__':
    main()
