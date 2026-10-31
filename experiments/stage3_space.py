"""
Stage 3 search space: for every model family, the shape choices the search makes (depth, kernel size,
expansion ratio, ...) and how a shape plus a base width becomes the model kwargs for Net(**model).

The width is not searched. For every shape it is set to the largest value whose parameter count fits the
budget (fit_width), so every candidate uses (almost) the whole budget and the search compares shapes at equal
parameter count: "deeper but narrower" against "shallower but wider", and so on. The same shape can then be
scaled to a smaller budget (25k, 50k) to see how much the extra parameters buy.

    .venv/Scripts/python -m experiments.stage3_space                # every family's default shape at 100k, 50k, 25k
    .venv/Scripts/python -m experiments.stage3_space --precompute   # fill the fit cache (once, before the plan)
"""
import functools
import json
import os
import subprocess
import sys

from experiments.common import PARAM_LIMIT, PIPELINES_DIR, REPO_ROOT, config_hash, read_json, venv_python, write_json
from experiments.count_params import n_params

FIT_CACHE = os.path.join(PIPELINES_DIR, 'stage3_arch', 'fit_cache.json')
BUDGETS = (PARAM_LIMIT, 50_000, 25_000)

FAMILIES = ('simple_cnn', 'resnet', 'mobilenetv2', 'ghostnet', 'shufflenetv2', 'convnext', 'convmixer', 'vit')
# families that take an `attention` argument (squeeze-excitation / ECA / CBAM in every block)
ATTENTION_FAMILIES = ('simple_cnn', 'resnet', 'mobilenetv2', 'ghostnet', 'shufflenetv2', 'convnext', 'convmixer')
ATTENTION_KINDS = (None, 'se', 'eca', 'cbam')

# The searched shape choices: every one is categorical (small discrete sets).
# growth = channel multiplier from one stage to the next; b1-b3 / d1-d3 = blocks per stage.
SPACE = {
    'simple_cnn': {'convs': [1, 2, 3], 'kernel': [3, 5], 'growth': [1.5, 2.0]},
    'resnet': {'b1': [1, 2, 3], 'b2': [1, 2, 3], 'b3': [1, 2, 3], 'kernel': [3, 5], 'growth': [1.5, 2.0]},
    'mobilenetv2': {'b1': [1, 2], 'b2': [1, 2, 3, 4], 'b3': [1, 2, 3, 4], 'expansion': [2, 4, 6], 'kernel': [3, 5],
                    'activation': ['relu6', 'hardswish'], 'attention': [None, 'se'], 'growth': [1.5, 2.0]},
    'ghostnet': {'b1': [1, 2, 3], 'b2': [1, 2, 3], 'b3': [1, 2, 3], 'expansion': [2, 3, 4, 6], 'kernel': [3, 5],
                 'attention': [None, 'se'], 'growth': [1.5, 2.0]},
    'shufflenetv2': {'b1': [1, 2, 3, 4], 'b2': [1, 2, 3, 4], 'b3': [1, 2, 3, 4], 'kernel': [3, 5],
                     'growth': [1.5, 2.0]},
    'convnext': {'d1': [1, 2, 3], 'd2': [1, 2, 3], 'd3': [1, 2, 3], 'kernel': [3, 5, 7], 'mlp_ratio': [2, 3, 4],
                 'stem': ['conv', 'patch2']},
    'convmixer': {'depth': [4, 6, 8, 10, 12], 'kernel': [3, 5, 7, 9], 'patch': [1, 2]},
    'vit': {'depth': [2, 3, 4, 5, 6, 8], 'heads': [2, 4], 'mlp_ratio': [2, 4], 'stem': ['conv', 'patch'],
            'patch': [2, 4]},
}

# Hand-picked starting shape of every family (the usual textbook layout, scaled to 28x28 images):
# used for the learning-rate check and added to the search as its first trial.
DEFAULT_SHAPE = {
    'simple_cnn': {'convs': 2, 'kernel': 3, 'growth': 2.0},                 # VGG-style: 2 convs per stage
    'resnet': {'b1': 2, 'b2': 2, 'b3': 2, 'kernel': 3, 'growth': 2.0},        # ResNet-14 (CIFAR-style ResNet)
    'mobilenetv2': {'b1': 1, 'b2': 2, 'b3': 2, 'expansion': 4, 'kernel': 3, 'activation': 'relu6',
                    'attention': None, 'growth': 2.0},
    'ghostnet': {'b1': 2, 'b2': 2, 'b3': 2, 'expansion': 3, 'kernel': 3, 'attention': None, 'growth': 2.0},
    'shufflenetv2': {'b1': 2, 'b2': 3, 'b3': 2, 'kernel': 3, 'growth': 2.0},
    'convnext': {'d1': 2, 'd2': 2, 'd3': 2, 'kernel': 7, 'mlp_ratio': 4, 'stem': 'conv'},
    'convmixer': {'depth': 8, 'kernel': 7, 'patch': 2},
    'vit': {'depth': 6, 'heads': 4, 'mlp_ratio': 2, 'stem': 'conv', 'patch': 4},
}

STEM_WIDTH = 16          # mobilenetv2 / ghostnet / shufflenetv2 stem (stride 1: the images are only 28x28)
# fit_width searches an integer u and uses the base width w = u / 2, so that the widest stage (4w for growth 2)
# moves in steps of 2 channels and the parameter count lands close to the budget
WIDTH_RANGE = (8, 2048)


def round_to(x, multiple=2):
    """Round a channel count to a multiple (at least that multiple)."""
    return max(multiple, int(round(x / multiple)) * multiple)


def stage_widths(w, growth, n=3):
    return [round_to(w * growth ** i) for i in range(n)]


def to_model(family, shape, u):
    """Model kwargs (for Net(**model)) of a shape at base width w = u / 2. shape may also hold 'attention'."""
    s, w = dict(shape), u / 2
    attention = s.get('attention')
    if family == 'simple_cnn':
        model = {'channels': stage_widths(w, s['growth']), 'convs_per_stage': s['convs'], 'kernel_size': s['kernel']}
    elif family == 'resnet':
        model = {'widths': stage_widths(w, s['growth']), 'blocks': [s['b1'], s['b2'], s['b3']],
                 'kernel_size': s['kernel']}
    elif family == 'mobilenetv2':
        model = {'widths': stage_widths(w, s['growth']), 'blocks': [s['b1'], s['b2'], s['b3']], 'strides': [1, 2, 2],
                 'expansion': s['expansion'], 'kernel_size': s['kernel'], 'stem_width': STEM_WIDTH,
                 'activation': s['activation']}
    elif family == 'ghostnet':
        model = {'widths': stage_widths(w, s['growth']), 'blocks': [s['b1'], s['b2'], s['b3']], 'strides': [1, 2, 2],
                 'expansion': s['expansion'], 'kernel_size': s['kernel'], 'stem_width': STEM_WIDTH}
    elif family == 'shufflenetv2':
        model = {'widths': stage_widths(w, s['growth']), 'blocks': [s['b1'], s['b2'], s['b3']], 'strides': [1, 2, 2],
                 'kernel_size': s['kernel'], 'stem_width': STEM_WIDTH}
    elif family == 'convnext':
        model = {'widths': stage_widths(w, 2.0), 'depths': [s['d1'], s['d2'], s['d3']], 'kernel_size': s['kernel'],
                 'mlp_ratio': s['mlp_ratio'], 'stem': s['stem']}
    elif family == 'convmixer':
        model = {'width': round_to(w), 'depth': s['depth'], 'kernel_size': s['kernel'], 'patch_size': s['patch']}
    elif family == 'vit':
        model = {'dim': round_to(w, s['heads']), 'depth': s['depth'], 'heads': s['heads'], 'mlp_ratio': s['mlp_ratio'],
                 'stem': s['stem'], 'patch_size': s['patch']}
    else:
        raise ValueError(f'Unknown family {family!r}')
    if attention is not None:
        if family not in ATTENTION_FAMILIES:
            raise ValueError(f'{family} takes no attention argument')
        model['attention'] = attention
    return {'arch': family, **model}


@functools.lru_cache(maxsize=None)
def _count(model_json):
    return n_params(json.loads(model_json))


def count(model):
    """Parameter count (builds the model: imports torch)."""
    return _count(json.dumps(model, sort_keys=True))


def _fit_here(family, shape, budget):
    """The binary search behind fit_width, in this process (imports torch)."""
    lo, hi = WIDTH_RANGE
    if count(to_model(family, shape, lo)) > budget:
        return None
    while lo < hi:   # invariant: width lo fits
        mid = (lo + hi + 1) // 2
        if count(to_model(family, shape, mid)) <= budget:
            lo = mid
        else:
            hi = mid - 1
    model = to_model(family, shape, lo)
    return model, count(model)


# Fits are cached in a file, and missing ones are computed in a short-lived subprocess: importing torch to build
# models would cost the orchestrator about 2.4 GB of committed memory for the whole pipeline, and memory is
# what limits how many runs can share the laptop (stage 3 smoke test, 2026-10-31).
_cache = None


def _fit_key(family, shape, budget):
    return f'{family}|{shape_key(shape)}|{budget}'


def _load_cache():
    global _cache
    if _cache is None:
        _cache = read_json(FIT_CACHE, {}) or {}
    return _cache


def ensure_fits(items):
    """Make sure fit_width has a cached answer for every (family, shape, budget) in items."""
    global _cache
    missing = [(f, s, b) for f, s, b in items if _fit_key(f, s, b) not in _load_cache()]
    if not missing:
        return
    request = f'{FIT_CACHE}.request{os.getpid()}.json'
    write_json(request, missing)
    try:
        subprocess.run([venv_python(), '-m', 'experiments.stage3_space', '--fit', request], cwd=REPO_ROOT,
                       check=True, timeout=1800, capture_output=True)
    finally:
        os.remove(request)
    _cache = None   # re-read what the subprocess added


def fit_width(family, shape, budget=PARAM_LIMIT):
    """Largest base width whose model has at most `budget` parameters: (model kwargs, params), or None if
    even the smallest width is over budget. The parameter count never decreases with the width, so a
    binary search finds it. Answers come from the fit cache (computed in a subprocess when missing)."""
    key = _fit_key(family, shape, budget)
    if key not in _load_cache():
        ensure_fits([(family, shape, budget)])
    hit = _load_cache()[key]
    return None if hit is None else (hit[0], hit[1])


def compute_fits(items):
    """Compute fits in this process and merge them into the cache file."""
    cache = read_json(FIT_CACHE, {}) or {}
    for family, shape, budget in items:
        key = _fit_key(family, shape, budget)
        if key not in cache:
            fit = _fit_here(family, shape, budget)
            cache[key] = None if fit is None else list(fit)
    write_json(FIT_CACHE, cache)


def model_id(model):
    """Short stable name of a model config: family + hash of its kwargs."""
    return f"{model['arch']}-{config_hash(model)[:8]}"


def describe(model):
    """Human-readable one-line summary of a model config (for tables)."""
    parts = []
    for key, value in model.items():
        if key == 'arch':
            continue
        if isinstance(value, list):
            value = '-'.join(str(v) for v in value)
        parts.append(f'{key}={value}')
    return f"{model['arch']} " + ' '.join(parts)


def shape_key(shape):
    return json.dumps(shape, sort_keys=True)


def all_shapes(family):
    """Every shape of a family's space, in a fixed order."""
    import itertools
    keys = list(SPACE[family])
    return [dict(zip(keys, values)) for values in itertools.product(*(SPACE[family][k] for k in keys))]


def propose(family, history, n, seed, budget=PARAM_LIMIT, n_startup=8):
    """
    n new shapes for a family, chosen by Optuna's TPE sampler from the shapes tried so far.

    history: list of (shape, final val acc), value None for a run that failed. Returns a list of
    (shape, model kwargs, params). The study is rebuilt from the history on every call with a fixed seed, so
    the same history always gives the same proposals (the orchestrator calls this again when it resumes).
    - fewer than n_startup completed trials: random shapes (TPE's start-up phase)
    - a proposal that repeats a tried shape is told its known value and not run again; a shape that cannot fit
      the budget is told as failed
    - when no more than n untried shapes are left (the small spaces), all of them are returned
    """
    import random

    import optuna
    from optuna.distributions import CategoricalDistribution
    from optuna.trial import TrialState, create_trial
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    space = SPACE[family]
    tried = {}
    for shape, value in history:
        tried.setdefault(shape_key({k: shape[k] for k in space}), value)
    untried = [s for s in all_shapes(family) if shape_key(s) not in tried]
    if len(untried) <= n:
        return [(s, *fit) for s in untried for fit in [fit_width(family, s, budget)] if fit]

    dists = {k: CategoricalDistribution(v) for k, v in space.items()}
    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=n_startup, multivariate=True,
                                         constant_liar=True)   # spreads out the proposals of one batch
    study = optuna.create_study(direction='maximize', sampler=sampler)
    for key, value in tried.items():
        params = json.loads(key)
        if value is None:
            study.add_trial(create_trial(params=params, distributions=dists, state=TrialState.FAIL))
        else:
            study.add_trial(create_trial(params=params, distributions=dists, value=value))

    proposals, pending = [], set()
    for _ in range(50 * n):
        if len(proposals) == n:
            break
        trial = study.ask(dists)
        shape = {k: trial.params[k] for k in space}
        key = shape_key(shape)
        fit = fit_width(family, shape, budget)
        if fit is None or key in pending:
            study.tell(trial, state=TrialState.FAIL)
        elif key in tried and tried[key] is not None:
            study.tell(trial, tried[key])      # already run: give TPE its result, don't run it again
        elif key in tried:
            study.tell(trial, state=TrialState.FAIL)
        else:
            pending.add(key)                   # left running: constant_liar treats it as a bad result
            proposals.append((shape, *fit))
    if len(proposals) < n:                     # TPE kept repeating itself: fill up with random untried shapes
        rest = [s for s in untried if shape_key(s) not in pending]
        random.Random(seed).shuffle(rest)
        for shape in rest:
            fit = fit_width(family, shape, budget)
            if len(proposals) < n and fit:
                proposals.append((shape, *fit))
    return proposals


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--fit':          # called by ensure_fits
        compute_fits([tuple(item) for item in read_json(sys.argv[2])])
        return
    if len(sys.argv) == 2 and sys.argv[1] == '--precompute':   # every shape of every space, every budget
        items = [(f, s, b) for f in FAMILIES for s in all_shapes(f) for b in BUDGETS]
        print(f'{len(items)} fits ...', flush=True)
        compute_fits(items)
        cache = read_json(FIT_CACHE, {})
        print(f'done: {len(cache)} cached, {sum(v is None for v in cache.values())} do not fit')
        return
    for family in FAMILIES:
        for budget in BUDGETS:
            fit = fit_width(family, DEFAULT_SHAPE[family], budget)
            if fit is None:
                print(f'{family:<13} {budget:>7,}  does not fit')
            else:
                model, params = fit
                print(f'{family:<13} {budget:>7,}  {params:>7,}  {describe(model)}')


if __name__ == '__main__':
    main()
