"""
Stage 3 smoke test: every family's default shape at 100k parameters, plus the most expensive shape of the
search spaces, trained for 2 epochs on the hold-out split with 3 runs sharing the GPU. Checks that every
family trains through the real pipeline, and measures the steady epoch time (epoch 2) that sets
EXPECTED_MINUTES in stage3_arch.py.
"""
from experiments import stage3_space as space
from experiments.pipeline import Stage, make_run
from experiments.plans.stage3_arch import STANDARD

PLAN = 'stage3_smoke'

HEAVY = {   # the slowest corner of each search space (most blocks, largest kernels, highest resolution)
    'resnet': {'b1': 3, 'b2': 3, 'b3': 3, 'kernel': 5, 'growth': 1.5},
    'mobilenetv2': {'b1': 2, 'b2': 4, 'b3': 4, 'expansion': 6, 'kernel': 5, 'activation': 'hardswish',
                    'attention': 'se', 'growth': 1.5},
    'shufflenetv2': {'b1': 4, 'b2': 4, 'b3': 4, 'kernel': 5, 'growth': 1.5},
    'convnext': {'d1': 3, 'd2': 3, 'd3': 3, 'kernel': 7, 'mlp_ratio': 4, 'stem': 'conv'},
    'convmixer': {'depth': 12, 'kernel': 9, 'patch': 1},
    'vit': {'depth': 8, 'heads': 4, 'mlp_ratio': 2, 'stem': 'patch', 'patch': 2},
}


def runs(ctx):
    out = []
    shapes = [(f, space.DEFAULT_SHAPE[f], 'default') for f in space.FAMILIES]
    shapes += [(f, shape, 'heavy') for f, shape in HEAVY.items()]
    for family, shape, kind in shapes:
        model, params = space.fit_width(family, shape, 100_000)
        out.append(make_run(f'{space.model_id(model)}_{kind}_w3', model, dict(STANDARD, n_epochs=2, learning_rate=1e-2),
                            split='holdout', seed=0, expected_minutes=6, save_weights=False,
                            tags={'family': family, 'kind': kind, 'shape': shape, 'desc': space.describe(model)}))
    return out


def stages():
    return [Stage('smoke', runs=runs)]
