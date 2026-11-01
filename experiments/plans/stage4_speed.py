"""
Stage 4 speed check: the same six 4-epoch runs (each candidate with stage 3's recipe and with the heaviest
recipe, 2 DataLoader workers) at 2 and then 3 runs sharing the GPU. These small models are limited by how fast the
CPU queues GPU work, so more runs at once may raise the total throughput; the commit charge decides whether 3 fit.
"""
from experiments import stage4_space as space
from experiments.pipeline import Stage, make_run
from experiments.plans.stage4_smoke import HEAVY

PLAN = 'stage4_speed'
EPOCHS = 4


def runs_for(parallel):
    def runs(ctx):
        return [make_run(f'{cand}_{label}_p{parallel}', space.to_model(cand, recipe),
                         dict(space.to_train(cand, recipe, EPOCHS), num_workers=2), split='holdout', seed=0,
                         expected_minutes=6, tags={'cand': cand, 'label': label, 'parallel': parallel})
                for cand in space.CANDIDATES for label, recipe in (('base', space.BASELINE), ('heavy', HEAVY))]
    return runs


def stages():
    return [Stage('p2', runs=runs_for(2), parallel=2), Stage('p3', runs=runs_for(3), parallel=3)]
