"""
Stage 1 self-test of the failure handling: every run here is MEANT to fail, and the final report must
list each one with its reason (nothing may be skipped silently).
- over budget: the starter MLP (101,770 parameters) -> failed at once, not retried
- timeout: 50 epochs with a 25-second limit -> killed, retried, failed after 3 attempts
- bad config: an unknown training argument -> fails, retried, failed after 3 attempts
plus one run that should succeed, to check that failures do not block the rest.
"""
from experiments.pipeline import Stage, make_run

PLAN = 'stage1_selftest'

TRAIN = {'n_epochs': 1, 'batch_size': 256, 'learning_rate': 1e-3, 'num_workers': 0, 'amp': True}


def runs(ctx):
    return [
        make_run('over_budget_mlp128', {'arch': 'mlp', 'hidden_size': 128}, TRAIN, split='holdout'),
        make_run('timeout_cnn', {'arch': 'simple_cnn'}, dict(TRAIN, n_epochs=50), split='holdout', timeout_s=25),
        make_run('bad_config', {'arch': 'simple_cnn'}, dict(TRAIN, not_an_argument=1), split='holdout'),
        make_run('ok_cnn', {'arch': 'simple_cnn'}, TRAIN, split='holdout'),
    ]


def stages():
    return [Stage('failures', runs=runs)]
