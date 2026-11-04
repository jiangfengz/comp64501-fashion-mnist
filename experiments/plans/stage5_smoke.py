"""Three small training runs followed by a heartbeat-aware hook, launched through launch.ps1."""
from experiments.common import venv_python
from experiments.pipeline import Stage, make_run

PLAN = 'stage5_smoke'
TRAIN = {'n_epochs': 15, 'batch_size': 256, 'learning_rate': 1e-3, 'optimizer': 'adamw',
         'num_workers': 0, 'amp': True}


def hook(ctx):
    code = ctx.run_command([venv_python(), '-c', 'import time; time.sleep(5); print("hook ok")'], 60, 'hook')
    ctx.log(f'hook exit code: {code}')


def stages():
    runs = [make_run('mlp120', {'arch': 'mlp', 'hidden_size': 120}, TRAIN, split='holdout', seed=seed,
                     expected_minutes=2) for seed in (0, 1, 2)]
    return [Stage('train', runs=runs), Stage('hook', after=hook)]
