"""Two epochs on all training images, followed by checks and publication to a smoke-only path."""
import os

from experiments.common import REPO_ROOT, read_json, venv_python
from experiments.pipeline import Pause, Stage, make_run

PLAN = 'stage6_smoke'


def final_config():
    cfg = read_json(os.path.join(REPO_ROOT, 'logs', 'pipelines', 'stage5_cv', 'final_config.json'))
    if not isinstance(cfg, dict) or cfg.get('name') != 'mbv2-e3416c4c_e200':
        raise ValueError('Stage 6 requires stage 5 final_config.json with name mbv2-e3416c4c_e200')
    return cfg


def finish(ctx):
    spec = ctx.specs('train')[0]
    if ctx.summary(spec) is None:
        return Pause('Smoke training has no summary; inspect the run before publishing weights')
    code = ctx.run_command([venv_python(), '-m', 'experiments.stage6_finish', '--plan', PLAN,
                            '--run-id', spec['run_id'], '--publish-to',
                            'logs/runs/stage6_smoke/published_weights.pth', '--min-train-acc', '0.3'],
                           20 * 60, 'stage6_finish')
    ctx.log(f'stage6_finish: exit code {code}')
    if code != 0:
        return Pause('Smoke weights checks did not finish successfully; '
                     'see logs/pipelines/stage6_smoke/stage6_finish.log')
    return None


def stages():
    cfg = final_config()
    train = dict(cfg['train'], n_epochs=2)
    return [Stage('train', runs=[make_run(cfg['name'], cfg['model'], train, split='full', seed=0,
                                        expected_minutes=5,
                                        tags={'stage': 'smoke', 'source': 'stage 5 final_config.json',
                                              'desc': cfg['desc']})], after=finish)]
