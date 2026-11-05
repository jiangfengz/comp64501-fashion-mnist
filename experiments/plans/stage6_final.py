"""
Stage 6: final training on all 60,000 images, no validation set, one run, seed fixed before any result.

Flip averaging was decided by the student before the test set was looked at. Then check and publish
the weights, followed by one evaluation on the official test set. Its result is recorded and is not
used for any further choice. The complete pipeline runs unattended.
"""
import os

from experiments.common import REPO_ROOT, read_json, venv_python
from experiments.pipeline import Pause, Stage, make_run

PLAN = 'stage6_final'


def final_config():
    cfg = read_json(os.path.join(REPO_ROOT, 'logs', 'pipelines', 'stage5_cv', 'final_config.json'))
    if not isinstance(cfg, dict) or cfg.get('name') != 'mbv2-e3416c4c_e200':
        raise ValueError('Stage 6 requires stage 5 final_config.json with name mbv2-e3416c4c_e200')
    return cfg


def finish(ctx):
    spec = ctx.specs('final')[0]
    if ctx.summary(spec) is None:
        return Pause('Final training has no summary; inspect the run before publishing weights')
    code = ctx.run_command([venv_python(), '-m', 'experiments.stage6_finish', '--plan', PLAN,
                            '--run-id', spec['run_id'], '--publish-to', 'submission/model_weights.pth',
                            '--min-train-acc', '0.97', '--require-final-config'], 20 * 60, 'stage6_finish')
    ctx.log(f'stage6_finish: exit code {code}')
    if code != 0:
        return Pause('Final weights checks did not finish successfully; '
                     'see logs/pipelines/stage6_final/stage6_finish.log')
    return None


def test(ctx):
    path = os.path.join(ctx.pipeline_dir, 'test_result.json')
    if os.path.exists(path):
        ctx.log('test_result.json already exists; official test evaluation is already recorded')
        return None
    code = ctx.run_command([venv_python(), '-m', 'experiments.final_test', '--flip-average', 'yes'],
                           20 * 60, 'final_test')
    ctx.log(f'final_test: exit code {code}')
    if code != 0:
        return Pause('Official test did not finish successfully; see logs/pipelines/stage6_final/final_test.log. '
                     'A person must look: test_started.json blocks a second evaluation')
    if ctx.dry:
        ctx.log('dry run: official test command skipped; no test_result.json is expected')
        return None
    result = read_json(path)
    if not isinstance(result, dict) or 'accuracy' not in result:
        return Pause('Official test result is missing or invalid; see logs/pipelines/stage6_final/final_test.log. '
                     'A person must look: test_started.json blocks a second evaluation')
    ctx.log(f'Official test accuracy: {result["accuracy"] * 100:.4f}%')
    return None


def stages():
    cfg = final_config()
    return [Stage('final', runs=[make_run(cfg['name'], cfg['model'], cfg['train'], split='full', seed=0,
                                        expected_minutes=90,
                                        tags={'stage': 'final', 'source': 'stage 5 final_config.json',
                                              'desc': cfg['desc']})], after=finish),
            Stage('test', runs=[], after=test)]
