"""CPU checks with dummy data only; run with python -m experiments.test_stage6."""
import ast
import copy
import hashlib
from pathlib import Path
import tempfile

import torch

import model_calls
import utils
from experiments import final_test
from experiments.common import REPO_ROOT, read_json, write_json
from experiments.stage6_finish import check_defaults
from submission import fashion_model
from submission.fashion_model import Net
from submission.fashion_training import get_transforms


def check_recipe(cfg):
    assert not check_defaults(cfg), check_defaults(cfg)
    changed = copy.deepcopy(cfg)
    changed['train']['learning_rate'] += 0.001
    changed['model']['dropout'] += 0.01
    changed['train']['augment']['erasing'] += 0.01
    failures = check_defaults(changed)
    for key in ('learning_rate', 'dropout', 'erasing'):
        assert any(key in failure for failure in failures), (key, failures)
    assert fashion_model.FLIP_AVERAGE is True
    print('PASS submitted defaults, changed recipe diagnostics and FLIP_AVERAGE')


def check_architecture(cfg):
    model = Net()
    assert model_calls.count_parameters(model) == 98_450
    default_state = model.state_dict()
    explicit_state = Net(**cfg['model']).state_dict()
    assert default_state.keys() == explicit_state.keys()
    assert all(default_state[key].shape == explicit_state[key].shape for key in default_state)
    print('PASS parameter count and explicit/default model state-dict keys and shapes')


def check_flip():
    torch.manual_seed(123)
    images = torch.randn(4, 1, 28, 28)
    model = Net().eval()
    original = fashion_model.FLIP_AVERAGE
    try:
        fashion_model.FLIP_AVERAGE = True
        with torch.no_grad():
            output = model(images)
            expected = (model.body(images) + model.body(torch.flip(images, dims=[-1]))) / 2
            torch.testing.assert_close(output, expected)
            torch.testing.assert_close(model(torch.flip(images, dims=[-1])), output)

            # Reset the random state so dropout draws are identical in these two training forwards.
            model.train()
            torch.manual_seed(456)
            output = model(images)
            torch.manual_seed(456)
            torch.testing.assert_close(output, model.body(images))

            fashion_model.FLIP_AVERAGE = False
            model.eval()
            torch.testing.assert_close(model(images), model.body(images))
    finally:
        fashion_model.FLIP_AVERAGE = original
    print('PASS eval flip averaging, flip invariance, plain training and runtime constant override')


def check_marker():
    cpu = torch.device('cpu')
    transform = get_transforms('train')
    checks = [
        ('training transforms', lambda: utils.check_valid_transforms(transform, strict=False)),
        ('training check with 30 dummy images', lambda: utils.training_check(Net, cpu, transforms=transform)),
        ('model check', lambda: utils.model_check(Net(), cpu, transforms=transform)),
        ('eval transforms', lambda: utils.check_valid_transforms(get_transforms('eval'))),
        ('eval transform determinism', lambda: utils.test_transform_determinism(get_transforms('eval'))),
    ]
    for name, action in checks:
        passed, error = action()
        assert passed, f'{name}: {error}'
    print('PASS marker training/model checks and transform checks with the new defaults')


def check_preflight():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        weights = root / 'weights.pth'
        record = root / 'final_weights.json'
        started = root / 'test_started.json'
        result = root / 'test_result.json'
        content = b'fake weights for the preflight hash check only'
        weights.write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        write_json(record, {'sha256': digest})

        def snapshot():
            return {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in root.iterdir()}

        def check(expected=None, argument='yes', constant=True):
            before = snapshot()
            reasons = final_test.preflight(argument, constant, weights, record, started, result)
            assert snapshot() == before, 'preflight must not touch files'
            if expected is None:
                assert reasons == [], reasons
            else:
                assert any(expected in reason for reason in reasons), reasons
            return reasons

        check()
        result.write_text('{}', encoding='utf-8')
        check('test_result.json already exists')
        started.write_text('{}', encoding='utf-8')
        reasons = check('test_started.json already exists')
        assert len(reasons) == 2, reasons
        result.unlink()
        check('test_started.json already exists')
        started.unlink()

        record.unlink()
        check('record file is missing')
        write_json(record, {'sha256': '0' * 64})
        check('weights SHA256 differs')
        write_json(record, {'sha256': digest})
        check('disagrees with FLIP_AVERAGE', argument='no')
        check('disagrees with FLIP_AVERAGE', constant=False)
        check(argument='no', constant=False)

        weights.unlink()
        check('cannot read weights')
        weights.write_bytes(content)
        record.write_text('{', encoding='utf-8')
        check('cannot read final weights record')
        write_json(record, {})
        check('record has no SHA256')
        write_json(record, {'sha256': digest})
        check()
    print('PASS one-shot preflight refusals, matching hashes and no file changes')


def check_sources():
    experiments = Path(REPO_ROOT) / 'experiments'
    assert 'train=False' not in (experiments / 'stage6_finish.py').read_text(encoding='utf-8')
    smoke = (experiments / 'plans' / 'stage6_smoke.py').read_text(encoding='utf-8')
    assert 'final_test' not in smoke
    for name in ('stage6_final.py', 'stage6_smoke.py'):
        source = (experiments / 'plans' / name).read_text(encoding='utf-8')
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                imports = [node.module or '']
            else:
                continue
            assert all(module.split('.')[0] not in ('torch', 'submission') for module in imports), name
    print('PASS training-only finish script, smoke isolation and light plan imports')


def main():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        cfg = read_json(Path(REPO_ROOT) / 'logs' / 'pipelines' / 'stage5_cv' / 'final_config.json')
        assert isinstance(cfg, dict)
        check_recipe(cfg)
        check_architecture(cfg)
        check_flip()
        check_marker()
        check_preflight()
        check_sources()
        print('ALL PASSED')
    finally:
        torch.set_num_threads(previous_threads)


if __name__ == '__main__':
    main()
