"""Check and publish final weights using only the 60,000 training images."""
import argparse
import datetime as dt
import hashlib
import os
from pathlib import Path
import shutil

import torch

import model_calls
import utils
from experiments.common import PIPELINES_DIR, REPO_ROOT, RUNS_DIR, now_iso, read_json, write_json
from submission import engine, fashion_model, fashion_training
from submission.fashion_model import Net
from submission.fashion_training import get_transforms, load_training_data, materialise


def check_defaults(final_config) -> list[str]:
    """Compare the submitted defaults with the recipe selected before final training."""
    import inspect

    failures = []
    model = final_config['model']
    if fashion_model.DEFAULT_ARCH != model['arch']:
        failures.append(f"DEFAULT_ARCH differs from model.arch: {fashion_model.DEFAULT_ARCH!r} != {model['arch']!r}")
    expected_kwargs = {key: value for key, value in model.items() if key != 'arch'}
    if fashion_model.DEFAULT_KWARGS != expected_kwargs:
        failures.append(f'DEFAULT_KWARGS differ from model settings: {fashion_model.DEFAULT_KWARGS!r} != '
                        f'{expected_kwargs!r}')
    parameters = inspect.signature(fashion_training.train_fashion_model).parameters
    for key, expected in final_config['train'].items():
        if key in ('num_workers', 'amp', 'channels_last'):
            continue
        if key not in parameters:
            failures.append(f'train.{key} has no matching function argument')
            continue
        if key == 'augment':
            actual = {k: v for k, v in fashion_training.resolve_augment(None).items() if v}
            expected = {k: v for k, v in expected.items() if v}
        else:
            actual = parameters[key].default
        if actual != expected:
            failures.append(f'train.{key} default differs: {actual!r} != {expected!r}')
    for key in ('val_fraction', 'seed'):
        if parameters[key].default != 0:
            failures.append(f'{key} default must be 0, got {parameters[key].default!r}')
    if fashion_model.FLIP_AVERAGE is not True:
        failures.append('FLIP_AVERAGE must be True')
    return failures


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_record(path):
    record = read_json(path)
    require(isinstance(record, dict), f'missing or invalid JSON object: {path}')
    return record


def load_model(path):
    model = Net()
    model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'), strict=True)
    return model


def evaluate(model, data, device):
    """Use forward in float32, preserving the image order for CPU/GPU and reload comparisons."""
    loader = torch.utils.data.DataLoader(data, batch_size=1000, shuffle=False, num_workers=0)
    model = model.to(device=device, dtype=torch.float32).eval()
    predictions, targets = [], []
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.inference_mode():
            for images, labels in loader:
                images = images.to(device=device, dtype=torch.float32)
                predictions.append(model(images).argmax(1).cpu())
                targets.append(labels.to(device='cpu', dtype=torch.int64))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn
    predictions, targets = torch.cat(predictions), torch.cat(targets)
    return float(predictions.eq(targets).double().mean()), predictions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--publish-to', required=True)
    parser.add_argument('--min-train-acc', type=float, default=0.97)
    parser.add_argument('--require-final-config', action='store_true')
    args = parser.parse_args(argv)
    run_dir = Path(RUNS_DIR) / args.plan / args.run_id
    pipeline_dir = Path(PIPELINES_DIR) / args.plan
    target = Path(args.publish_to)
    if not target.is_absolute():
        target = Path(REPO_ROOT) / target
    temporary = Path(f'{target}.tmp')
    failures = []

    def report(name, passed, detail=''):
        detail = ' '.join(str(detail).splitlines())
        print(f'{"PASS" if passed else "FAIL"} {name}' + (f': {detail}' if detail else ''), flush=True)
        if not passed:
            failures.append(f'{name}: {detail}' if detail else name)

    def checked(name, action):
        try:
            value = action()
        except Exception as error:
            report(name, False, f'{type(error).__name__}: {error}')
            return None
        report(name, True)
        return value

    def failed():
        try:
            temporary.unlink(missing_ok=True)
        except OSError as error:
            failures.append(f'could not remove temporary weights: {error}')
        print('Final weights checks failed:', flush=True)
        for failure in failures:
            print(f'  {failure}', flush=True)
        return 1

    summary = checked('read run summary', lambda: load_record(run_dir / 'summary.json'))
    config = checked('read run config', lambda: load_record(run_dir / 'config.json'))
    final_config = checked('read stage 5 final config',
                           lambda: load_record(Path(PIPELINES_DIR) / 'stage5_cv' / 'final_config.json'))
    if final_config is not None:
        def defaults():
            mismatches = check_defaults(final_config)
            require(not mismatches, '; '.join(mismatches))
        checked('submitted defaults match final config', defaults)
    if args.require_final_config and config is not None and final_config is not None:
        for key in ('model', 'train'):
            report(f'run {key} matches final config', key in final_config and config.get(key) == final_config[key])
        report('run uses the full split', config.get('split') == 'full')

    def copy_weights():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run_dir / 'weights.pth', temporary)
        return temporary

    copied = checked('copy run weights to temporary file', copy_weights)
    model = checked('strict load into fresh default Net', lambda: load_model(temporary)) if copied else None
    params = checked('count default Net parameters', lambda: model_calls.count_parameters(Net()))
    if params is not None:
        if summary is not None:
            report('parameter count matches summary', params == summary.get('params'), f'{params} parameters')
        report('parameter count within 100000', params <= 100_000, f'{params} parameters')
    size = checked('read weights file size', lambda: temporary.stat().st_size) if copied else None
    if size is not None:
        report('weights file smaller than 2 MB', size < 2_000_000, f'{size} bytes')

    cpu = torch.device('cpu')

    def marker_check(action):
        passed, error = action()
        require(passed, error)

    # Fresh instances keep the marker's dummy updates separate from the loaded final weights.
    checks = [
        ('training transforms', lambda: utils.check_valid_transforms(get_transforms('train'), strict=False)),
        ('marker model check', lambda: utils.model_check(Net(), cpu, transforms=get_transforms('train'))),
        ('marker training check', lambda: utils.training_check(Net, cpu, transforms=get_transforms('train'))),
        ('eval transforms', lambda: utils.check_valid_transforms(get_transforms('eval'))),
        ('eval transform determinism', lambda: utils.test_transform_determinism(get_transforms('eval'))),
    ]
    for name, action in checks:
        checked(name, lambda action=action: marker_check(action))

    def training_images():
        dataset = load_training_data()
        require(len(dataset) == 60_000, f'expected 60000 training images, got {len(dataset)}')
        return materialise(engine.SubsetWithTransform(dataset, range(len(dataset)), get_transforms('eval')))

    data = None
    if model is not None:
        data = checked('materialise all training images with eval transforms', training_images)
    cpu_result, gpu_result, agreement = None, None, None
    if model is not None and data is not None:
        cpu_result = checked('CPU float32 forward evaluation', lambda: evaluate(model, data, cpu))
        if cpu_result is not None:
            report('CPU training accuracy meets minimum', cpu_result[0] >= args.min_train_acc,
                   f'{cpu_result[0]:.6f} >= {args.min_train_acc:.6f}')
        if torch.cuda.is_available():
            gpu_result = checked('GPU float32 forward evaluation',
                                 lambda: evaluate(model, data, torch.device('cuda')))
            if cpu_result is not None and gpu_result is not None:
                agreement = float(cpu_result[1].eq(gpu_result[1]).double().mean())
                report('GPU/CPU predictions agree', agreement >= 0.999, f'{agreement:.6f} >= 0.999')
                gap = abs(cpu_result[0] - gpu_result[0])
                report('GPU/CPU accuracies within 0.001', gap <= 0.001,
                       f'CPU {cpu_result[0]:.6f}, GPU {gpu_result[0]:.6f}, gap {gap:.6f}')
        else:
            print('SKIP GPU evaluation: CUDA is unavailable', flush=True)
    if failures:
        return failed()

    record_path = pipeline_dir / 'final_weights.json'
    previous = read_json(record_path, {}) or {}
    archived_previous = previous.get('archived_previous') if isinstance(previous, dict) else None
    new_sha256 = checked('hash temporary weights', lambda: sha256_file(temporary))
    if failures:
        return failed()

    def publish():
        nonlocal archived_previous
        archive = None
        if target.exists():
            old_sha256 = sha256_file(target)
            if old_sha256 != new_sha256:
                stamp = dt.datetime.fromtimestamp(target.stat().st_mtime).strftime('%Y%m%d-%H%M%S')
                archive = pipeline_dir / '_archive' / f'model_weights_{stamp}_{old_sha256[:8]}.pth'
                archive.parent.mkdir(parents=True, exist_ok=True)
                require(not archive.exists(), f'archive already exists, leaving target untouched: {archive}')
                shutil.move(str(target), str(archive))
                archived_previous = archive.relative_to(REPO_ROOT).as_posix()
        try:
            os.replace(temporary, target)
        except OSError:
            if archive is not None and not target.exists():
                shutil.move(str(archive), str(target))
            raise
        require(sha256_file(target) == new_sha256, 'published SHA256 differs from the temporary weights')

    checked('publish weights and verify SHA256', publish)
    if failures:
        return failed()

    def check_reload():
        reloaded = load_model(target)
        first = torch.utils.data.Subset(data, range(2000))
        _, predictions = evaluate(reloaded, first, cpu)
        require(torch.equal(predictions, cpu_result[1][:2000]),
                'published-file CPU predictions differ from the first 2000 pre-publication predictions')

    checked('published-file CPU predictions match on first 2000 images', check_reload)
    if failures:
        return failed()

    def write_record():
        record = {
            'run_id': args.run_id, 'seed': config['seed'], 'sha256': new_sha256, 'size_bytes': size, 'params': params,
            'train_acc_eval_cpu': cpu_result[0],
            'train_acc_eval_gpu': gpu_result[0] if gpu_result is not None else None,
            'gpu_cpu_agreement': agreement,
            **{key: summary[key] for key in ('final_train_acc', 'final_train_loss', 'train_time_s',
                                            'time_per_epoch_s', 'git_commit', 'fingerprint')},
            'finished_at': now_iso(), 'flip_average': fashion_model.FLIP_AVERAGE,
            'archived_previous': archived_previous,
        }
        write_json(record_path, record)

    checked('write final_weights.json', write_record)
    return failed() if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
