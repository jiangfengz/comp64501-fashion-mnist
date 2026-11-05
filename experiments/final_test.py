"""One official test evaluation, guarded by durable start and result records. Do not use for selection."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from experiments.common import REPO_ROOT, git_commit, now_iso, write_json


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def preflight(flip_argument, flip_constant, weights_path, record_path, started_path, result_path) -> list[str]:
    """Return every refusal reason without writing files or accessing any dataset."""
    reasons = []
    if Path(result_path).exists():
        reasons.append('test_result.json already exists; a person must look at it and decide')
    if Path(started_path).exists():
        reasons.append('test_started.json already exists; a person must look at it and decide')
    record = None
    try:
        with open(record_path, encoding='utf-8') as handle:
            record = json.load(handle)
        if not isinstance(record, dict) or not record.get('sha256'):
            reasons.append('final weights record has no SHA256')
            record = None
    except FileNotFoundError:
        reasons.append('final weights record file is missing')
    except (OSError, ValueError) as error:
        reasons.append(f'cannot read final weights record: {error}')
    try:
        actual_sha256 = sha256_file(weights_path)
        if record is not None and actual_sha256 != record['sha256']:
            reasons.append('weights SHA256 differs from the final weights record')
    except OSError as error:
        reasons.append(f'cannot read weights: {error}')
    expected_argument = 'yes' if flip_constant else 'no'
    if flip_argument != expected_argument:
        reasons.append(f'--flip-average {flip_argument} disagrees with FLIP_AVERAGE={flip_constant!r}')
    return reasons


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flip-average', choices=('yes', 'no'), required=True)
    pipeline = Path(REPO_ROOT) / 'logs' / 'pipelines' / 'stage6_final'
    parser.add_argument('--weights', type=Path, default=Path(REPO_ROOT) / 'submission' / 'model_weights.pth')
    parser.add_argument('--record', type=Path, default=pipeline / 'final_weights.json')
    parser.add_argument('--started', type=Path, default=pipeline / 'test_started.json')
    parser.add_argument('--result', type=Path, default=pipeline / 'test_result.json')
    args = parser.parse_args(argv)

    import torch
    from submission import fashion_model

    reasons = preflight(args.flip_average, fashion_model.FLIP_AVERAGE,
                        args.weights, args.record, args.started, args.result)
    if reasons:
        for reason in reasons:
            print(f'REFUSED: {reason}', flush=True)
        return 2
    with args.record.open(encoding='utf-8') as handle:
        weights_sha256 = json.load(handle)['sha256']
    started = {'started_at': now_iso(), 'flip_average': fashion_model.FLIP_AVERAGE, 'sha256': weights_sha256}
    args.started.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Exclusive creation also blocks simultaneous launches. Even a partial marker prevents a retry.
        with args.started.open('x', encoding='utf-8') as handle:
            json.dump(started, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError:
        print('REFUSED: test_started.json already exists; a person must look at it and decide', flush=True)
        return 2

    from torchvision.datasets import FashionMNIST

    from model_calls import count_parameters
    from submission.fashion_training import get_transforms

    model = fashion_model.Net()
    model.load_state_dict(torch.load(args.weights, weights_only=True, map_location='cpu'), strict=True)
    if sha256_file(args.weights) != weights_sha256:
        raise RuntimeError('Weights changed while loading; test_started.json blocks a second evaluation')
    params = count_parameters(model)
    model = model.to(device=torch.device('cpu'), dtype=torch.float32).eval()
    dataset = FashionMNIST(root='./data', train=False, download=True, transform=get_transforms('eval'))
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    predictions_cpu, targets = [], []
    plain_correct = 0
    # Both reported variants use this single CPU pass; the preselected forward accuracy always counts.
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device='cpu', dtype=torch.float32)
            labels = labels.to(device='cpu', dtype=torch.int64)
            predictions_cpu.append(model(images).argmax(1))
            plain_correct += model.body(images).argmax(1).eq(labels).sum().item()
            targets.append(labels)
    predictions_cpu, targets = torch.cat(predictions_cpu), torch.cat(targets)
    accuracy = predictions_cpu.eq(targets).sum().item() / len(targets)
    confusion = torch.bincount(targets * 10 + predictions_cpu, minlength=100).reshape(10, 10)
    recall = [confusion[c, c].item() / confusion[c].sum().item() if confusion[c].sum().item() else None
              for c in range(10)]

    accuracy_gpu, agreement = None, None
    if torch.cuda.is_available():
        model = model.to(device=torch.device('cuda'), dtype=torch.float32).eval()
        gpu_predictions = []
        old_matmul = torch.backends.cuda.matmul.allow_tf32
        old_cudnn = torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            with torch.no_grad():
                for images, _ in loader:
                    images = images.to(device='cuda', dtype=torch.float32)
                    gpu_predictions.append(model(images).argmax(1).cpu())
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_matmul
            torch.backends.cudnn.allow_tf32 = old_cudnn
        predictions_gpu = torch.cat(gpu_predictions)
        accuracy_gpu = predictions_gpu.eq(targets).sum().item() / len(targets)
        agreement = predictions_gpu.eq(predictions_cpu).sum().item() / len(targets)

    result = {
        'accuracy': accuracy, 'accuracy_gpu': accuracy_gpu, 'gpu_cpu_agreement': agreement,
        'accuracy_plain_for_record': plain_correct / len(targets),
        'per_class_recall': recall, 'confusion_matrix': confusion.tolist(),
        'n_images': len(targets), 'dtype': 'float32',
        'flip_average': fashion_model.FLIP_AVERAGE, 'sha256': weights_sha256,
        'params': params, 'git_commit': git_commit(), 'finished_at': now_iso(),
    }
    # Predictions in their own small file, so the result record stays readable; written first, as the result is the marker
    torch.save({'predictions_cpu': predictions_cpu.to(torch.int8), 'targets': targets.to(torch.int8)},
               args.result.with_name('test_predictions.pt'))
    write_json(args.result, result)
    print(f'Official test accuracy through Net.forward: {accuracy * 100:.4f}%', flush=True)
    print(f'Plain body accuracy for the write-up only: {result["accuracy_plain_for_record"] * 100:.4f}%',
          flush=True)
    if accuracy_gpu is not None:
        print(f'GPU accuracy: {accuracy_gpu * 100:.4f}%; GPU/CPU prediction agreement: {agreement:.6f}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
