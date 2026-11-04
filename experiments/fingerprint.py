"""Result inputs: submission/*.py, model_calls.py, run_one.py, splits.py, raw training data and splits.

Scheduling, reporting and plan files are deliberately excluded, as is model_weights.pth. Config remains
covered separately by config_hash. Dependency versions are read from metadata without importing torch.
"""
import hashlib
import importlib.metadata
import json
import platform
from functools import lru_cache
from pathlib import Path

from experiments.common import REPO_ROOT


def hash_files(root, paths):
    digest = hashlib.sha256()
    for relative in sorted(Path(p).as_posix() for p in paths):
        name = relative.encode('utf-8')
        digest.update(len(name).to_bytes(8, 'big') + name)
        path = Path(root) / relative
        if not path.is_file():
            digest.update(b'missing\0')
            continue
        if path.suffix == '.py':   # git may rewrite line endings (autocrlf): that is not a code change
            digest.update(b'present\0' + path.read_bytes().replace(b'\r\n', b'\n'))
            continue
        with path.open('rb') as f:
            digest.update(b'present\0' + path.stat().st_size.to_bytes(8, 'big'))
            for block in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(block)
    return digest.hexdigest()


def compute_fingerprint(repo_root=None, code_paths=None, data_paths=None, deps=None):
    """Uncached fingerprint; root, relative input paths and dependency versions are injectable for tests."""
    root = Path(repo_root or REPO_ROOT)
    if code_paths is None:
        code_paths = [p.relative_to(root) for p in (root / 'submission').glob('*.py')]
        code_paths += ['model_calls.py', 'experiments/run_one.py', 'experiments/splits.py']
    if data_paths is None:
        data_paths = ['data/FashionMNIST/raw/train-images-idx3-ubyte',
                      'data/FashionMNIST/raw/train-labels-idx1-ubyte',
                      'experiments/splits/fashion_mnist_splits.npz']
    if deps is None:
        deps = {'python': platform.python_version()}
        for package in ('torch', 'torchvision', 'numpy', 'scikit-learn'):
            try:
                deps[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                deps[package] = 'missing'
    result = {'code': hash_files(root, code_paths), 'data': hash_files(root, data_paths), 'deps': dict(deps)}
    result['digest'] = hashlib.sha256(json.dumps(result, sort_keys=True).encode('utf-8')).hexdigest()
    return result


@lru_cache(maxsize=1)
def run_fingerprint():
    """Fingerprint cached for this process; use compute_fingerprint for the final consistency check."""
    return compute_fingerprint()
