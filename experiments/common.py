"""Small helpers shared by the experiment scripts: paths, atomic JSON files, process checks."""
import datetime as dt
import hashlib
import json
import os
import subprocess

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS_DIR = os.path.join(REPO_ROOT, 'logs')
RUNS_DIR = os.path.join(LOGS_DIR, 'runs')            # logs/runs/<plan>/<run_id>/
PIPELINES_DIR = os.path.join(LOGS_DIR, 'pipelines')  # logs/pipelines/<plan>/status.json
PARAM_LIMIT = 100_000


def now_iso():
    return dt.datetime.now().astimezone().isoformat(timespec='seconds')


def parse_iso(text):
    return dt.datetime.fromisoformat(text)


def write_json(path, data):
    """Write JSON atomically (temp file + rename), so a reader never sees half a file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.tmp{os.getpid()}'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, default=str)
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def git_commit():
    try:
        out = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=REPO_ROOT, capture_output=True,
                             text=True, timeout=20)
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', 'submission'], cwd=REPO_ROOT,
                               capture_output=True, text=True, timeout=20).stdout.strip()
        return out.stdout.strip() + ('+dirty' if dirty else '')
    except Exception:
        return 'unknown'


def pid_alive(pid):
    """True if a process with this pid is running (Windows and POSIX)."""
    if not pid:
        return False
    if os.name == 'nt':
        import ctypes
        PROCESS_QUERY_LIMITED_INFORMATION, STILL_ACTIVE = 0x1000, 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return bool(ok) and code.value == STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def kill_tree(pid):
    """Kill a process and all its children (DataLoader workers included)."""
    if os.name == 'nt':
        subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'], capture_output=True, timeout=60)
    else:
        import signal
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except OSError:
            pass


def keep_awake(enable=True):
    """Stop Windows from going to sleep while this process runs (idle sleep only; closing the lid still can)."""
    if os.name != 'nt':
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED if enable else ES_CONTINUOUS
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


def venv_python(windowless=False):
    """The repo's virtualenv interpreter (python.exe, or pythonw.exe with no console window)."""
    if os.name == 'nt':
        return os.path.join(REPO_ROOT, '.venv', 'Scripts', 'pythonw.exe' if windowless else 'python.exe')
    return os.path.join(REPO_ROOT, '.venv', 'bin', 'python')
