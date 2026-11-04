"""Small helpers shared by the experiment scripts: paths, atomic JSON files, process checks."""
import datetime as dt
import hashlib
import json
import os
import subprocess
import tempfile
import time
from contextlib import contextmanager

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS_DIR = os.path.join(REPO_ROOT, 'logs')
RUNS_DIR = os.path.join(LOGS_DIR, 'runs')            # logs/runs/<plan>/<run_id>/
PIPELINES_DIR = os.path.join(LOGS_DIR, 'pipelines')  # logs/pipelines/<plan>/status.json
PARAM_LIMIT = 100_000
CREATE_NO_WINDOW = 0x08000000 if os.name == 'nt' else 0


def now_iso():
    return dt.datetime.now().astimezone().isoformat(timespec='seconds')


def parse_iso(text):
    return dt.datetime.fromisoformat(text)


def write_json(path, data):
    """Write JSON atomically (temp file + rename), so a reader never sees half a file."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=parent, suffix='.tmp', encoding='utf-8', delete=False) as f:
            tmp = f.name
            json.dump(data, f, indent=2, default=str)
        deadline = time.monotonic() + 5
        while True:
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)


def read_json(path, default=None):
    deadline = time.monotonic() + 2
    while True:
        try:
            with open(path, encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            return default
        except (json.JSONDecodeError, PermissionError):
            if time.monotonic() >= deadline:
                return default
            time.sleep(0.05)


class SingleInstanceLock:
    """A non-blocking OS lock, released on close or process death; never inherited by children."""

    def __init__(self, path):
        self.path = os.fspath(path)
        self.file = None

    def acquire(self):
        if self.file is not None:
            return True
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        f = open(self.path, 'a+b')
        os.set_inheritable(f.fileno(), False)
        if os.fstat(f.fileno()).st_size == 0:
            f.write(b'\0')
            f.flush()
        f.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            return False
        self.file = f
        return True

    def close(self):
        if self.file is not None:
            # Closing the descriptor releases the OS lock on both platforms.
            self.file.close()
            self.file = None

    def __enter__(self):
        if not self.acquire():
            raise BlockingIOError(f'Already locked: {self.path}')
        return self

    def __exit__(self, *args):
        self.close()


@contextmanager
def state_lock(path, timeout=10):
    """Short-held lock for read/modify/replace of a JSON state file."""
    lock = SingleInstanceLock(f'{path}.lock')
    deadline = time.monotonic() + timeout
    try:
        while not lock.acquire():
            if time.monotonic() >= deadline:
                raise TimeoutError(f'Timed out locking {path}')
            time.sleep(min(0.05, max(0, deadline - time.monotonic())))
        yield
    finally:
        lock.close()


def update_status(path, mutator=None, **fields):
    """Merge changes into the latest state under its lock. A mutator returning None makes no write."""
    with state_lock(path):
        latest = read_json(path, {}) or {}
        changes = mutator(dict(latest)) if mutator is not None else fields
        if changes is not None:
            latest.update(changes)
            write_json(path, latest)
        return latest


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
        kernel = _kernel32()
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        code = ctypes.c_ulong()
        try:
            ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok) and code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def _kernel32():
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetExitCodeProcess.restype = wintypes.BOOL
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    kernel.GetProcessTimes.restype = wintypes.BOOL
    return kernel


def process_create_time(pid) -> float | None:
    """Windows process creation time as Unix seconds; None if unavailable (including POSIX)."""
    if os.name != 'nt' or not pid:
        return None
    import ctypes
    from ctypes import wintypes
    kernel = _kernel32()
    handle = kernel.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return None
    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            return None
        ticks = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
        return ticks / 10_000_000 - 11644473600
    finally:
        kernel.CloseHandle(handle)


def process_matches(pid, create_time=None):
    """Check liveness and, when recorded, creation time to avoid killing a reused PID."""
    if not pid_alive(pid):
        return False
    if create_time is None:
        return True
    actual = process_create_time(pid)
    return actual is not None and abs(actual - float(create_time)) <= 2


def kill_tree(pid, timeout=10):
    """Kill a process and all its children (DataLoader workers included)."""
    if os.name == 'nt':
        result = subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'], capture_output=True,
                                timeout=timeout, creationflags=CREATE_NO_WINDOW)
        if result.returncode and pid_alive(pid):
            raise OSError(f'taskkill failed for pid {pid}: {result.stderr.decode(errors="replace").strip()}')
    else:
        import signal
        try:
            group = os.getpgid(pid)
            if group == pid:  # our children use start_new_session; never kill our own process group
                os.killpg(group, signal.SIGKILL)
            else:
                os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def run_process_records(runs_dir):
    """Only direct run directories: archives are deliberately out of scope."""
    import glob
    records = []
    for path in sorted(glob.glob(os.path.join(runs_dir, '*', 'status.json'))):
        status = read_json(path, {}) or {}
        if status.get('state') == 'running':
            records.append(status)
    return records


def terminate_processes(records, log, timeout=60):
    """Kill recorded identities and wait within one deadline; log any survivors."""
    deadline = time.monotonic() + timeout
    identities = list(dict.fromkeys((r.get('pid'), r.get('pid_create_time')) for r in records if r.get('pid')))
    for pid, created in identities:
        if time.monotonic() >= deadline:
            break
        if process_matches(pid, created):
            try:
                kill_tree(pid, timeout=max(0.1, min(10, deadline - time.monotonic())))
                log(f'kill requested for pid {pid}')
            except (OSError, subprocess.TimeoutExpired) as e:
                log(f'could not kill pid {pid}: {e}')
    while True:
        alive = [(pid, ct) for pid, ct in identities if process_matches(pid, ct)]
        if not alive or time.monotonic() >= deadline:
            break
        time.sleep(min(0.5, max(0, deadline - time.monotonic())))
    for pid, _ in alive:
        log(f'STILL ALIVE pid {pid} after termination deadline')
    return alive


def keep_awake(enable=True):
    """Stop Windows from going to sleep while this process runs (idle sleep only; closing the lid still can)."""
    if os.name != 'nt':
        return True
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED if enable else ES_CONTINUOUS
    setter = ctypes.windll.kernel32.SetThreadExecutionState
    setter.argtypes = [ctypes.c_uint]
    setter.restype = ctypes.c_uint
    return bool(setter(flags))


def venv_python(windowless=False):
    """The repo's virtualenv interpreter (python.exe, or pythonw.exe with no console window)."""
    if os.name == 'nt':
        return os.path.join(REPO_ROOT, '.venv', 'Scripts', 'pythonw.exe' if windowless else 'python.exe')
    return os.path.join(REPO_ROOT, '.venv', 'bin', 'python')
