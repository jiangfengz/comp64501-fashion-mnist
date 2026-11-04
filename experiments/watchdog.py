"""Check pipelines every ten minutes; account for a recovery before killing or restarting anything."""
import argparse
import glob
import os
import subprocess
import time

from experiments.common import (CREATE_NO_WINDOW, PIPELINES_DIR, REPO_ROOT, RUNS_DIR, now_iso, parse_iso,
                                process_matches, read_json, run_process_records, terminate_processes,
                                update_status, venv_python)
from experiments.notify import pipeline_end

HEARTBEAT_LIMIT_S = 10 * 60
CHECK_PERIOD_S = 10 * 60
RECOVERY_GRACE_S = 5 * 60
# Heartbeat limit 10 min + check period 10 min + recovery grace 5 min = 25 min < wait.py's 30 min.
MAX_RESTARTS_PER_STAGE = 2
DETACHED_PROCESS, CREATE_NEW_PROCESS_GROUP, CREATE_BREAKAWAY_FROM_JOB = 0x8, 0x200, 0x01000000


def log(msg):
    os.makedirs(PIPELINES_DIR, exist_ok=True)
    with open(os.path.join(PIPELINES_DIR, 'watchdog.log'), 'a', encoding='utf-8') as f:
        f.write(f'[{now_iso()}] {msg}\n')


def age_seconds(value, now):
    try:
        return now - parse_iso(value).timestamp() if value else float('inf')
    except (TypeError, ValueError):
        return float('inf')


def decision(status, stop_present, alive, now=None, heartbeat_limit_s=HEARTBEAT_LIMIT_S):
    """Pure watchdog table: (None | restart | failed, reason)."""
    now = time.time() if now is None else now
    if not status or stop_present or status.get('desired_state', 'running') != 'running':
        return None, ''
    state = status.get('state')
    if state == 'running':
        age = age_seconds(status.get('last_heartbeat'), now)
        if alive and age <= heartbeat_limit_s:
            return None, ''
        reason = 'orchestrator is gone or PID reused' if not alive else f'no heartbeat for {age / 60:.1f} min'
    elif state == 'interrupted':
        if alive or age_seconds(status.get('recovering_since'), now) < RECOVERY_GRACE_S:
            return None, ''
        reason = 'recovery did not produce a live orchestrator within the grace period'
    else:
        return None, ''
    stage = str(status.get('stage'))
    counts = status.get('watchdog_restarts', status.get('restarts', {})) or {}
    if counts.get(stage, 0) >= MAX_RESTARTS_PER_STAGE:
        return 'failed', f'watchdog gave up: {reason}; already restarted twice in stage {stage}'
    return 'restart', reason


def restart(status):
    """Issue a start request; only the new entry's heartbeat/attempt clears recovering_since."""
    task = status.get('task_name')
    if task and os.name == 'nt':
        try:
            result = subprocess.run(['schtasks', '/Run', '/TN', task], capture_output=True, text=True,
                                    timeout=30, creationflags=CREATE_NO_WINDOW)
            if result.returncode == 0:
                return f'requested scheduled task {task}'
            log(f'schtasks /Run {task} failed: {result.stdout.strip()} {result.stderr.strip()}')
        except (OSError, subprocess.TimeoutExpired) as e:
            log(f'schtasks /Run {task} failed: {e}; starting directly')
    plan_file, parallel = status['argv'][0], status['argv'][1]
    args = [venv_python(windowless=True), '-m', 'experiments.orchestrate',
            '--plan', plan_file, '--parallel', str(parallel)]
    if task:
        args += ['--task-name', task]
    flags = (DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB | CREATE_NO_WINDOW
             if os.name == 'nt' else 0)
    kwargs = dict(cwd=REPO_ROOT, close_fds=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                  stderr=subprocess.DEVNULL, start_new_session=os.name != 'nt')
    try:
        proc = subprocess.Popen(args, creationflags=flags, **kwargs)
    except OSError:
        proc = subprocess.Popen(args, creationflags=flags & ~CREATE_BREAKAWAY_FROM_JOB, **kwargs)
    return f'start requested for orchestrator pid {proc.pid}'


def check(status_path, stale_minutes=HEARTBEAT_LIMIT_S / 60, dry_run=False):
    stop_path = os.path.join(os.path.dirname(status_path), 'STOP')
    action_taken = []

    def account(status):
        action, reason = decision(status, os.path.exists(stop_path),
                                  process_matches(status.get('pid'), status.get('pid_create_time')),
                                  heartbeat_limit_s=stale_minutes * 60)
        if not action:
            return None
        action_taken.append((action, reason))
        if dry_run:
            return None
        if action == 'failed':
            return {'state': 'failed', 'message': reason, 'reason': reason}
        stage = str(status.get('stage'))
        counts = dict(status.get('watchdog_restarts', status.get('restarts', {})) or {})
        counts[stage] = counts.get(stage, 0) + 1
        message = f'watchdog: {reason}; restart {counts[stage]}/{MAX_RESTARTS_PER_STAGE} in stage {stage}'
        return {'state': 'interrupted', 'recovering_since': now_iso(), 'watchdog_restarts': counts,
                'desired_state': 'running', 'message': message, 'reason': reason}

    # Decisions and accounting share one short status lock. No external commands run while holding it.
    status = update_status(status_path, account)
    if not action_taken:
        return None
    action, reason = action_taken[0]
    plan = status.get('plan') or os.path.basename(os.path.dirname(status_path))
    if dry_run:
        return f'{plan}: would {action} ({reason})'
    log(f'{plan}: {action}: {reason}')
    if action == 'failed':
        try:
            result = pipeline_end(plan, 'failed', status.get('audit'), reason)
            log(f'{plan}: notification {result}')
        except Exception as e:
            log(f'{plan}: notification error: {e}')
        return f'{plan}: {reason}'
    records = [status, *run_process_records(os.path.join(RUNS_DIR, plan))]
    terminate_processes(records, lambda msg: log(f'{plan}: {msg}'))
    latest = read_json(status_path, {}) or {}
    if (os.path.exists(stop_path) or latest.get('desired_state', 'running') != 'running'
            or latest.get('state') != 'interrupted'
            or latest.get('recovering_since') != status.get('recovering_since')):
        log(f'{plan}: restart cancelled because status changed')
        return None
    try:
        how = restart(status)
    except Exception as e:
        # Keep interrupted and recovering_since: the next check consumes the next recovery attempt.
        how = f'restart request failed: {type(e).__name__}: {e}'
    log(f'{plan}: {how}; awaiting a new orchestrator entry')
    return f'{plan}: {how}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stale-minutes', type=float, default=HEARTBEAT_LIMIT_S / 60,
                        help='legacy option; capped at 10 min to preserve the recovery timing bound')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    for path in sorted(glob.glob(os.path.join(PIPELINES_DIR, '*', 'status.json'))):
        try:
            result = check(path, min(HEARTBEAT_LIMIT_S / 60, max(0, args.stale_minutes)), args.dry_run)
        except Exception as e:
            result = f'error checking {path}: {type(e).__name__}: {e}'
            log(result)
        if result:
            print(result)


if __name__ == '__main__':
    main()
