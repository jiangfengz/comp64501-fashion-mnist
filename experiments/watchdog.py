"""
Watchdog for running pipelines. A scheduled task runs it every 10 minutes (see launch.ps1).

    .venv/Scripts/python -m experiments.watchdog [--stale-minutes 15] [--dry-run]

For every logs/pipelines/<plan>/status.json in state 'running' (or 'interrupted' after a failed restart):
- healthy if the orchestrator pid is alive and the heartbeat is fresher than --stale-minutes;
- otherwise: kill the orchestrator if it is alive but hung, mark the state 'interrupted', and restart it
  (it resumes, skipping completed runs) through its scheduled task; at most 2 restarts per stage, after
  which the state becomes 'failed' with the reason, for a person to look at.
Every action is appended to logs/pipelines/watchdog.log.
"""
import argparse
import glob
import os
import subprocess
import time

from experiments.common import (PIPELINES_DIR, REPO_ROOT, kill_tree, now_iso, parse_iso, pid_alive, read_json,
                                venv_python, write_json)

MAX_RESTARTS_PER_STAGE = 2
DETACHED_PROCESS, CREATE_NEW_PROCESS_GROUP, CREATE_BREAKAWAY_FROM_JOB = 0x8, 0x200, 0x01000000


def log(msg):
    os.makedirs(PIPELINES_DIR, exist_ok=True)
    with open(os.path.join(PIPELINES_DIR, 'watchdog.log'), 'a', encoding='utf-8') as f:
        f.write(f'[{now_iso()}] {msg}\n')


def restart(status):
    """Start the orchestrator again: through its scheduled task if it has one, else as a detached process."""
    task = status.get('task_name')
    if task and os.name == 'nt':
        result = subprocess.run(['schtasks', '/Run', '/TN', task], capture_output=True, text=True, timeout=60)
        if result.returncode == 0:
            return f'started scheduled task {task}'
        log(f'schtasks /Run {task} failed ({result.stdout.strip()} {result.stderr.strip()}); starting directly')
    plan_file, parallel = status['argv'][0], status['argv'][1]
    args = [venv_python(windowless=True), '-m', 'experiments.orchestrate', '--plan', plan_file, '--parallel', parallel]
    if task:
        args += ['--task-name', task]
    flags = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB if os.name == 'nt' else 0
    try:
        proc = subprocess.Popen(args, cwd=REPO_ROOT, creationflags=flags, close_fds=True)
    except OSError:  # not allowed to break away from the job: start it inside the job
        proc = subprocess.Popen(args, cwd=REPO_ROOT, creationflags=flags & ~CREATE_BREAKAWAY_FROM_JOB, close_fds=True)
    return f'started orchestrator pid {proc.pid}'


def check(status_path, stale_minutes, dry_run=False):
    status = read_json(status_path)
    if not status or status.get('state') not in ('running', 'interrupted'):
        return None
    alive = pid_alive(status.get('pid'))
    heartbeat = status.get('last_heartbeat')
    age_min = (time.time() - parse_iso(heartbeat).timestamp()) / 60 if heartbeat else float('inf')
    if status['state'] == 'running' and alive and age_min < stale_minutes:
        return None  # healthy

    plan, stage = status.get('plan'), str(status.get('stage'))
    if status['state'] == 'interrupted':
        reason = 'still interrupted after an earlier restart attempt'
    elif not alive:
        reason = f"orchestrator pid {status.get('pid')} is gone but the state is 'running'"
    else:
        reason = f'no heartbeat for {age_min:.0f} min (hung)'
    if dry_run:
        return f'{plan}: would restart ({reason})'

    if alive and status['state'] == 'running':
        kill_tree(status['pid'])
    restarts = status.get('restarts') or {}
    n = restarts.get(stage, 0)
    if n >= MAX_RESTARTS_PER_STAGE:
        status.update(state='failed', message=f'watchdog gave up: {reason}; already restarted {n} times in stage {stage}')
        write_json(status_path, status)
        log(f'{plan}: GAVE UP in stage {stage}: {reason}')
        return status['message']
    restarts[stage] = n + 1
    status.update(state='interrupted', restarts=restarts,
                  message=f'watchdog: {reason}; restart {n + 1}/{MAX_RESTARTS_PER_STAGE} in stage {stage}')
    write_json(status_path, status)
    how = restart(status)
    log(f'{plan}: {reason} -> {how} (restart {n + 1}/{MAX_RESTARTS_PER_STAGE} in stage {stage})')
    return f'{plan}: {how}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stale-minutes', type=float, default=15)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    for path in sorted(glob.glob(os.path.join(PIPELINES_DIR, '*', 'status.json'))):
        try:
            result = check(path, args.stale_minutes, args.dry_run)
        except Exception as e:  # one broken pipeline must not stop the checks of the others
            result = f'error checking {path}: {type(e).__name__}: {e}'
            log(result)
        if result:
            print(result)


if __name__ == '__main__':
    main()
