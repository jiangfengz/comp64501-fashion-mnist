"""Stop a pipeline durably, then end its task and recorded processes.

    .venv/Scripts/python -m experiments.stop --plan stage5_cv

Resume with launch.ps1; STOP and desired_state prevent automatic recovery until then.
"""
import argparse
import os
import subprocess

from experiments.common import (CREATE_NO_WINDOW, PIPELINES_DIR, RUNS_DIR, now_iso, run_process_records,
                                terminate_processes, update_status)


def stop_task(task):
    if os.name == 'nt':
        result = subprocess.run(['schtasks', '/End', '/TN', task], capture_output=True, text=True,
                                timeout=30, creationflags=CREATE_NO_WINDOW)
        return f'task stop exit {result.returncode}: {result.stdout.strip()} {result.stderr.strip()}'
    return 'scheduled task stop is Windows-only'


def stop(plan):
    directory = os.path.join(PIPELINES_DIR, plan)
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, 'status.json')

    def log(message):
        print(message)
        with open(os.path.join(directory, 'stop.log'), 'a', encoding='utf-8') as f:
            f.write(f'[{now_iso()}] {message}\n')

    with open(os.path.join(directory, 'STOP'), 'w', encoding='utf-8') as f:
        f.write(now_iso() + '\n')
    status = update_status(path, desired_state='stopped')
    records = [status, *run_process_records(os.path.join(RUNS_DIR, plan))]
    log(f'{plan}: STOP written; desired_state stopped')
    try:
        log(stop_task(f'COMP64501-{plan}'))
    except (OSError, subprocess.TimeoutExpired) as e:
        log(f'task stop failed: {e}; continuing process cleanup')
    terminate_processes(records, log)
    update_status(path, state='stopped', message=f'stopped by hand at {now_iso()}')
    log(f'{plan}: stopped; relaunch with launch.ps1 to resume')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--plan', required=True)
    args = parser.parse_args()
    return stop(args.plan)


if __name__ == '__main__':
    raise SystemExit(main())
