"""
Stop a running pipeline for good: end its scheduled task, kill the orchestrator and its runs, and set its state
to 'stopped', so that the watchdog does not restart it (the watchdog restarts any pipeline whose state is
'running' but whose orchestrator is gone).

    .venv/Scripts/python -m experiments.stop --plan stage3_arch

Resume later with the usual launch.ps1 command: completed runs are skipped, killed ones are rerun.
"""
import argparse
import os
import subprocess

from experiments.common import PIPELINES_DIR, RUNS_DIR, kill_tree, now_iso, pid_alive, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--plan', required=True, help='plan name, e.g. stage3_arch')
    args = parser.parse_args()
    status_path = os.path.join(PIPELINES_DIR, args.plan, 'status.json')
    status = read_json(status_path)
    if status is None:
        raise SystemExit(f'No status.json for plan {args.plan}')

    if os.name == 'nt':
        subprocess.run(['powershell', '-NoProfile', '-Command',
                        f"Stop-ScheduledTask -TaskName COMP64501-{args.plan} -ErrorAction SilentlyContinue"],
                       capture_output=True, timeout=60)
    # the state goes first, so that a watchdog check in between does not restart the pipeline
    status.update(state='stopped', message=f'stopped by hand at {now_iso()}')
    write_json(status_path, status)
    if pid_alive(status.get('pid')):
        kill_tree(status['pid'])
        print(f"killed orchestrator {status['pid']}")
    runs_dir = os.path.join(RUNS_DIR, args.plan)
    for run_id in sorted(os.listdir(runs_dir)) if os.path.isdir(runs_dir) else []:
        run_status = read_json(os.path.join(runs_dir, run_id, 'status.json')) or {}
        if run_status.get('state') == 'running' and pid_alive(run_status.get('pid')):
            kill_tree(run_status['pid'])
            print(f'killed run {run_id} (pid {run_status["pid"]})')
    print(f'{args.plan}: stopped; relaunch with launch.ps1 to resume')


if __name__ == '__main__':
    main()
