"""Prepare a manual relaunch; launch.ps1 then starts the scheduled task.

    .venv/Scripts/python -m experiments.resume --plan stage5_cv
"""
import argparse
import os

from experiments.common import PIPELINES_DIR, now_iso, process_matches, update_status


def resume(plan):
    directory = os.path.join(PIPELINES_DIR, plan)
    path = os.path.join(directory, 'status.json')
    try:
        os.remove(os.path.join(directory, 'STOP'))
    except FileNotFoundError:
        pass
    if not os.path.exists(path):
        return 0

    def prepare(status):
        changes = {'desired_state': 'running', 'watchdog_restarts': {}}
        if not process_matches(status.get('pid'), status.get('pid_create_time')):
            changes.update(state='interrupted', recovering_since=now_iso())
        return changes
    update_status(path, prepare)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--plan', required=True)
    args = parser.parse_args()
    return resume(args.plan)


if __name__ == '__main__':
    raise SystemExit(main())
