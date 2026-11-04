"""
Print the state of every pipeline in one line each (quick check, returns at once).

    .venv/Scripts/python -m experiments.status [plan]
"""
import glob
import os
import sys
import time

from experiments.common import PIPELINES_DIR, parse_iso, process_matches, read_json


def describe(status, stop_present=False):
    age = time.time() - parse_iso(status['last_heartbeat']).timestamp() if status.get('last_heartbeat') else None
    alive = process_matches(status.get('pid'), status.get('pid_create_time'))
    parts = [f"{status.get('plan')}: {status.get('state')}",
             f"stage {status.get('stage')} ({(status.get('stage_index') or 0) + 1}/{status.get('n_stages')})",
             f"done {status.get('done')}/{status.get('total')}, failed {status.get('failed')}",
             f"running {len(status.get('running') or [])}, queued {status.get('queued', 0)}",
             f"desired {status.get('desired_state', 'running')}",
             f"eta {status.get('eta_minutes')} min ({status.get('eta')})",
             f"pid {status.get('pid')} {'alive' if alive else 'gone'}",
             f"heartbeat {age / 60:.1f} min ago" if age is not None else 'no heartbeat']
    restarts = status.get('watchdog_restarts', status.get('restarts', {}))
    if restarts:
        parts.append(f'watchdog restarts {restarts}')
    if status.get('progress'):
        parts.append('progress ' + ', '.join(f"{run}: {p.get('epoch')}/{p.get('n_epochs')}"
                                            for run, p in status['progress'].items()))
    if stop_present:
        parts.append('STOP file present')
    if status.get('message'):
        parts.append(f"msg: {status['message']}")
    return ' | '.join(parts)


def main():
    plans = sys.argv[1:] or ['*']
    paths = sorted(p for plan in plans for p in glob.glob(os.path.join(PIPELINES_DIR, plan, 'status.json')))
    if not paths:
        print('no pipelines found')
    for path in paths:
        print(describe(read_json(path, {}) or {}, os.path.exists(os.path.join(os.path.dirname(path), 'STOP'))))
    for plan in plans:
        for stop_path in sorted(glob.glob(os.path.join(PIPELINES_DIR, plan, 'STOP'))):
            if not os.path.exists(os.path.join(os.path.dirname(stop_path), 'status.json')):
                print(f'{os.path.basename(os.path.dirname(stop_path))}: STOP file present; no status.json')


if __name__ == '__main__':
    main()
