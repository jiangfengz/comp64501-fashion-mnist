"""
Print the state of every pipeline in one line each (quick check, returns at once).

    .venv/Scripts/python -m experiments.status [plan]
"""
import glob
import os
import sys
import time

from experiments.common import PIPELINES_DIR, parse_iso, pid_alive, read_json


def describe(status):
    age = time.time() - parse_iso(status['last_heartbeat']).timestamp() if status.get('last_heartbeat') else None
    alive = pid_alive(status.get('pid'))
    parts = [f"{status.get('plan')}: {status.get('state')}",
             f"stage {status.get('stage')} ({(status.get('stage_index') or 0) + 1}/{status.get('n_stages')})",
             f"done {status.get('done')}/{status.get('total')}, failed {status.get('failed')}",
             f"running {len(status.get('running') or [])}, queued {status.get('queued', 0)}",
             f"eta {status.get('eta_minutes')} min",
             f"pid {status.get('pid')} {'alive' if alive else 'gone'}",
             f"heartbeat {age / 60:.1f} min ago" if age is not None else 'no heartbeat']
    if status.get('restarts'):
        parts.append(f"watchdog restarts {status['restarts']}")
    if status.get('message'):
        parts.append(f"msg: {status['message']}")
    return ' | '.join(parts)


def main():
    plans = sys.argv[1:] or ['*']
    paths = sorted(p for plan in plans for p in glob.glob(os.path.join(PIPELINES_DIR, plan, 'status.json')))
    if not paths:
        print('no pipelines found')
    for path in paths:
        print(describe(read_json(path, {}) or {}))


if __name__ == '__main__':
    main()
