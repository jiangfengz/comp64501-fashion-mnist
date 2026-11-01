"""
Wait until a pipeline needs attention, then exit: used by Claude as a wake-up timer (run in the background,
its exit wakes the session). Exits when the state is no longer 'running' (finished, paused, failed, stopped,
interrupted), when the orchestrator's heartbeat is older than 20 minutes, or after --max-minutes.

    .venv/Scripts/python -m experiments.wait --plan stage3_arch --max-minutes 120
"""
import argparse
import os
import time

from experiments.common import PIPELINES_DIR, parse_iso, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--max-minutes', type=float, default=120)
    args = parser.parse_args()
    path = os.path.join(PIPELINES_DIR, args.plan, 'status.json')
    deadline = time.time() + args.max_minutes * 60
    reason = 'time limit reached'
    while time.time() < deadline:
        status = read_json(path, {}) or {}
        if status.get('state') != 'running':
            reason = f"state is {status.get('state')}"
            break
        if time.time() - parse_iso(status['last_heartbeat']).timestamp() > 20 * 60:
            reason = 'heartbeat older than 20 min'
            break
        time.sleep(60)
    status = read_json(path, {}) or {}
    print(f"{args.plan}: {reason}; state {status.get('state')}, stage {status.get('stage')}, "
          f"done {status.get('done')}/{status.get('total')}, failed {status.get('failed')}, "
          f"message: {status.get('message')}")


if __name__ == '__main__':
    main()
