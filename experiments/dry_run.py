"""
Dry run of a plan: go through every stage's runs() and after-hook with FAKE results, without training anything,
to check a plan's logic (run counts per stage, unique run ids, hooks that read earlier results) before launching it.

    .venv/Scripts/python -m experiments.dry_run --plan experiments/plans/stage3_arch.py [--fail 0.02]

The fake final val acc of a run is a deterministic function of its config (plus a small seed effect), so two dry
runs give identical run lists: that checks the plan is deterministic, as resuming requires. Everything is written
to a temporary folder, never to logs/.
"""
import argparse
import hashlib
import json
import os
import tempfile

from experiments.common import write_json
from experiments.orchestrate import load_plan, run_config_hash
from experiments.pipeline import Context, Pause


def fake_acc(spec):
    def unit(text):
        return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    model = json.dumps(spec['model'], sort_keys=True)
    train = json.dumps(spec['train'], sort_keys=True)
    return 0.90 + 0.03 * unit(model) + 0.004 * unit(train) + 0.002 * unit(f"{model}{train}{spec['seed']}{spec['fold']}")


def fake_summary(spec):
    from experiments.count_params import n_params
    return {'run_id': spec['run_id'], 'name': spec['name'], 'split': spec['split'], 'fold': spec['fold'],
            'seed': spec['seed'], 'params': n_params(spec['model']), 'final_val_acc': fake_acc(spec),
            'config_hash': run_config_hash(spec), 'model': spec['model'], 'train': spec['train'],
            'tags': spec['tags']}


def dry_run(plan_path, fail_fraction=0.0, verbose=True):
    module = load_plan(plan_path)
    root = tempfile.mkdtemp(prefix=f'dryrun_{module.PLAN}_')
    pipeline_dir, runs_dir = os.path.join(root, 'pipeline'), os.path.join(root, 'runs')
    stage_runs, log_lines = {}, []

    def log(msg):
        log_lines.append(msg)
        if verbose:
            print('   ', msg)

    ctx = Context(module.PLAN, pipeline_dir, runs_dir, stage_runs, log, dry=True)
    out = []
    for i, stage in enumerate(module.stages()):
        specs = stage.runs(ctx) if callable(stage.runs) else list(stage.runs or [])
        ids = [s['run_id'] for s in specs]
        assert len(ids) == len(set(ids)), f'duplicate run ids in stage {stage.name}'
        stage_runs[stage.name] = specs
        write_json(os.path.join(pipeline_dir, f'stage{i}_{stage.name}_runs.json'), specs)   # as the orchestrator
        new = 0
        for spec in specs:
            path = os.path.join(runs_dir, spec['run_id'], 'summary.json')
            if os.path.exists(path):
                continue
            new += 1
            failed = int(hashlib.sha256(spec['run_id'].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < fail_fraction
            if not failed:
                write_json(path, fake_summary(spec))
        out.append((stage.name, len(specs), new, ids))
        if verbose:
            print(f'stage {stage.name}: {len(specs)} runs, {new} new')
        if stage.after is not None and isinstance(stage.after(ctx), Pause):
            print('paused')
            break
    return out, root


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--fail', type=float, default=0.0, help='fraction of runs that fail (no summary)')
    args = parser.parse_args()
    first, root = dry_run(args.plan, args.fail)
    second, _ = dry_run(args.plan, args.fail, verbose=False)
    same = [a[3] == b[3] for a, b in zip(first, second)]
    print(f'\ntotal: {sum(n for _, _, n, _ in first)} new runs; fake results in {root}')
    print('deterministic (second dry run gives the same run ids):', all(same) and len(first) == len(second))


if __name__ == '__main__':
    main()
