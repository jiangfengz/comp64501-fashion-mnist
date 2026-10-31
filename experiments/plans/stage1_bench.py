"""
Stage 1 speed benchmark, to choose the default speed settings for the later stages.
Model: simple_cnn with channels 32-64-128 (94,186 parameters, close to the budget), hold-out split, 3 epochs.

- 'settings' (one run at a time): DataLoader workers 0/2/4/8, bfloat16 AMP on/off, batch 128/256, and the
  slower TrivialAugmentWide pipeline with 4/8 workers.
- 'p1', 'p2', 'p4': the same run repeated, with 1, 2 or 4 runs sharing the GPU, to measure total throughput.
Result: logs/pipelines/stage1_bench/speed.json and speed.md.
"""
import os

import pandas as pd

from experiments.aggregate import markdown_table
from experiments.common import parse_iso, read_json
from experiments.pipeline import Stage, make_run

PLAN = 'stage1_bench'

MODEL = {'arch': 'simple_cnn', 'channels': [32, 64, 128]}
BASE = {'n_epochs': 3, 'batch_size': 128, 'learning_rate': 2e-3, 'optimizer': 'adamw', 'weight_decay': 5e-4,
        'scheduler': 'onecycle', 'augment': 'basic', 'num_workers': 4, 'amp': True}
SETTINGS = {
    'w0': {'num_workers': 0},
    'w2': {'num_workers': 2},
    'w4': {},
    'w8': {'num_workers': 8},
    'w4-noamp': {'amp': False},
    'w4-b256': {'batch_size': 256},
    'w4-trivial': {'augment': {'crop_padding': 2, 'hflip': True, 'auto': 'trivial'}},
    'w8-trivial': {'num_workers': 8, 'augment': {'crop_padding': 2, 'hflip': True, 'auto': 'trivial'}},
}
CONCURRENCY = {'p1': (1, 2), 'p2': (2, 4), 'p4': (4, 4)}   # stage -> (parallel, number of runs)


def settings_runs(ctx):
    return [make_run(f'bench-{name}', MODEL, dict(BASE, **change), split='holdout', expected_minutes=2)
            for name, change in SETTINGS.items()]


def concurrency_runs(stage):
    parallel, n = CONCURRENCY[stage]
    return lambda ctx: [make_run(f'bench-{stage}', MODEL, BASE, split='holdout', seed=s, expected_minutes=3)
                        for s in range(n)]


def run_rows(ctx, stage):
    rows = []
    for spec in ctx._stage_runs[stage]:
        run_dir = os.path.join(ctx.runs_dir, spec['run_id'])
        summary = read_json(os.path.join(run_dir, 'summary.json'))
        attempts = read_json(os.path.join(run_dir, 'attempts.json'), []) or []
        if not summary or not attempts:
            continue
        metrics = pd.read_csv(os.path.join(run_dir, 'metrics.csv'))
        last = attempts[-1]
        rows.append({'run_id': spec['run_id'], 'workers': spec['train']['num_workers'], 'amp': spec['train']['amp'],
                     'batch': spec['train']['batch_size'], 'first_epoch_s': metrics.epoch_time.iloc[0],
                     'steady_epoch_s': metrics.epoch_time.iloc[1:].min(),
                     'process_s': last['seconds'], 'startup_overhead_s': last['seconds'] - summary['train_time_s'],
                     'start': parse_iso(last['started_at']).timestamp(), 'end': parse_iso(last['ended_at']).timestamp(),
                     'final_val_acc': summary['final_val_acc']})
    return pd.DataFrame(rows)


def report(ctx):
    settings = run_rows(ctx, 'settings')
    settings['train_images_per_s'] = 50_000 / settings['steady_epoch_s']
    lines = ['# Stage 1 speed benchmark', '', f"Model {MODEL}, {BASE['n_epochs']} epochs on the 50,000-image hold-out "
             'training set, RTX 4070 Laptop GPU. steady_epoch_s = fastest of epochs 2-3 (training + validation).', '',
             '## Settings (one run at a time)', '',
             markdown_table(settings.drop(columns=['start', 'end']).round(3)), '', '## Runs sharing the GPU', '']
    conc = []
    for stage, (parallel, n) in CONCURRENCY.items():
        df = run_rows(ctx, stage)
        wall = df.end.max() - df.start.min()
        conc.append({'parallel': parallel, 'runs': n, 'wall_s': round(wall, 1),
                     'mean_steady_epoch_s': round(df.steady_epoch_s.mean(), 2),
                     'epochs_per_minute_total': round(n * BASE['n_epochs'] / wall * 60, 2)})
    conc = pd.DataFrame(conc)
    lines += [markdown_table(conc), '']
    with open(os.path.join(ctx.pipeline_dir, 'speed.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    ctx.save_json('speed', {'settings': settings.drop(columns=['start', 'end']).to_dict(orient='records'),
                            'concurrency': conc.to_dict(orient='records')})


def stages():
    return [Stage('settings', runs=settings_runs, parallel=1)] + \
           [Stage(name, runs=concurrency_runs(name), parallel=p) for name, (p, _) in CONCURRENCY.items()] + \
           [Stage('report', runs=[], after=report)]
