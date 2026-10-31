"""
Collect every completed run (logs/runs/<plan>/<run_id>/summary.json) into one table.

    .venv/Scripts/python -m experiments.aggregate     # rebuilds logs/experiments.csv

logs/experiments.csv has one row per completed run: plan, run id, config (model / train as JSON),
split, fold, seed, parameter count, final and best validation accuracy, time. The per-epoch curves
of a run are in logs/runs/<plan>/<run_id>/metrics.csv.
"""
import glob
import json
import os

import pandas as pd

from experiments.common import LOGS_DIR, RUNS_DIR, read_json

COLUMNS = ['plan', 'run_id', 'name', 'split', 'fold', 'seed', 'params', 'final_val_acc', 'best_val_acc',
           'best_epoch', 'n_epochs', 'final_val_loss', 'final_train_acc', 'final_train_loss', 'train_time_s',
           'time_per_epoch_s', 'device', 'git_commit', 'config_hash', 'finished_at', 'model', 'train', 'tags']


def summaries_table(plan=None):
    pattern = os.path.join(RUNS_DIR, plan or '*', '*', 'summary.json')
    rows = [read_json(path) for path in sorted(glob.glob(pattern))]
    rows = [r for r in rows if r]
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.DataFrame(rows)
    for col in ('model', 'train', 'tags'):
        if col in df.columns:
            df[col] = df[col].apply(lambda d: json.dumps(d, sort_keys=True))
    ordered = [c for c in COLUMNS if c in df.columns]
    return df[ordered + [c for c in df.columns if c not in ordered and c != 'val_acc_per_class']]


def write_experiments_csv(path=os.path.join(LOGS_DIR, 'experiments.csv')):
    df = summaries_table()
    tmp = path + '.tmp'
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return df


def markdown_table(df, floatfmt='{:.4f}'):
    """A pandas DataFrame as a Markdown table (without needing the tabulate package)."""
    def fmt(value):
        if isinstance(value, float):
            return '' if pd.isna(value) else floatfmt.format(value)
        return str(value)
    lines = ['| ' + ' | '.join(map(str, df.columns)) + ' |', '|' + '---|' * len(df.columns)]
    lines += ['| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in df.itertuples(index=False)]
    return '\n'.join(lines)


if __name__ == '__main__':
    table = write_experiments_csv()
    print(f'{len(table)} completed runs written to logs/experiments.csv')
