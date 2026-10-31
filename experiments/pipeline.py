"""
Building blocks for experiment plans (experiments/plans/*.py), run by experiments/orchestrate.py.

A plan file defines PLAN (its name) and stages(), which returns a list of Stage objects that run in order:

    from experiments.pipeline import Stage, Pause, make_run

    PLAN = 'stage2_baselines'

    def screen(ctx):        # the runs of a stage; may use results of earlier stages
        return [make_run('cnn16', model={...}, train={...}, split='holdout', seed=s) for s in (0, 1)]

    def pick(ctx):          # after-hook: an automatic decision, saved for the next stage
        best = ctx.table('screen').groupby('name').final_val_acc.mean().idxmax()
        ctx.save_json('selection', {'best': best})
        # return Pause('reason') to stop here and wait for a person

    def stages():
        return [Stage('screen', runs=screen, after=pick), Stage('cv', runs=lambda ctx: [...])]

A stage's runs() is called again when the orchestrator resumes, so it must give the same list for the same
results (decide from saved results, never from randomness or the clock). Completed runs (summary.json with
the same config) are skipped on resume.
"""
import os
from dataclasses import dataclass
from typing import Callable, Optional, Union

from experiments.common import read_json, write_json


@dataclass
class Stage:
    name: str
    runs: Union[Callable, list, None] = None    # list of run specs, or ctx -> list
    after: Optional[Callable] = None            # ctx -> None | Pause, called when all runs are done
    parallel: Optional[int] = None              # override the orchestrator's --parallel for this stage


@dataclass
class Pause:
    """Returned by an after-hook to stop the pipeline (state 'paused') until a person resumes it."""
    reason: str


def make_run(name, model, train, split, fold=None, seed=0, expected_minutes=5.0, use_gpu=True,
             save_weights=True, max_params=100_000, tags=None, timeout_s=None):
    """One run spec. run_id = <name>__<holdout|cvK|full>__s<seed>; the timeout is 3x expected_minutes (>= 10 min)
    unless timeout_s is given."""
    split_tag = f'cv{fold}' if split == 'cv' else split
    return {
        'run_id': f'{name}__{split_tag}__s{seed}',
        'name': name,
        'model': dict(model),
        'train': dict(train),
        'split': split,
        'fold': fold,
        'seed': seed,
        'use_gpu': use_gpu,
        'save_weights': save_weights,
        'max_params': max_params,
        'tags': dict(tags or {}),
        'expected_minutes': expected_minutes,
        'timeout_s': int(timeout_s or max(3 * expected_minutes, 10) * 60),
    }


def cv_runs(name, model, train, seed=0, folds=range(5), **kwargs):
    return [make_run(name, model, train, split='cv', fold=k, seed=seed, **kwargs) for k in folds]


class Context:
    """What plan hooks can see: results of finished stages, and a place to save decisions."""

    def __init__(self, plan, pipeline_dir, runs_dir, stage_runs, log):
        self.plan = plan
        self.pipeline_dir = pipeline_dir
        self.runs_dir = runs_dir
        self._stage_runs = stage_runs   # stage name -> list of run specs
        self.log = log

    def specs(self, stage):
        """The planned run specs of a stage (completed or not)."""
        return list(self._stage_runs.get(stage, []))

    def summary(self, spec):
        """summary.json of one run spec, or None if that run did not complete."""
        return read_json(os.path.join(self.runs_dir, spec['run_id'], 'summary.json'))

    def summaries(self, stage):
        """summary.json of every completed run of a stage (failed runs are missing from the list)."""
        out = []
        for spec in self._stage_runs.get(stage, []):
            summary = read_json(os.path.join(self.runs_dir, spec['run_id'], 'summary.json'))
            if summary is not None:
                out.append(summary)
        return out

    def table(self, stage):
        import pandas as pd
        return pd.DataFrame(self.summaries(stage))

    def cv_table(self, stage):
        """Per config name: mean and std of the final validation accuracy over folds (and seeds)."""
        df = self.table(stage)
        if df.empty:
            return df
        return (df.groupby('name').final_val_acc.agg(['mean', 'std', 'count'])
                .sort_values('mean', ascending=False))

    def save_json(self, name, data):
        write_json(os.path.join(self.pipeline_dir, f'{name}.json'), data)

    def load_json(self, name, default=None):
        return read_json(os.path.join(self.pipeline_dir, f'{name}.json'), default)
