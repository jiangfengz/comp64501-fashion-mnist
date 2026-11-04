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
import subprocess
import time
from dataclasses import dataclass
from typing import Callable, Optional, Union

from experiments.common import CREATE_NO_WINDOW, REPO_ROOT, kill_tree, read_json, write_json


@dataclass
class Stage:
    name: str
    runs: Union[Callable, list, None] = None    # list of run specs, or ctx -> list
    after: Optional[Callable] = None            # ctx -> None | Pause, called when all runs are done
    parallel: Optional[int] = None              # override the orchestrator's --parallel for this stage
    later_minutes: float = 0                    # plan hint for work after this stage


@dataclass
class Pause:
    """Returned by an after-hook to stop the pipeline (state 'paused') until a person resumes it."""
    reason: str


def make_run(name, model, train, split, fold=None, seed=0, expected_minutes=5.0, use_gpu=True,
             save_weights=True, max_params=100_000, tags=None, timeout_s=None, no_progress_s=1200):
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
        'no_progress_s': no_progress_s,
    }


def cv_runs(name, model, train, seed=0, folds=range(5), **kwargs):
    return [make_run(name, model, train, split='cv', fold=k, seed=seed, **kwargs) for k in folds]


class Context:
    """What plan hooks can see: results of finished stages, and a place to save decisions."""

    def __init__(self, plan, pipeline_dir, runs_dir, stage_runs, log, heartbeat=None, dry=False):
        self.plan = plan
        self.pipeline_dir = pipeline_dir
        self.runs_dir = runs_dir
        self._stage_runs = stage_runs   # stage name -> list of run specs
        self.log = log
        self.heartbeat = heartbeat
        self.dry = dry

    def run_command(self, args, timeout_s, log_name):
        """Bounded hook subprocess with a main-thread heartbeat; None means it timed out."""
        self.log(f"{'dry run: ' if self.dry else ''}command {args!r} (timeout {timeout_s} s)")
        if self.dry:
            return 0
        path = os.path.join(self.pipeline_dir, f'{log_name}.log')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            with open(path, 'a', encoding='utf-8') as out:
                proc = subprocess.Popen(args, cwd=REPO_ROOT, stdout=out, stderr=out,
                                        creationflags=CREATE_NO_WINDOW, start_new_session=os.name != 'nt')
                deadline = time.monotonic() + timeout_s
                try:
                    while proc.poll() is None:
                        if self.heartbeat is not None:
                            self.heartbeat()
                        if time.monotonic() >= deadline:
                            self.log(f'command timed out: {log_name}')
                            return None
                        time.sleep(min(3, max(0, deadline - time.monotonic())))
                    return proc.returncode
                finally:
                    if proc.poll() is None:
                        try:
                            kill_tree(proc.pid)
                        except (OSError, subprocess.TimeoutExpired) as e:
                            self.log(f'command cleanup failed for pid {proc.pid}: {e}')
                        try:
                            if proc.poll() is None:
                                # The Popen handle identifies our child even if taskkill was unavailable.
                                proc.kill()
                            proc.wait(timeout=10)
                        except (OSError, subprocess.TimeoutExpired) as e:
                            self.log(f'command pid {proc.pid} still has no exit confirmation: {e}')
        except OSError as e:
            self.log(f'command failed to start: {e}')
            return 1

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
