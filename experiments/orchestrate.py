"""
Master script: runs every stage of an experiment plan in order, unattended, and can be resumed.

    .venv/Scripts/python -m experiments.orchestrate --plan experiments/plans/<plan>.py [--parallel 3]

Normally started through experiments/launch.ps1 (a Windows scheduled task, so it survives the Claude
session disconnecting), with experiments/watchdog.py restarting it if it dies or hangs.

- Each run is a separate process (experiments.run_one) with a timeout (3x its expected time); a run that
  fails, times out or is interrupted is retried, at most max_attempts times in total. Over-budget models
  (> 100,000 parameters) are failed at once and never retried.
- Up to --parallel runs share the GPU at once.
- Resumable: a run whose summary.json exists (with the same config) is skipped, so restarting after a crash
  carries on where it stopped. Runs left 'running' by a dead orchestrator are marked interrupted and rerun.
- logs/pipelines/<plan>/status.json is rewritten at least every 30 s:
  {plan, stage, pid, done, total, failed, running, last_heartbeat, state: running|paused|finished|failed}
- At the end it checks planned vs completed runs for every stage and writes report.md and results.csv
  (missing or failed runs are listed by name: nothing is skipped silently), and rebuilds logs/experiments.csv.
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import time
import traceback

from experiments.common import (PIPELINES_DIR, REPO_ROOT, RUNS_DIR, config_hash, keep_awake, kill_tree, now_iso,
                                parse_iso, pid_alive, read_json, venv_python, write_json)
from experiments.pipeline import Context, Pause, Stage

HEARTBEAT_S = 30
POLL_S = 3
CREATE_NO_WINDOW = 0x08000000


def load_plan(path):
    spec = importlib.util.spec_from_file_location('plan_module', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_config_hash(spec):
    return config_hash({k: spec.get(k) for k in ('model', 'train', 'split', 'fold', 'seed')})


class Orchestrator:
    def __init__(self, plan_path, parallel=3, max_attempts=3, task_name=None):
        self.plan_path = os.path.abspath(plan_path)
        self.module = load_plan(self.plan_path)
        self.plan = self.module.PLAN
        if self.plan != os.path.splitext(os.path.basename(self.plan_path))[0]:
            raise ValueError(f'PLAN = {self.plan!r} must match the plan file name {os.path.basename(plan_path)}')
        self.parallel = parallel
        self.max_attempts = max_attempts
        self.pipeline_dir = os.path.join(PIPELINES_DIR, self.plan)
        self.runs_dir = os.path.join(RUNS_DIR, self.plan)
        self.status_path = os.path.join(self.pipeline_dir, 'status.json')
        self.log_path = os.path.join(self.pipeline_dir, 'orchestrator.log')
        os.makedirs(self.pipeline_dir, exist_ok=True)
        os.makedirs(self.runs_dir, exist_ok=True)
        self.stage_runs = {}   # stage name -> run specs
        self.failures = {}     # run_id -> reason (permanent failures)
        self.last_write = 0.0
        self.echo = True   # also print log lines (off under pythonw, where stdout is the log file itself)
        previous = read_json(self.status_path, {}) or {}
        self.status = {
            'plan': self.plan,
            'plan_file': os.path.relpath(self.plan_path, REPO_ROOT),
            'argv': [os.path.relpath(self.plan_path, REPO_ROOT), str(parallel)],
            'task_name': task_name or previous.get('task_name'),
            'pid': os.getpid(),
            'state': 'running',
            'first_started_at': previous.get('first_started_at') or now_iso(),
            'started_at': now_iso(),
            # watchdog restarts per stage: kept when the watchdog restarted us (it sets 'interrupted' first),
            # reset when a person starts the plan again
            'restarts': previous.get('restarts', {}) if previous.get('state') == 'interrupted' else {},
            'stage': None, 'stage_index': None, 'n_stages': None,
            'done': 0, 'total': 0, 'failed': 0, 'running': [],
            'stages_finished': [],
            'message': '',
        }

    # ---- status and logging ------------------------------------------------------------------------
    def log(self, msg):
        line = f'[{now_iso()}] {msg}'
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
        if self.echo and sys.stdout is not None:
            print(line, flush=True)

    def write_status(self, force=True, **fields):
        self.status.update(fields)
        if force or time.time() - self.last_write >= HEARTBEAT_S:
            self.status['last_heartbeat'] = now_iso()
            write_json(self.status_path, self.status)
            self.last_write = time.time()

    def check_not_already_running(self):
        old = read_json(self.status_path, {}) or {}
        if old.get('state') == 'running' and old.get('pid') != os.getpid() and pid_alive(old.get('pid')):
            heartbeat_age = time.time() - parse_iso(old['last_heartbeat']).timestamp()
            if heartbeat_age < 10 * 60:
                raise SystemExit(f"Plan {self.plan} is already running (pid {old['pid']}); not starting twice.")

    # ---- runs ----------------------------------------------------------------------------------------
    def run_dir(self, run_id):
        return os.path.join(self.runs_dir, run_id)

    def is_completed(self, spec):
        summary = read_json(os.path.join(self.run_dir(spec['run_id']), 'summary.json'))
        if summary is None:
            return False
        if summary.get('config_hash') != run_config_hash(spec):
            raise RuntimeError(f"Run id {spec['run_id']} already has results for a DIFFERENT config. "
                               f"Give the changed config a new name instead of overwriting results.")
        return True

    def attempts(self, run_id):
        return read_json(os.path.join(self.run_dir(run_id), 'attempts.json'), []) or []

    def record_attempt(self, run_id, **entry):
        history = self.attempts(run_id) + [entry]
        write_json(os.path.join(self.run_dir(run_id), 'attempts.json'), history)
        return len(history)

    def recover_stale(self, spec):
        """A run left 'running' by a previous orchestrator: kill it if still alive, mark it interrupted."""
        status_path = os.path.join(self.run_dir(spec['run_id']), 'status.json')
        status = read_json(status_path)
        if not status or status.get('state') != 'running':
            return
        if pid_alive(status.get('pid')):
            kill_tree(status['pid'])
            reason = 'orphaned by a previous orchestrator; killed and restarted'
        else:
            reason = 'killed mid-run (process gone, no exit marker)'
        status.update(state='interrupted', ended_at=now_iso(), error=reason)
        write_json(status_path, status)
        self.record_attempt(spec['run_id'], started_at=status.get('started_at'), ended_at=now_iso(),
                            exit_code=None, outcome='interrupted', reason=reason)
        self.log(f"{spec['run_id']}: marked interrupted ({reason})")

    def launch(self, spec):
        run_dir = self.run_dir(spec['run_id'])
        os.makedirs(run_dir, exist_ok=True)
        config = {k: v for k, v in spec.items() if k not in ('expected_minutes', 'timeout_s')}
        config['plan'] = self.plan
        write_json(os.path.join(run_dir, 'config.json'), config)
        attempt = len(self.attempts(spec['run_id'])) + 1
        out = open(os.path.join(run_dir, 'stdout.log'), 'a', encoding='utf-8')
        err = open(os.path.join(run_dir, 'stderr.log'), 'a', encoding='utf-8')
        for f in (out, err):
            f.write(f'\n===== attempt {attempt} started {now_iso()} =====\n')
            f.flush()
        env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')
        proc = subprocess.Popen([venv_python(), '-m', 'experiments.run_one', '--run-dir', run_dir],
                                cwd=REPO_ROOT, stdout=out, stderr=err, env=env,
                                creationflags=CREATE_NO_WINDOW if os.name == 'nt' else 0)
        self.log(f"start {spec['run_id']} (attempt {attempt}, pid {proc.pid}, timeout {spec['timeout_s']} s)")
        return {'proc': proc, 'files': (out, err), 'start': time.time(), 'started_at': now_iso(),
                'spec': spec, 'attempt': attempt}

    def finish(self, job, outcome, reason=None):
        """Book-keeping when a run process ends. Returns True if the run should be retried."""
        for f in job['files']:
            f.close()
        spec, run_id = job['spec'], job['spec']['run_id']
        exit_code = job['proc'].returncode
        n = self.record_attempt(run_id, started_at=job['started_at'], ended_at=now_iso(), exit_code=exit_code,
                                outcome=outcome, reason=reason, seconds=round(time.time() - job['start'], 1))
        if outcome == 'completed':
            summary = read_json(os.path.join(self.run_dir(run_id), 'summary.json'), {})
            self.log(f"done  {run_id}: final val acc {summary.get('final_val_acc')}, "
                     f"{summary.get('train_time_s')} s")
            return False
        if outcome == 'over_budget' or n >= self.max_attempts:
            self.failures[run_id] = f'{outcome}: {reason}' + ('' if outcome == 'over_budget' else f' ({n} attempts)')
            self.log(f"FAILED {run_id}: {self.failures[run_id]}")
            return False
        self.log(f"retry {run_id} after {outcome} (attempt {n} of {self.max_attempts}): {reason}")
        return True

    def execute(self, specs, parallel):
        queue, done = [], 0
        for spec in specs:
            if self.is_completed(spec):
                done += 1
                continue
            self.recover_stale(spec)
            history = self.attempts(spec['run_id'])
            if len(history) >= self.max_attempts:   # failed in an earlier session: report it, do not loop forever
                last = history[-1]
                self.failures[spec['run_id']] = f"{last.get('outcome')}: {last.get('reason')} ({len(history)} attempts)"
                continue
            queue.append(spec)
        total = len(specs)
        self.log(f"stage {self.status['stage']}: {total} runs planned, {done} already done, "
                 f"{self.stage_failed(specs)} failed before, {len(queue)} to run, parallel {parallel}")
        running, run_minutes = [], []
        while queue or running:
            while queue and len(running) < parallel:
                running.append(self.launch(queue.pop(0)))
                self.write_status(running=[j['spec']['run_id'] for j in running], queued=len(queue), total=total)
            time.sleep(POLL_S)
            for job in list(running):
                code = job['proc'].poll()
                elapsed = time.time() - job['start']
                status_path = os.path.join(self.run_dir(job['spec']['run_id']), 'status.json')
                if code is not None:
                    running.remove(job)
                    status = read_json(status_path, {}) or {}
                    if code == 0 and self.is_completed(job['spec']):
                        outcome, reason = 'completed', None
                        done += 1
                        run_minutes.append(elapsed / 60)
                    elif code == 3:
                        outcome, reason = 'over_budget', status.get('error')
                    else:
                        error = (status.get('error') or '').strip().splitlines()
                        outcome, reason = 'failed', f'exit code {code}: ' + (error[-1] if error else '')
                elif elapsed > job['spec']['timeout_s']:
                    kill_tree(job['proc'].pid)
                    try:
                        job['proc'].wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        self.log(f"could not kill pid {job['proc'].pid} of {job['spec']['run_id']}")
                    running.remove(job)
                    status = read_json(status_path, {}) or {}
                    status.update(state='failed', ended_at=now_iso(), error=f'timeout after {elapsed:.0f} s')
                    write_json(status_path, status)
                    outcome, reason = 'timeout', f"over {job['spec']['timeout_s']} s"
                else:
                    continue
                if self.finish(job, outcome, reason):
                    queue.append(job['spec'])
                self.last_write = 0  # an event: write the status now
            eta = None
            if run_minutes:
                eta = round(sum(run_minutes) / len(run_minutes) * (len(queue) + len(running) / 2) / parallel, 1)
            self.write_status(force=False, done=done, total=total, failed=self.stage_failed(specs),
                              running=[j['spec']['run_id'] for j in running], queued=len(queue), eta_minutes=eta)
        self.write_status(done=done, total=total, failed=self.stage_failed(specs), running=[], queued=0,
                          eta_minutes=None)

    def stage_failed(self, specs):
        return sum(s['run_id'] in self.failures for s in specs)

    # ---- the pipeline --------------------------------------------------------------------------------
    def run(self):
        self.check_not_already_running()
        keep_awake(True)
        self.write_status()
        self.log(f'orchestrator started (pid {os.getpid()}), plan {self.plan}')
        ctx = Context(self.plan, self.pipeline_dir, self.runs_dir, self.stage_runs, self.log)
        try:
            stages = self.module.stages()
            self.status['n_stages'] = len(stages)
            for i, stage in enumerate(stages):
                self.write_status(stage=stage.name, stage_index=i, done=0, total=0, failed=0, message='')
                specs = stage.runs(ctx) if callable(stage.runs) else list(stage.runs or [])
                ids = [s['run_id'] for s in specs]
                if len(ids) != len(set(ids)):
                    raise ValueError(f'Duplicate run ids in stage {stage.name}')
                self.stage_runs[stage.name] = specs
                write_json(os.path.join(self.pipeline_dir, f'stage{i}_{stage.name}_runs.json'), specs)
                self.execute(specs, stage.parallel or self.parallel)
                if stage.after is not None:
                    result = stage.after(ctx)
                    if isinstance(result, Pause):
                        self.log(f'PAUSED after stage {stage.name}: {result.reason}')
                        self.write_status(state='paused', message=result.reason)
                        self.write_report()
                        return 0
                self.status['stages_finished'] = sorted(set(self.status['stages_finished']) | {stage.name},
                                                        key=[s.name for s in stages].index)
                self.write_status()
            audit = self.write_report()
            msg = f"finished: {audit['completed']}/{audit['planned']} runs completed"
            if audit['missing']:
                msg += f"; missing: {', '.join(audit['missing'])}"
            self.log(msg)
            self.write_status(state='finished', message=msg, audit=audit)
            return 0
        except BaseException as e:
            self.log('ORCHESTRATOR ERROR\n' + traceback.format_exc())
            self.write_status(state='failed', message=f'{type(e).__name__}: {e}')
            raise
        finally:
            keep_awake(False)

    def write_report(self):
        """Planned vs completed for every stage; results.csv for this plan; the global experiments.csv."""
        from experiments.aggregate import markdown_table, summaries_table, write_experiments_csv
        lines = [f'# Pipeline report: {self.plan}', '', f'Generated {now_iso()}.', '']
        planned, completed, missing = 0, 0, []
        for stage, specs in self.stage_runs.items():
            done = [s for s in specs if read_json(os.path.join(self.run_dir(s['run_id']), 'summary.json'))]
            planned += len(specs)
            completed += len(done)
            lines.append(f'- stage `{stage}`: {len(done)}/{len(specs)} runs completed')
            for s in specs:
                if s not in done:
                    reason = self.failures.get(s['run_id'], 'not run')
                    missing.append(s['run_id'])
                    lines.append(f"  - MISSING `{s['run_id']}`: {reason}")
                elif len(self.attempts(s['run_id'])) > 1:
                    history = self.attempts(s['run_id'])
                    lines.append(f"  - `{s['run_id']}` completed on attempt {len(history)} (earlier: "
                                 + '; '.join(f"{a.get('outcome')}: {a.get('reason')}" for a in history[:-1]) + ')')
        lines += ['', f'**Total: {completed}/{planned} planned runs completed.**', '']
        df = summaries_table(plan=self.plan)
        if not df.empty:
            df.to_csv(os.path.join(self.pipeline_dir, 'results.csv'), index=False)
            cols = [c for c in ('run_id', 'params', 'final_val_acc', 'best_val_acc', 'best_epoch', 'n_epochs',
                                'train_time_s') if c in df.columns]
            lines += ['## Results', '', markdown_table(df[cols]), '']
        with open(os.path.join(self.pipeline_dir, 'report.md'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        write_experiments_csv()
        return {'planned': planned, 'completed': completed, 'missing': missing}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--plan', required=True, help='path of the plan file, e.g. experiments/plans/stage1_smoke.py')
    parser.add_argument('--parallel', type=int, default=3, help='runs at once on the GPU')
    parser.add_argument('--max-attempts', type=int, default=3, help='attempts per run (1 + retries)')
    parser.add_argument('--task-name', default=None, help='scheduled task that runs this (for watchdog restarts)')
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    orchestrator = Orchestrator(args.plan, args.parallel, args.max_attempts, args.task_name)
    if sys.stdout is None:  # pythonw has no console: send stray output to the log file
        sys.stdout = sys.stderr = open(orchestrator.log_path, 'a', encoding='utf-8')
        orchestrator.echo = False
    sys.exit(orchestrator.run())


if __name__ == '__main__':
    main()
