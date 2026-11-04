"""Run an experiment plan unattended, with locked status, validated completion, retries and an audit.

    .venv/Scripts/python -m experiments.orchestrate --plan experiments/plans/<plan>.py [--parallel 3]

Normally launched by launch.ps1. Scheduler, watchdog and manual starts share one entry gate.
"""
import argparse
import datetime as dt
import importlib.util
import math
import os
import subprocess
import sys
import time
import traceback
import uuid

from experiments.common import (CREATE_NO_WINDOW, PIPELINES_DIR, REPO_ROOT, RUNS_DIR, SingleInstanceLock,
                                config_hash, keep_awake, kill_tree, now_iso, parse_iso, process_create_time,
                                process_matches, read_json, update_status, venv_python, write_json)
from experiments.fingerprint import compute_fingerprint, run_fingerprint
from experiments.notify import pipeline_end
from experiments.pipeline import Context, Pause

HEARTBEAT_S = 30
POLL_S = 3
LOCK_WAIT_S = 10
ARTEFACTS =('metrics.csv', 'weights.pth', 'val_predictions.npy')


def load_plan(path):
    spec = importlib.util.spec_from_file_location('plan_module', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_config_hash(spec):
    return config_hash({k: spec.get(k) for k in ('model', 'train', 'split', 'fold', 'seed')})


def entry_check(status, stop_present=False, lock_available=True):
    """Pure entry-check table; return a rejection reason or None."""
    if stop_present:
        return 'STOP file is present; use experiments.resume before relaunching'
    if status is not None:
        if status.get('desired_state') != 'running':
            return 'desired_state is not running; use experiments.resume'
        if status.get('state') not in ('running', 'interrupted'):
            return f"state {status.get('state')!r} does not auto-resume; use experiments.resume"
    if not lock_available:
        return 'another orchestrator holds the single-instance lock'
    return None


def completion_check(spec, summary, run_dir, fingerprint):
    """Return (complete, reason, fingerprint_changed), without modifying files. Legacy is config-only."""
    if not isinstance(summary, dict) or 'config_hash' not in summary:
        return False, 'missing or incomplete summary', False
    if summary['config_hash'] != run_config_hash(spec):
        raise RuntimeError(f"Run id {spec['run_id']} already has results for a DIFFERENT config. "
                           'Give the changed config a new name instead of overwriting results.')
    if 'fingerprint' not in summary:
        return True, '', False
    recorded = summary['fingerprint']
    if not isinstance(recorded, dict) or recorded.get('digest') != fingerprint['digest']:
        return False, 'fingerprint changed', True
    required = ['metrics.csv']
    if spec.get('save_weights', True):
        required.append('weights.pth')
    if spec['split'] != 'full':
        required.append('val_predictions.npy')
    for name in required:
        path = os.path.join(run_dir, name)
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            return False, f'missing or empty artefact: {name}', False
    if summary.get('n_epochs') != spec['train']['n_epochs']:
        return False, 'wrong n_epochs in summary', False
    try:
        if spec['split'] != 'full':
            acc = float(summary['final_val_acc'])
            if not math.isfinite(acc) or not 0 <= acc <= 1:
                return False, 'invalid final_val_acc', False
        params = float(summary['params'])
        if not math.isfinite(params) or params < 0:
            return False, 'invalid parameter count', False
        if spec.get('max_params') is not None and params > spec['max_params']:
            return False, 'parameter budget exceeded', False
    except (KeyError, TypeError, ValueError, OverflowError):
        return False, 'missing or invalid key metrics', False
    return True, '', False


class StopRequested(Exception):
    pass


FINGERPRINT_CHANGED = ('code, data or dependencies changed while the pipeline was running. '
                       'Stop it first, make the change, then relaunch with launch.ps1.')


class Orchestrator:
    def __init__(self, plan_path, parallel=3, max_attempts=3, task_name=None):
        self.plan_path = os.path.abspath(plan_path)
        self.module = load_plan(self.plan_path)
        self.plan = self.module.PLAN
        if self.plan != os.path.splitext(os.path.basename(self.plan_path))[0]:
            raise ValueError(f'PLAN = {self.plan!r} must match the plan file name {os.path.basename(plan_path)}')
        if parallel < 1 or max_attempts < 1:
            raise ValueError('parallel and max_attempts must be positive')
        self.parallel, self.max_attempts, self.task_name = parallel, max_attempts, task_name
        self.pipeline_dir = os.path.join(PIPELINES_DIR, self.plan)
        self.runs_dir = os.path.join(RUNS_DIR, self.plan)
        self.status_path = os.path.join(self.pipeline_dir, 'status.json')
        self.stop_path = os.path.join(self.pipeline_dir, 'STOP')
        self.log_path = os.path.join(self.pipeline_dir, 'orchestrator.log')
        os.makedirs(self.pipeline_dir, exist_ok=True)
        os.makedirs(self.runs_dir, exist_ok=True)
        self.instance_lock = SingleInstanceLock(os.path.join(self.pipeline_dir, 'orchestrator.lock'))
        self.stage_runs, self.failures = {}, {}
        self.archive_events, self.active_jobs = [], []
        self.last_write = 0.0
        self.echo = True
        self.status = {}
        self.attempt_id = None

    def log(self, msg):
        line = f'[{now_iso()}] {msg}'
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
        if self.echo and sys.stdout is not None:
            print(line, flush=True)

    def enter(self):
        """Only entry path; rejected starts leave status.json untouched."""
        reason = entry_check(read_json(self.status_path), os.path.exists(self.stop_path))
        if not reason:
            try:
                # Windows can take a moment to release the lock of a process that was just killed
                deadline = time.monotonic() + LOCK_WAIT_S
                while not self.instance_lock.acquire() and time.monotonic() < deadline:
                    time.sleep(0.25)
                reason = entry_check(None, lock_available=self.instance_lock.file is not None)
            except OSError as e:
                reason = f'cannot obtain single-instance lock: {e}'
        if reason:
            self.log(f'not starting: {reason}')
            return False
        rejected = []
        self.attempt_id = uuid.uuid4().hex

        def begin(old):
            reason = entry_check(old if os.path.exists(self.status_path) else None,
                                 os.path.exists(self.stop_path))
            if reason:
                rejected.append(reason)
                return None
            return {
                'plan': self.plan, 'plan_file': os.path.relpath(self.plan_path, REPO_ROOT),
                'argv': [os.path.relpath(self.plan_path, REPO_ROOT), str(self.parallel)],
                'task_name': self.task_name or old.get('task_name'), 'pid': os.getpid(),
                'pid_create_time': process_create_time(os.getpid()), 'attempt_id': self.attempt_id,
                'state': 'running', 'desired_state': 'running', 'recovering_since': None,
                'watchdog_restarts': old.get('watchdog_restarts', old.get('restarts', {})),
                'claude_retries': old.get('claude_retries', {}),
                'first_started_at': old.get('first_started_at') or now_iso(), 'started_at': now_iso(),
                'last_heartbeat': now_iso(), 'last_progress_at': now_iso(), 'progress': {},
                'stage': None, 'stage_index': None, 'n_stages': None, 'stages_finished': [], 'audit': None,
                'done': 0, 'total': 0, 'failed': 0, 'running': [], 'queued': 0,
                'eta_minutes': None, 'eta': None, 'message': '', 'reason': '',
            }
        try:
            self.status = update_status(self.status_path, begin)
        except TimeoutError as e:
            self.instance_lock.close()
            self.log(f'not starting: entry state lock unavailable: {e}')
            return False
        except BaseException:
            self.instance_lock.close()
            raise
        if rejected:
            self.instance_lock.close()
            self.log(f'not starting: {rejected[0]}')
            return False
        return True

    def check_stop(self, status=None):
        latest = status if status is not None else read_json(self.status_path, {}) or {}
        if (os.path.exists(self.stop_path) or latest.get('desired_state') == 'stopped'
                or latest.get('attempt_id') != self.attempt_id
                or (latest.get('state') in ('interrupted', 'failed', 'stopped')
                    and self.status.get('state') == 'running')):
            raise StopRequested('stop or recovery requested; leaving status to its owner')

    def write_status(self, force=True, **fields):
        self.check_stop()
        if not force and time.monotonic() - self.last_write < HEARTBEAT_S:
            return

        def merge(latest):
            self.check_stop(latest)
            return dict(fields, last_heartbeat=now_iso())
        try:
            self.status = update_status(self.status_path, merge)
            self.last_write = time.monotonic()
            self.check_stop(self.status)
        except TimeoutError as e:
            if 'state' in fields:
                raise
            self.log(f'heartbeat state lock busy; will retry: {e}')

    def heartbeat(self):
        self.write_status(force=False)

    def run_dir(self, run_id):
        return os.path.join(self.runs_dir, run_id)

    def archive(self, run_id, names, reason):
        """Move individual artefacts below _archive, outside aggregate's fixed-depth glob."""
        source = self.run_dir(run_id)
        names = [name for name in names if os.path.isfile(os.path.join(source, name))]
        if not names:
            return
        stamp = dt.datetime.now().strftime('%Y%m%dT%H%M%S%f') + '_' + uuid.uuid4().hex[:8]
        target = os.path.join(self.runs_dir, '_archive', run_id, stamp)
        os.makedirs(target, exist_ok=True)
        for name in names:
            deadline = time.monotonic() + 5
            while True:
                try:
                    os.replace(os.path.join(source, name), os.path.join(target, name))
                    break
                except PermissionError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.05)
        event = f'{run_id}: archived {", ".join(names)} to {target} ({reason})'
        self.archive_events.append(event)
        self.log(event)

    def is_completed(self, spec, after_run=False):
        path = os.path.join(self.run_dir(spec['run_id']), 'summary.json')
        valid, reason, changed = completion_check(spec, read_json(path), self.run_dir(spec['run_id']),
                                                  run_fingerprint())
        if changed and after_run:
            # Archiving here would also reset the run's attempts, and every retry would end the same way
            raise RuntimeError(f"{spec['run_id']}: {FINGERPRINT_CHANGED}")
        if not valid and os.path.exists(path):
            self.recover_stale(spec)
            names = ['summary.json', 'status.json', *ARTEFACTS]
            if changed:
                names.append('attempts.json')
            self.archive(spec['run_id'], names, reason)
        return valid

    def attempts(self, run_id):
        return read_json(os.path.join(self.run_dir(run_id), 'attempts.json'), []) or []

    def record_attempt(self, run_id, **entry):
        history = self.attempts(run_id)
        for old in history:
            if entry.get('attempt_id') and old.get('attempt_id') == entry['attempt_id']:
                old.update(entry)
                break
        else:
            history.append(entry)
        write_json(os.path.join(self.run_dir(run_id), 'attempts.json'), history)
        return len(history)

    def recover_stale(self, spec):
        path = os.path.join(self.run_dir(spec['run_id']), 'status.json')
        status = read_json(path, {}) or {}
        history = self.attempts(spec['run_id'])
        pending = history and history[-1].get('outcome') == 'running'
        if status.get('state') != 'running' and not pending:
            return
        if process_matches(status.get('pid'), status.get('pid_create_time')):
            self.kill_recorded(status)
            reason = 'orphaned by a previous orchestrator; killed and restarted'
        else:
            reason = 'killed mid-run (process gone or PID reused, no valid completion)'
        update_status(path, state='interrupted', ended_at=now_iso(), error=reason)
        attempt_id = status.get('attempt_id') or (history[-1].get('attempt_id') if pending else None)
        self.record_attempt(spec['run_id'], attempt_id=attempt_id, started_at=status.get('started_at'),
                            ended_at=now_iso(), exit_code=None, outcome='interrupted', reason=reason)
        self.log(f"{spec['run_id']}: marked interrupted ({reason})")

    def kill_recorded(self, record, proc=None):
        pid, created = record.get('pid'), record.get('pid_create_time')
        if process_matches(pid, created):
            kill_tree(pid)
        deadline = time.monotonic() + 60
        while process_matches(pid, created):
            if proc is not None:
                proc.poll()
            if time.monotonic() >= deadline:
                raise RuntimeError(f'pid {pid} is still alive; refusing to launch a duplicate run')
            time.sleep(0.2)
        if proc is not None:
            proc.poll()

    def launch(self, spec):
        self.check_stop()
        if compute_fingerprint()['digest'] != run_fingerprint()['digest']:
            raise RuntimeError(FINGERPRINT_CHANGED)
        run_id, run_dir = spec['run_id'], self.run_dir(spec['run_id'])
        os.makedirs(run_dir, exist_ok=True)
        self.archive(run_id, ARTEFACTS, 'partial artefacts before rerun')
        config = {k: v for k, v in spec.items() if k not in ('expected_minutes', 'timeout_s', 'no_progress_s')}
        write_json(os.path.join(run_dir, 'config.json'), dict(config, plan=self.plan))
        attempt_id, started_at = uuid.uuid4().hex, now_iso()
        attempt = self.record_attempt(run_id, attempt_id=attempt_id, started_at=started_at, outcome='running')
        path = os.path.join(run_dir, 'status.json')
        update_status(path, state='running', attempt_id=attempt_id, pid=None, pid_create_time=None,
                      started_at=started_at, last_heartbeat=started_at, epoch=0, n_epochs=spec['train']['n_epochs'],
                      ended_at=None, exit_code=None, error=None, outcome=None)
        out = open(os.path.join(run_dir, 'stdout.log'), 'a', encoding='utf-8')
        err = open(os.path.join(run_dir, 'stderr.log'), 'a', encoding='utf-8')
        try:
            for f in (out, err):
                f.write(f'\n===== attempt {attempt} started {started_at} =====\n')
                f.flush()
            self.check_stop()
            proc = subprocess.Popen([venv_python(), '-m', 'experiments.run_one', '--run-dir', run_dir],
                                    cwd=REPO_ROOT, stdout=out, stderr=err,
                                    env=dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8'),
                                    creationflags=CREATE_NO_WINDOW, start_new_session=os.name != 'nt')
            created = process_create_time(proc.pid)
            job = {'proc': proc, 'files': (out, err), 'start': time.time(), 'started_at': started_at,
                   'spec': spec, 'attempt': attempt, 'attempt_id': attempt_id,
                   'pid': proc.pid, 'pid_create_time': created}
            self.active_jobs.append(job)
            # Preserve any epoch or exit marker the child has already written.
            update_status(path, pid=proc.pid, pid_create_time=created)
        except BaseException:
            out.close()
            err.close()
            raise
        self.log(f"start {run_id} (attempt {attempt}, pid {proc.pid}, timeout {spec['timeout_s']} s)")
        return job

    def finish(self, job, outcome, reason=None):
        for f in job['files']:
            f.close()
        self.active_jobs.remove(job)
        run_id = job['spec']['run_id']
        n = self.record_attempt(run_id, attempt_id=job['attempt_id'], started_at=job['started_at'],
                                ended_at=now_iso(), exit_code=job['proc'].returncode, outcome=outcome,
                                reason=reason, seconds=round(time.time() - job['start'], 1))
        if outcome == 'completed':
            summary = read_json(os.path.join(self.run_dir(run_id), 'summary.json'), {})
            self.log(f"done  {run_id}: final val acc {summary.get('final_val_acc')}, {summary.get('train_time_s')} s")
            return False
        # A child can fail after writing its summary, for example while recording its exit marker.
        # Keep that result for diagnosis, but never expose it to hooks or a subsequent retry.
        if os.path.exists(os.path.join(self.run_dir(run_id), 'summary.json')):
            self.archive(run_id, ['summary.json', 'status.json', *ARTEFACTS], f'{outcome}: {reason}')
        if outcome == 'over_budget' or n >= self.max_attempts:
            self.failures[run_id] = f'{outcome}: {reason} ({n} attempts)'
            self.log(f'FAILED {run_id}: {self.failures[run_id]}')
            return False
        self.log(f'retry {run_id} after {outcome} (attempt {n} of {self.max_attempts}): {reason}')
        return True

    def progress_eta(self, queue, running, speeds, parallel, later_minutes):
        progress, samples = {}, {name: list(values) for name, values in speeds.items()}
        for job in running:
            spec = job['spec']
            status = read_json(os.path.join(self.run_dir(spec['run_id']), 'status.json'), {}) or {}
            epoch = max(0, min(int(status.get('epoch') or 0), spec['train']['n_epochs']))
            progress[spec['run_id']] = {'epoch': epoch, 'n_epochs': spec['train']['n_epochs']}
            if epoch:
                samples.setdefault(spec['name'], []).append((time.time() - job['start']) / epoch)
        all_samples = [value for values in samples.values() for value in values]
        fallback = sum(all_samples) / len(all_samples) if all_samples else None

        def seconds(spec, epochs):
            values = samples.get(spec['name'], [])
            rate = sum(values) / len(values) if values else fallback
            if rate is None:
                rate = spec['expected_minutes'] * 60 / max(1, spec['train']['n_epochs'])
            return epochs * rate
        work = sum(seconds(s, s['train']['n_epochs']) for s in queue)
        work += sum(seconds(j['spec'], j['spec']['train']['n_epochs'] - progress[j['spec']['run_id']]['epoch'])
                    for j in running)
        minutes = work / parallel / 60 + later_minutes
        eta = (dt.datetime.now().astimezone() + dt.timedelta(minutes=minutes)).isoformat(timespec='seconds')
        return progress, round(minutes, 1), eta

    def execute(self, specs, parallel, later_minutes=0):
        queue, done = [], 0
        for spec in specs:
            self.heartbeat()
            if self.is_completed(spec):
                done += 1
                continue
            self.recover_stale(spec)
            history = self.attempts(spec['run_id'])
            if history and (len(history) >= self.max_attempts or history[-1].get('outcome') == 'over_budget'):
                last = history[-1]
                self.failures[spec['run_id']] = f"{last.get('outcome')}: {last.get('reason')} ({len(history)} attempts)"
                continue
            queue.append(spec)
        total, running, speeds = len(specs), [], {}
        last_progress = self.status.get('last_progress_at') or now_iso()
        previous_progress = {}
        self.log(f"stage {self.status['stage']}: {total} planned, {done} already done, "
                 f'{self.stage_failed(specs)} failed before, {len(queue)} to run, parallel {parallel}')
        while queue or running:
            self.check_stop()
            while queue and len(running) < parallel:
                running.append(self.launch(queue.pop(0)))
                self.last_write = 0
            for job in list(running):
                spec = job['spec']
                code, elapsed = job['proc'].poll(), time.time() - job['start']
                path = os.path.join(self.run_dir(spec['run_id']), 'status.json')
                status = read_json(path, {}) or {}
                heartbeat = parse_iso(status['last_heartbeat']).timestamp() if status.get('last_heartbeat') else 0
                stalled = time.time() - max(job['start'], heartbeat) > spec.get('no_progress_s', 1200)
                if code is not None:
                    if code == 0 and self.is_completed(spec, after_run=True):
                        outcome, reason = 'completed', None
                        done += 1
                        speeds.setdefault(spec['name'], []).append(elapsed / max(1, spec['train']['n_epochs']))
                    elif code == 3:
                        outcome, reason = 'over_budget', status.get('error')
                    else:
                        error = (status.get('error') or '').strip().splitlines()
                        outcome, reason = 'failed', f'exit code {code}: ' + (error[-1] if error else 'invalid summary')
                elif elapsed > spec['timeout_s'] or stalled:
                    outcome = 'no_progress' if stalled else 'timeout'
                    reason = (f"no heartbeat for {spec.get('no_progress_s', 1200)} s" if stalled else
                              f"over {spec['timeout_s']} s")
                    self.kill_recorded(job, job['proc'])
                    update_status(path, state='failed', ended_at=now_iso(), error=reason, outcome=outcome)
                else:
                    continue
                running.remove(job)
                last_progress = now_iso()
                if self.finish(job, outcome, reason):
                    queue.append(spec)
                self.last_write = 0
            if time.monotonic() - self.last_write >= HEARTBEAT_S:
                progress, minutes, eta = self.progress_eta(queue, running, speeds, parallel, later_minutes)
                if any(p['epoch'] > previous_progress.get(r, {}).get('epoch', 0) for r, p in progress.items()):
                    last_progress = now_iso()
                previous_progress = progress
                self.write_status(done=done, total=total, failed=self.stage_failed(specs),
                                  running=[j['spec']['run_id'] for j in running], queued=len(queue),
                                  progress=progress, last_progress_at=last_progress, eta_minutes=minutes, eta=eta)
            if queue or running:
                time.sleep(POLL_S)
        self.write_status(done=done, total=total, failed=self.stage_failed(specs), running=[], queued=0,
                          progress={}, last_progress_at=last_progress, eta_minutes=None, eta=None)

    def stage_failed(self, specs):
        return sum(s['run_id'] in self.failures for s in specs)

    def notify(self, state, audit=None, reason=''):
        try:
            result = pipeline_end(self.plan, state, audit, reason)
            if not result['ok']:
                self.log(f'notification unavailable: {result["detail"]}')
        except Exception as e:
            self.log(f'notification error: {e}')

    def run(self):
        if not self.enter():
            return 0
        try:
            if not keep_awake(True):
                self.log('WARNING: SetThreadExecutionState failed; idle sleep prevention is unavailable')
            self.log(f'orchestrator started (pid {os.getpid()}), plan {self.plan}, attempt {self.attempt_id}')
            ctx = Context(self.plan, self.pipeline_dir, self.runs_dir, self.stage_runs, self.log,
                          heartbeat=self.heartbeat)
            stages = self.module.stages()
            self.write_status(n_stages=len(stages))
            for i, stage in enumerate(stages):
                self.write_status(stage=stage.name, stage_index=i, done=0, total=0, failed=0, message='', reason='')
                specs = stage.runs(ctx) if callable(stage.runs) else list(stage.runs or [])
                ids = [s['run_id'] for s in specs]
                if len(ids) != len(set(ids)):
                    raise ValueError(f'Duplicate run ids in stage {stage.name}')
                self.stage_runs[stage.name] = specs
                write_json(os.path.join(self.pipeline_dir, f'stage{i}_{stage.name}_runs.json'), specs)
                self.execute(specs, stage.parallel or self.parallel, stage.later_minutes)
                self.heartbeat()
                if stage.after is not None:
                    result = stage.after(ctx)
                    self.check_stop()
                    if isinstance(result, Pause):
                        audit = self.write_report()
                        self.write_status(state='paused', message=result.reason, reason=result.reason, audit=audit)
                        self.notify('paused', audit, result.reason)
                        return 0
                self.write_status(stages_finished=[*self.status['stages_finished'], stage.name])
            audit = self.write_report()
            msg = f"finished: {audit['completed']}/{audit['planned']} runs completed"
            if audit['missing']:
                msg += f"; missing: {', '.join(audit['missing'])}"
            self.log(msg)
            self.write_status(state='finished', message=msg, audit=audit)
            self.notify('finished', audit)
            return 0
        except StopRequested as e:
            self.log(str(e))
            return 0
        except BaseException as e:
            reason = f'{type(e).__name__}: {e}'
            self.log('ORCHESTRATOR ERROR\n' + traceback.format_exc())
            audit = None
            try:
                self.write_status(state='failed', message=reason, reason=reason)
            except Exception as status_error:
                self.log(f'failure status could not be written: {status_error}')
            try:
                audit = self.write_report()
                self.write_status(audit=audit)
            except Exception as report_error:
                self.log(f'failure report could not be completed: {report_error}')
            self.notify('failed', audit, reason)
            raise
        finally:
            for job in list(self.active_jobs):
                try:
                    self.kill_recorded(job, job['proc'])
                except Exception as e:
                    self.log(f'cleanup failed: {e}')
                for f in job['files']:
                    f.close()
            keep_awake(False)
            self.instance_lock.close()

    def write_report(self):
        """Use the same completion check; write the audit before optional pandas aggregation."""
        lines = [f'# Pipeline report: {self.plan}', '', f'Generated {now_iso()}.', '']
        planned, completed, missing = 0, 0, []
        for stage, specs in self.stage_runs.items():
            done = []
            for spec in specs:
                try:   # the audit only reads: archiving is for the start of a stage
                    run_dir = self.run_dir(spec['run_id'])
                    summary = read_json(os.path.join(run_dir, 'summary.json'))
                    if completion_check(spec, summary, run_dir, run_fingerprint())[0]:
                        done.append(spec)
                except Exception as e:
                    # A config conflict must still appear in the audit of the original failure.
                    self.failures[spec['run_id']] = f'completion check failed: {e}'
            planned += len(specs)
            completed += len(done)
            lines.append(f'- stage {stage}: {len(done)}/{len(specs)} runs completed')
            for spec in specs:
                run_id = spec['run_id']
                if spec not in done:
                    missing.append(run_id)
                    lines.append(f"  - MISSING {run_id}: {self.failures.get(run_id, 'not run or invalid result')}")
                elif len(self.attempts(run_id)) > 1:
                    history = self.attempts(run_id)
                    lines.append(f'  - {run_id} completed on attempt {len(history)} (earlier: '
                                 + '; '.join(f"{a.get('outcome')}: {a.get('reason')}" for a in history[:-1]) + ')')
        lines += ['', f'**Total: {completed}/{planned} planned runs completed.**', '']
        lines += ['## Archived results', '', *self.archive_events, ''] if self.archive_events else []
        report_path = os.path.join(self.pipeline_dir, 'report.md')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        try:
            from experiments.aggregate import markdown_table, summaries_table, write_experiments_csv
            df = summaries_table(plan=self.plan)
            if not df.empty:
                df.to_csv(os.path.join(self.pipeline_dir, 'results.csv'), index=False)
                cols = [c for c in ('run_id', 'params', 'final_val_acc', 'best_val_acc', 'best_epoch', 'n_epochs',
                                   'train_time_s') if c in df.columns]
                with open(report_path, 'a', encoding='utf-8') as f:
                    f.write('\n## Results\n\n' + markdown_table(df[cols]) + '\n')
            write_experiments_csv()
        except Exception as e:
            self.log(f'CSV aggregation unavailable; audit report was written: {e}')
        return {'planned': planned, 'completed': completed, 'missing': missing}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--parallel', type=int, default=3)
    parser.add_argument('--max-attempts', type=int, default=3)
    parser.add_argument('--task-name', default=None)
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    orchestrator = Orchestrator(args.plan, args.parallel, args.max_attempts, args.task_name)
    if sys.stdout is None:
        sys.stdout = sys.stderr = open(orchestrator.log_path, 'a', encoding='utf-8')
        orchestrator.echo = False
    sys.exit(orchestrator.run())


if __name__ == '__main__':
    main()
