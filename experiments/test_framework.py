"""Stdlib framework checks, using disposable directories only; no training, GPU, tasks or real toasts.

    python -m experiments.test_framework
"""
import datetime as dt
import glob
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import Mock, patch

from experiments import common, fingerprint, notify, orchestrate, resume, stop, watchdog
from experiments.common import read_json, update_status, write_json
from experiments.pipeline import Context, make_run


class FrameworkTest(unittest.TestCase):
    def setUp(self):
        # Keep even temporary test writes inside the checkout when running in a restricted workspace.
        self.temp = tempfile.TemporaryDirectory(prefix='framework_test_', dir=common.REPO_ROOT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.pipelines, self.runs = self.root / 'pipelines', self.root / 'runs'
        for module in (common, orchestrate, watchdog, stop, resume, notify):
            for name, value in (('PIPELINES_DIR', self.pipelines), ('RUNS_DIR', self.runs)):
                if hasattr(module, name):
                    p = patch.object(module, name, str(value))
                    p.start()
                    self.addCleanup(p.stop)
        self.path = self.pipelines / 'sample' / 'status.json'

    def controller(self):
        plan = self.root / 'sample.py'
        plan.write_text("PLAN = 'sample'\ndef stages():\n    return []\n", encoding='utf-8')
        obj = orchestrate.Orchestrator(str(plan))
        obj.echo = False
        self.addCleanup(obj.instance_lock.close)
        return obj

    def status(self, **changes):
        value = {'plan': 'sample', 'state': 'running', 'desired_state': 'running', 'stage': 'train',
                 'pid': 99999999, 'pid_create_time': 123, 'last_heartbeat': common.now_iso(),
                 'argv': ['sample.py', '2'], 'watchdog_restarts': {}, 'claude_retries': {'manual': 1}}
        value.update(changes)
        write_json(self.path, value)
        return value


class StateTests(FrameworkTest):
    def test_merge_preserves_concurrent_desired_state(self):
        self.status()
        entered, release = threading.Event(), threading.Event()
        errors = []

        def heartbeat():
            def change(latest):
                entered.set()
                self.assertTrue(release.wait(3))
                return {'done': 4}
            try:
                update_status(self.path, change)
            except Exception as e:
                errors.append(e)

        def stopping():
            try:
                update_status(self.path, desired_state='stopped')
            except Exception as e:
                errors.append(e)
        first = threading.Thread(target=heartbeat)
        first.start()
        self.assertTrue(entered.wait(3))
        second = threading.Thread(target=stopping)
        second.start()
        release.set()
        first.join(4)
        second.join(4)
        self.assertFalse(first.is_alive() or second.is_alive())
        self.assertEqual(errors, [])
        merged = update_status(self.path, queued=2)
        self.assertEqual((merged['done'], merged['queued'], merged['desired_state']), (4, 2, 'stopped'))
        self.assertEqual(merged['claude_retries'], {'manual': 1})

    def test_state_lock_timeout(self):
        with common.state_lock(self.path):
            start = time.monotonic()
            with self.assertRaises(TimeoutError):
                with common.state_lock(self.path, timeout=0.12):
                    self.fail('lock acquired twice')
            self.assertLess(time.monotonic() - start, 1)

    def test_single_instance_cross_process_and_death(self):
        lock_path, ready = self.root / 'instance.lock', self.root / 'ready'
        script = ("import pathlib,sys,time; from experiments.common import SingleInstanceLock; "
                  "lock=SingleInstanceLock(sys.argv[1]); ok=lock.acquire(); "
                  "pathlib.Path(sys.argv[2]).write_text(str(ok)); time.sleep(60) if ok else None")
        proc = subprocess.Popen([sys.executable, '-B', '-c', script, str(lock_path), str(ready)],
                                cwd=common.REPO_ROOT, creationflags=common.CREATE_NO_WINDOW)
        try:
            deadline = time.monotonic() + 10
            while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual(ready.read_text(), 'True')
            lock = common.SingleInstanceLock(lock_path)
            self.addCleanup(lock.close)
            self.assertFalse(lock.acquire())
            second = subprocess.run([sys.executable, '-B', '-c',
                                     'import sys; from experiments.common import SingleInstanceLock; '
                                     'sys.exit(0 if SingleInstanceLock(sys.argv[1]).acquire() else 2)', str(lock_path)],
                                    cwd=common.REPO_ROOT, timeout=10, creationflags=common.CREATE_NO_WINDOW)
            self.assertEqual(second.returncode, 2)
            proc.kill()
            proc.wait(timeout=10)
            deadline = time.monotonic() + 10   # Windows can take a moment to release a killed process's lock
            while not lock.acquire() and time.monotonic() < deadline:
                time.sleep(0.1)
            self.assertIsNotNone(lock.file)
            self.assertFalse(os.get_inheritable(lock.file.fileno()))
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)

    def test_json_permission_and_decode_retry(self):
        real_replace = os.replace
        calls = []

        def replace(src, dst):
            calls.append(1)
            if len(calls) == 1:
                raise PermissionError('reader holds file')
            return real_replace(src, dst)
        with patch.object(common.os, 'replace', side_effect=replace), patch.object(common.time, 'sleep'):
            write_json(self.path, {'done': 1})
        self.assertEqual(len(calls), 2)
        with patch.object(common.json, 'load', side_effect=[json.JSONDecodeError('partial', '', 0), {'done': 1}]), \
                patch.object(common.time, 'sleep') as sleep:
            self.assertEqual(read_json(self.path), {'done': 1})
            sleep.assert_called_once()
        with patch.object(common.time, 'sleep') as sleep:
            self.assertEqual(read_json(self.root / 'missing', 'default'), 'default')
            sleep.assert_not_called()

    def test_process_identity(self):
        self.assertTrue(common.process_matches(os.getpid()))
        created = common.process_create_time(os.getpid())
        if os.name == 'nt':
            self.assertIsNotNone(created)
            self.assertTrue(common.process_matches(os.getpid(), created))
            self.assertFalse(common.process_matches(os.getpid(), created + 30))
        with patch.object(common, 'pid_alive', return_value=True), \
                patch.object(common, 'process_create_time', return_value=100):
            self.assertFalse(common.process_matches(1, 110))
            self.assertTrue(common.process_matches(1, 102))

    def test_entry_table_and_rejected_start_does_not_write(self):
        self.assertIsNone(orchestrate.entry_check(None))
        self.assertIsNotNone(orchestrate.entry_check(None, stop_present=True))
        self.assertIsNotNone(orchestrate.entry_check(None, lock_available=False))
        for state in ('running', 'interrupted', 'paused', 'finished', 'failed', 'stopped'):
            with self.subTest(state=state):
                status = {'state': state, 'desired_state': 'running'}
                self.assertEqual(orchestrate.entry_check(status) is None, state in ('running', 'interrupted'))
                self.assertIsNotNone(orchestrate.entry_check(dict(status, desired_state='stopped')))
        self.status(state='paused')
        before = self.path.read_bytes()
        obj = self.controller()
        self.assertEqual(obj.run(), 0)
        self.assertEqual(self.path.read_bytes(), before)

    def test_entry_counters_and_stop_during_heartbeat(self):
        self.status(state='interrupted', watchdog_restarts={'train': 1}, recovering_since=common.now_iso())
        obj = self.controller()
        self.assertTrue(obj.enter())
        status = read_json(self.path)
        self.assertEqual(len(status['attempt_id']), 32)
        self.assertEqual(status['watchdog_restarts'], {'train': 1})
        self.assertEqual(status['claude_retries'], {'manual': 1})
        self.assertIsNone(status['recovering_since'])
        update_status(self.path, desired_state='stopped')
        with self.assertRaises(orchestrate.StopRequested):
            obj.write_status(done=4)
        self.assertEqual(read_json(self.path)['desired_state'], 'stopped')

    def test_heartbeat_lock_timeout_tolerated(self):
        obj = self.controller()
        self.assertTrue(obj.enter())
        with patch.object(orchestrate, 'update_status', side_effect=TimeoutError('busy')):
            obj.heartbeat()
        self.assertIn('will retry', Path(obj.log_path).read_text())

    def test_failure_report_error_keeps_original_exception_and_notifies(self):
        obj = self.controller()
        original = ValueError('plan failed')
        obj.module.stages = Mock(side_effect=original)
        with patch.object(orchestrate, 'keep_awake', return_value=True), \
                patch.object(obj, 'write_report', side_effect=RuntimeError('report failed')) as report, \
                patch.object(orchestrate, 'pipeline_end', return_value={'ok': True}) as send:
            with self.assertRaises(ValueError) as raised:
                obj.run()
        self.assertIs(raised.exception, original)
        report.assert_called_once()
        self.assertEqual(send.call_args.args[1], 'failed')
        status = read_json(self.path)
        self.assertEqual(status['state'], 'failed')
        self.assertEqual(status['reason'], status['message'])
        self.assertIn('plan failed', status['reason'])

    def test_finish_and_pause_report_before_notification(self):
        from experiments.pipeline import Pause, Stage
        for state in ('finished', 'paused'):
            self.path.unlink(missing_ok=True)
            obj = self.controller()
            obj.module.stages = lambda: [Stage('hook', after=lambda ctx: Pause('review'))] if state == 'paused' else []
            order = []

            def report():
                order.append('report')
                return {'completed': 0, 'planned': 0, 'missing': []}

            def send(*args):
                order.append('notify')
                return {'ok': False, 'detail': 'test notification unavailable'}
            with patch.object(orchestrate, 'keep_awake', return_value=True), \
                    patch.object(obj, 'write_report', side_effect=report), \
                    patch.object(orchestrate, 'pipeline_end', side_effect=send):
                self.assertEqual(obj.run(), 0)
            self.assertEqual(order, ['report', 'notify'])
            self.assertEqual(read_json(self.path)['state'], state)


class CompletionTests(FrameworkTest):
    def setUp(self):
        super().setUp()
        self.obj = self.controller()
        self.spec = make_run('tiny', {}, {'n_epochs': 3}, 'holdout')
        self.directory = Path(self.obj.run_dir(self.spec['run_id']))
        self.directory.mkdir(parents=True)
        for name in orchestrate.ARTEFACTS:
            (self.directory / name).write_bytes(b'original')
        self.fp = {'code': 'code', 'data': 'data', 'deps': {}, 'digest': 'same'}
        self.summary = {'config_hash': orchestrate.run_config_hash(self.spec), 'fingerprint': self.fp,
                        'n_epochs': 3, 'params': 99, 'final_val_acc': 0.9}
        p = patch.object(orchestrate, 'run_fingerprint', return_value=self.fp)
        p.start()
        self.addCleanup(p.stop)

    def check(self, summary=None, spec=None):
        return orchestrate.completion_check(spec or self.spec, self.summary if summary is None else summary,
                                            self.directory, self.fp)

    def test_completion_table(self):
        self.assertTrue(self.check()[0])
        for field, value in [('final_val_acc', float('nan')), ('final_val_acc', float('inf')),
                             ('final_val_acc', 1.1), ('n_epochs', 2), ('params', 100001)]:
            with self.subTest(field=field, value=value):
                self.assertFalse(self.check(dict(self.summary, **{field: value}))[0])
        for name in orchestrate.ARTEFACTS:
            path = self.directory / name
            path.write_bytes(b'')
            self.assertFalse(self.check()[0])
            path.unlink()
            self.assertFalse(self.check()[0])
            path.write_bytes(b'original')
        changed = dict(self.summary, fingerprint={'digest': 'new'})
        self.assertEqual(self.check(changed)[::2], (False, True))
        legacy = {'config_hash': self.summary['config_hash']}
        self.assertTrue(self.check(legacy)[0])
        with self.assertRaisesRegex(RuntimeError, 'new name'):
            self.check(dict(self.summary, config_hash='different'))

    def test_full_split_does_not_require_validation_or_weights(self):
        spec = dict(self.spec, split='full', save_weights=False)
        summary = dict(self.summary, config_hash=orchestrate.run_config_hash(spec), final_val_acc=None)
        (self.directory / 'weights.pth').unlink()
        (self.directory / 'val_predictions.npy').unlink()
        self.assertTrue(self.check(summary, spec)[0])

    def test_archive_preserves_bytes_and_excludes_aggregate_glob(self):
        original = dict(self.summary, fingerprint={'digest': 'old'})
        write_json(self.directory / 'summary.json', original)
        write_json(self.directory / 'status.json', {'state': 'completed'})
        write_json(self.directory / 'attempts.json', [{'outcome': 'completed'}])
        (self.directory / 'stdout.log').write_text('keep log')
        self.assertFalse(self.obj.is_completed(self.spec))
        archive = self.directory.parent / '_archive' / self.spec['run_id']
        targets = list(archive.iterdir())
        self.assertEqual(len(targets), 1)
        self.assertEqual(read_json(targets[0] / 'summary.json'), original)
        self.assertEqual((targets[0] / 'weights.pth').read_bytes(), b'original')
        self.assertTrue((targets[0] / 'attempts.json').exists())
        self.assertFalse((self.directory / 'summary.json').exists())
        self.assertEqual((self.directory / 'stdout.log').read_text(), 'keep log')
        self.assertEqual(glob.glob(str(self.runs / '*' / '*' / 'summary.json')), [])
        ctx = Context('sample', '', str(self.directory.parent), {'train': [self.spec]}, lambda msg: None)
        self.assertIsNone(ctx.summary(self.spec))
        self.assertEqual(ctx.summaries('train'), [])

    def test_partial_archive_keeps_attempts(self):
        write_json(self.directory / 'attempts.json', [{'outcome': 'failed'}])
        self.obj.archive(self.spec['run_id'], orchestrate.ARTEFACTS, 'partial')
        self.assertTrue((self.directory / 'attempts.json').exists())
        self.assertEqual(len(list((self.directory.parent / '_archive').rglob('metrics.csv'))), 1)

    def test_attempt_reservation_is_updated_not_appended(self):
        self.obj.record_attempt(self.spec['run_id'], attempt_id='one', outcome='running')
        self.obj.record_attempt(self.spec['run_id'], attempt_id='one', outcome='failed')
        self.assertEqual(len(self.obj.attempts(self.spec['run_id'])), 1)

    def test_failed_child_summary_is_archived_before_retry(self):
        write_json(self.directory / 'summary.json', self.summary)
        job = {'spec': self.spec, 'files': [io.StringIO(), io.StringIO()], 'attempt_id': 'one',
               'started_at': common.now_iso(), 'start': time.time(), 'proc': Mock(returncode=1)}
        self.obj.active_jobs.append(job)
        self.obj.record_attempt(self.spec['run_id'], attempt_id='one', outcome='running')
        self.assertTrue(self.obj.finish(job, 'failed', 'exit marker failed'))
        self.assertFalse((self.directory / 'summary.json').exists())
        self.assertEqual(len(list((self.directory.parent / '_archive').rglob('summary.json'))), 1)
        self.assertEqual(len(self.obj.attempts(self.spec['run_id'])), 1)

    def test_report_uses_completion_checks_even_when_aggregation_fails(self):
        write_json(self.directory / 'summary.json', dict(self.summary, final_val_acc=float('nan')))
        self.obj.stage_runs['train'] = [self.spec]
        aggregate = types.ModuleType('experiments.aggregate')
        aggregate.markdown_table = Mock()
        aggregate.summaries_table = Mock(side_effect=RuntimeError('no pandas for this test'))
        aggregate.write_experiments_csv = Mock()
        with patch.dict(sys.modules, {'experiments.aggregate': aggregate}):
            audit = self.obj.write_report()
        self.assertEqual(audit, {'planned': 1, 'completed': 0, 'missing': [self.spec['run_id']]})
        self.assertIn('MISSING', (Path(self.obj.pipeline_dir) / 'report.md').read_text(encoding='utf-8'))
        self.assertTrue((self.directory / 'summary.json').exists())   # the audit only reads

    def test_code_change_during_a_run_fails_instead_of_retrying_forever(self):
        # archiving here would also archive attempts.json, so every retry would count as the first attempt
        write_json(self.directory / 'summary.json', dict(self.summary, fingerprint={'digest': 'other'}))
        write_json(self.directory / 'attempts.json', [{'outcome': 'running'}])
        with self.assertRaisesRegex(RuntimeError, 'changed while the pipeline was running'):
            self.obj.is_completed(self.spec, after_run=True)
        self.assertTrue((self.directory / 'summary.json').exists())
        self.assertTrue((self.directory / 'attempts.json').exists())
        with patch.object(orchestrate, 'compute_fingerprint', return_value={'digest': 'other'}), \
                patch.object(orchestrate.subprocess, 'Popen') as popen:
            with self.assertRaisesRegex(RuntimeError, 'changed while the pipeline was running'):
                self.obj.launch(self.spec)
        popen.assert_not_called()

    def test_no_progress_retries_at_most_three_times(self):
        self.assertTrue(self.obj.enter())
        self.obj.write_status(stage='train')
        launches = []

        def launch(spec):
            attempt_id = str(len(launches))
            job = {'spec': spec, 'files': [io.StringIO(), io.StringIO()], 'attempt_id': attempt_id,
                   'started_at': common.now_iso(), 'start': time.time() - 1500,
                   'proc': Mock(returncode=-1), 'pid': 99999999, 'pid_create_time': 123}
            job['proc'].poll.return_value = None
            self.obj.record_attempt(spec['run_id'], attempt_id=attempt_id, outcome='running')
            write_json(self.directory / 'status.json', {'state': 'running', 'epoch': 0})
            self.obj.active_jobs.append(job)
            launches.append(job)
            return job
        spec = dict(self.spec, timeout_s=10000, no_progress_s=1200)
        with patch.object(self.obj, 'launch', side_effect=launch), patch.object(self.obj, 'kill_recorded') as kill, \
                patch.object(orchestrate.time, 'sleep'):
            self.obj.execute([spec], 1)
        self.assertEqual(len(launches), 3)
        self.assertEqual(kill.call_count, 3)
        self.assertEqual([a['outcome'] for a in self.obj.attempts(spec['run_id'])], ['no_progress'] * 3)
        self.assertEqual(read_json(self.directory / 'status.json')['state'], 'failed')
        self.assertIn('no_progress', self.obj.failures[spec['run_id']])

    def test_stale_run_never_kills_reused_pid(self):
        write_json(self.directory / 'status.json', {'state': 'running', 'pid': 12, 'pid_create_time': 999})
        with patch.object(orchestrate, 'process_matches', return_value=False), \
                patch.object(orchestrate, 'kill_tree') as kill:
            self.obj.recover_stale(self.spec)
        kill.assert_not_called()
        self.assertIn('killed mid-run', read_json(self.directory / 'status.json')['error'])

    def test_eta_uses_epoch_rates_and_later_hint(self):
        write_json(self.directory / 'status.json', {'epoch': 1})
        job = {'spec': self.spec, 'start': 970}
        with patch.object(orchestrate.time, 'time', return_value=1000):
            progress, minutes, eta = self.obj.progress_eta([self.spec], [job], {}, 2, 10)
        self.assertEqual(progress[self.spec['run_id']]['epoch'], 1)
        self.assertEqual(minutes, 11.2)  # five remaining epochs * 30 s / two slots + ten minutes
        self.assertIsNotNone(common.parse_iso(eta))


class FingerprintTests(FrameworkTest):
    def test_stability_inputs_deps_and_exclusions(self):
        (self.root / 'submission').mkdir()
        (self.root / 'submission' / 'model.py').write_text('model = 1')
        (self.root / 'data.bin').write_bytes(b'data')
        kwargs = dict(repo_root=self.root, data_paths=['data.bin', 'missing'], deps={'python': 'test', 'torch': '1'})
        first = fingerprint.compute_fingerprint(**kwargs)
        self.assertEqual(first, fingerprint.compute_fingerprint(**kwargs))
        (self.root / 'submission' / 'model_weights.pth').write_bytes(b'weights')
        (self.root / 'plan.py').write_text('schedule = 2')
        self.assertEqual(first, fingerprint.compute_fingerprint(**kwargs))
        (self.root / 'submission' / 'model.py').write_text('model = 2')
        code_changed = fingerprint.compute_fingerprint(**kwargs)
        self.assertNotEqual(first['code'], code_changed['code'])
        (self.root / 'data.bin').write_bytes(b'new data')
        data_changed = fingerprint.compute_fingerprint(**kwargs)
        self.assertNotEqual(code_changed['data'], data_changed['data'])
        dep_changed = fingerprint.compute_fingerprint(**dict(kwargs, deps={'python': 'test', 'torch': '2'}))
        self.assertNotEqual(data_changed['digest'], dep_changed['digest'])
        (self.root / 'missing').write_bytes(b'now present')
        self.assertNotEqual(data_changed['data'], fingerprint.compute_fingerprint(**kwargs)['data'])


class RecoveryTests(FrameworkTest):
    def test_watchdog_decision_table(self):
        now = time.time()
        stamp = lambda seconds: dt.datetime.fromtimestamp(now - seconds, dt.timezone.utc).isoformat()
        for state in ('paused', 'finished', 'failed', 'stopped'):
            for alive in (False, True):
                for age in (0, 900):
                    status = {'state': state, 'last_heartbeat': stamp(age)}
                    self.assertIsNone(watchdog.decision(status, False, alive, now)[0])
        status = {'state': 'running', 'stage': 'x', 'last_heartbeat': stamp(0)}
        self.assertIsNone(watchdog.decision(status, False, True, now)[0])
        self.assertEqual(watchdog.decision(status, False, False, now)[0], 'restart')
        stale = dict(status, last_heartbeat=stamp(601))
        self.assertEqual(watchdog.decision(stale, False, True, now)[0], 'restart')
        self.assertIsNone(watchdog.decision(stale, True, False, now)[0])
        self.assertIsNone(watchdog.decision(dict(stale, desired_state='stopped'), False, False, now)[0])
        for key in ('watchdog_restarts', 'restarts'):
            self.assertEqual(watchdog.decision(dict(stale, **{key: {'x': 2}}), False, False, now)[0], 'failed')
        for since, alive, expected in [(None, False, 'restart'), (stamp(299), False, None),
                                        (stamp(301), False, 'restart'), (stamp(900), True, None)]:
            interrupted = dict(status, state='interrupted', recovering_since=since)
            self.assertEqual(watchdog.decision(interrupted, False, alive, now)[0], expected)

    def test_watchdog_accounts_before_cleanup_and_waits_for_entry(self):
        self.status()
        events = []

        def cleanup(records, log):
            status = read_json(self.path)
            self.assertEqual(status['state'], 'interrupted')
            self.assertEqual(status['watchdog_restarts'], {'train': 1})
            self.assertIsNotNone(status['recovering_since'])
            events.append('kill')

        def restart(status):
            events.append('restart')
            return 'requested'
        with patch.object(watchdog, 'process_matches', return_value=False), \
                patch.object(watchdog, 'terminate_processes', side_effect=cleanup), \
                patch.object(watchdog, 'restart', side_effect=restart), patch.object(watchdog, 'pipeline_end') as send:
            watchdog.check(self.path)
            self.assertIsNone(watchdog.check(self.path))
            send.assert_not_called()
        self.assertEqual(events, ['kill', 'restart'])
        self.assertEqual(read_json(self.path)['claude_retries'], {'manual': 1})

    def test_watchdog_exhaustion_notifies_without_kill_or_restart(self):
        self.status(watchdog_restarts={'train': 2})
        with patch.object(watchdog, 'process_matches', return_value=False), \
                patch.object(watchdog, 'terminate_processes') as kill, \
                patch.object(watchdog, 'restart') as restart, \
                patch.object(watchdog, 'pipeline_end', return_value={'ok': True}) as send:
            watchdog.check(self.path)
        self.assertEqual(read_json(self.path)['state'], 'failed')
        self.assertIn('twice', read_json(self.path)['reason'])
        kill.assert_not_called()
        restart.assert_not_called()
        send.assert_called_once()

    def test_watchdog_stop_file_leaves_status_unchanged(self):
        self.status()
        (self.path.parent / 'STOP').touch()
        before = self.path.read_bytes()
        with patch.object(watchdog, 'process_matches', return_value=False), \
                patch.object(watchdog, 'terminate_processes') as kill, patch.object(watchdog, 'restart') as restart:
            self.assertIsNone(watchdog.check(self.path))
        self.assertEqual(self.path.read_bytes(), before)
        kill.assert_not_called()
        restart.assert_not_called()

    def test_stop_order(self):
        self.status()
        events = []

        def task(name):
            self.assertTrue((self.path.parent / 'STOP').exists())
            status = read_json(self.path)
            self.assertEqual((status['desired_state'], status['state']), ('stopped', 'running'))
            events.append('task')
            return 'task stopped'

        def cleanup(records, log):
            self.assertEqual(events, ['task'])
            self.assertEqual(read_json(self.path)['state'], 'running')
            events.append('kill')
            return []
        with patch.object(stop, 'stop_task', side_effect=task), \
                patch.object(stop, 'terminate_processes', side_effect=cleanup):
            self.assertEqual(stop.stop('sample'), 0)
        self.assertEqual(events, ['task', 'kill'])
        self.assertEqual(read_json(self.path)['state'], 'stopped')

    def test_resume_from_every_state_and_first_start(self):
        self.path.parent.mkdir(parents=True)
        (self.path.parent / 'STOP').touch()
        self.assertEqual(resume.resume('sample'), 0)
        self.assertFalse(self.path.exists())
        self.assertFalse((self.path.parent / 'STOP').exists())
        for state in ('running', 'interrupted', 'stopped', 'paused', 'failed', 'finished'):
            with self.subTest(state=state):
                self.status(state=state, desired_state='stopped', watchdog_restarts={'train': 2})
                (self.path.parent / 'STOP').touch()
                with patch.object(resume, 'process_matches', return_value=False):
                    self.assertEqual(resume.resume('sample'), 0)
                status = read_json(self.path)
                self.assertEqual((status['state'], status['desired_state']), ('interrupted', 'running'))
                self.assertEqual(status['watchdog_restarts'], {})
                self.assertEqual(status['claude_retries'], {'manual': 1})
                self.assertIsNotNone(status['recovering_since'])
                self.assertFalse((self.path.parent / 'STOP').exists())
        self.status(state='running')
        with patch.object(resume, 'process_matches', return_value=True):
            resume.resume('sample')
        self.assertEqual(read_json(self.path)['state'], 'running')

    def test_resume_and_stop_accept_legacy_status(self):
        write_json(self.path, {'state': 'finished', 'restarts': {'old': 2}, 'claude_retries': {'manual': 1}})
        resume.resume('sample')
        self.assertEqual(read_json(self.path)['watchdog_restarts'], {})
        with patch.object(stop, 'stop_task', return_value='test task stopped'), \
                patch.object(stop, 'terminate_processes'):
            stop.stop('sample')
        self.assertEqual(read_json(self.path)['state'], 'stopped')
        self.assertEqual(read_json(self.path)['claude_retries'], {'manual': 1})

    def test_watchdog_legacy_status_gets_restartable_desired_state(self):
        status = self.status()
        del status['desired_state']
        del status['pid_create_time']
        del status['watchdog_restarts']
        status['restarts'] = {'train': 1}
        write_json(self.path, status)
        with patch.object(watchdog, 'process_matches', return_value=False), \
                patch.object(watchdog, 'terminate_processes'), patch.object(watchdog, 'restart'):
            watchdog.check(self.path)
        latest = read_json(self.path)
        self.assertEqual(latest['watchdog_restarts'], {'train': 2})
        self.assertIsNone(orchestrate.entry_check(latest))

    def test_termination_checks_identity(self):
        with patch.object(common, 'process_matches', return_value=False), patch.object(common, 'kill_tree') as kill:
            self.assertEqual(common.terminate_processes([{'pid': 123, 'pid_create_time': 42}], lambda msg: None), [])
        kill.assert_not_called()


class NotificationAndHookTests(FrameworkTest):
    def test_smoke_dry_run_uses_dry_context(self):
        from experiments import dry_run
        real_mkdtemp = tempfile.mkdtemp
        plan = Path(common.REPO_ROOT) / 'experiments' / 'plans' / 'stage5_smoke.py'
        fake = lambda spec: {'run_id': spec['run_id'], 'config_hash': orchestrate.run_config_hash(spec)}
        with patch.object(dry_run.tempfile, 'mkdtemp', side_effect=lambda **kw: real_mkdtemp(dir=self.root, **kw)), \
                patch.object(dry_run, 'fake_summary', side_effect=fake), \
                patch('experiments.pipeline.subprocess.Popen') as popen:
            stages, root = dry_run.dry_run(str(plan), verbose=False)
        self.assertEqual([(stage, count) for stage, count, _, _ in stages], [('train', 3), ('hook', 0)])
        self.assertEqual(len(list(Path(root).rglob('summary.json'))), 3)
        popen.assert_not_called()

    def test_broken_powershell_logs_without_raising(self):
        with patch.object(notify, 'POWERSHELL', str(self.root / 'missing-powershell.exe')):
            result = notify.send('标题', '正文 < & >', plan='sample', state='失败')
        self.assertFalse(result['ok'])
        row = json.loads((self.pipelines / 'notifications.log').read_text(encoding='utf-8'))
        self.assertEqual(row['title'], '标题')
        self.assertFalse(row['ok'])
        self.assertIn('detail', row)

    def test_toast_setting_and_encoded_xml(self):
        import base64
        for setting, history, expected in (('Enabled', '1,2', True), ('Unknown', '1,2', True),
                                           ('Enabled', '2,2', False), ('DisabledForUser', '1,2', False)):
            with patch.object(notify.subprocess, 'run', return_value=Mock(returncode=0,
                              stdout=f'setting={setting}\r\nhistory={history}\r\n'.encode(), stderr=b'')) as command:
                result = notify.send("标题 <& 'test'", '正文')
            self.assertEqual(result['ok'], expected)
            self.assertEqual(result['setting'], setting)
            args = command.call_args.args[0]
            self.assertEqual(args[0], 'powershell.exe')
            script = base64.b64decode(args[-1]).decode('utf-16le')
            self.assertIn('&lt;&amp;', script)
            self.assertIn('scenario="reminder"', script)
            self.assertIn('activationType="system"', script)
            self.assertEqual(command.call_args.kwargs['timeout'], 30)

    def test_hook_dry_run_does_not_spawn(self):
        ctx = Context('sample', str(self.root), str(self.runs), {}, lambda msg: None, dry=True)
        with patch('experiments.pipeline.subprocess.Popen') as popen:
            self.assertEqual(ctx.run_command(['not-a-command'], 1, 'hook'), 0)
        popen.assert_not_called()

    def test_hook_heartbeat_exit_and_timeout(self):
        heartbeat = Mock()
        ctx = Context('sample', str(self.root), str(self.runs), {}, lambda msg: None, heartbeat=heartbeat)
        code = ctx.run_command([sys.executable, '-B', '-c', 'import time; time.sleep(.1); print("hook ok")'], 10,
                               'hook')
        self.assertEqual(code, 0)
        heartbeat.assert_called()
        self.assertIn('hook ok', (self.root / 'hook.log').read_text())
        self.assertIsNone(ctx.run_command([sys.executable, '-B', '-c', 'import time; time.sleep(60)'], 0.1,
                                         'timeout'))
        self.assertEqual(ctx.run_command([sys.executable, '-B', '-c', 'raise SystemExit(7)'], 10, 'failed'), 7)


if __name__ == '__main__':
    unittest.main(verbosity=2)
