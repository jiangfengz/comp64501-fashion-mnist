"""CPU-only synthetic tests: python -m experiments.test_stage5_report.

Temporary fixtures and matplotlib's cache stay inside the repository. No training,
downloads, real run directories or official test images are used. Run with -B to
also suppress Python's bytecode cache.
"""

import csv
from datetime import datetime, timedelta, timezone
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np

from experiments.common import REPO_ROOT, config_hash, read_json, write_json


def write_csv(path, rows, columns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_plan():
    path = Path(REPO_ROOT) / 'experiments' / 'plans' / 'stage5_cv.py'
    spec = importlib.util.spec_from_file_location('_stage5_test_plan', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FixtureContext:
    def __init__(self, pipeline, runs, manifests):
        self.pipeline, self.runs, self.manifests = pipeline, runs, manifests

    def specs(self, stage):
        return self.manifests.get(stage, [])

    def summary(self, spec):
        return read_json(self.runs / spec['run_id'] / 'summary.json')

    def save_json(self, name, value):
        write_json(self.pipeline / f'{name}.json', value)

    def load_json(self, name):
        return read_json(self.pipeline / f'{name}.json')

    def log(self, message):
        pass


class Stage5ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix='.stage5_report_test_', dir=REPO_ROOT)
        cls.root = Path(cls.temporary.name)
        cls.environment = patch.dict(os.environ, {'MPLCONFIGDIR': str(cls.root / 'matplotlib')})
        cls.environment.start()
        from experiments import stage5_report
        cls.report = stage5_report
        cls.plan = load_plan()
        cls.names = [cls.plan.config_name(c) for c in cls.plan.CONFIGS]
        cls.labels = np.arange(60_000, dtype=np.int64) % 10
        from experiments.splits import SPLITS_FILE, get_indices
        if Path(SPLITS_FILE).is_file():
            # Preserve the real fold lengths/order without reading any image files.
            cls.indices = {f: get_indices('cv', f)[1] for f in range(5)}
        else:
            cls.indices = dict(enumerate(np.array_split(np.arange(60_000, dtype=np.int64), 5)))

    @classmethod
    def tearDownClass(cls):
        cls.environment.stop()
        cls.temporary.cleanup()

    def setUp(self):
        self.fixture = tempfile.TemporaryDirectory(dir=self.root)
        self.addCleanup(self.fixture.cleanup)
        root = Path(self.fixture.name)
        self.pipeline, self.runs = root / 'pipelines' / 'stage5_cv', root / 'runs' / 'stage5_cv'
        self.pipeline.mkdir(parents=True)
        self.runs.mkdir(parents=True)

    def accuracy(self, name, fold, seed):
        i = self.names.index(name)
        if i == 0:
            return .95 + fold * .001 + seed * .0001
        if i == 1:
            return .949 + fold * .0008 + seed * .0002
        return .94 - i * .001 + fold * .0005 + seed * .0001

    def make_run(self, spec, retried=False):
        directory = self.runs / spec['run_id']
        directory.mkdir(parents=True)
        write_json(directory / 'config.json', spec)
        fold, seed, name = spec['fold'], spec['seed'], spec['name']
        value = self.accuracy(name, fold, seed)
        epochs = spec['tags']['epochs']
        start = datetime(2026, 11, 1, tzinfo=timezone.utc) + timedelta(minutes=fold + seed * 10)
        summary = {'run_id': spec['run_id'], 'name': name, 'fold': fold, 'seed': seed,
                   'final_val_acc': value, 'final_val_acc_raw': value - .001,
                   'best_val_acc': value + .0004, 'best_epoch': epochs - 5,
                   'final_train_acc': value + .01, 'params': 90_000, 'n_epochs': epochs,
                   'time_per_epoch_s': 120 / epochs, 'train_time_s': 120,
                   'started_at': start.isoformat(), 'finished_at': (start + timedelta(seconds=120)).isoformat(),
                   'config_hash': config_hash(spec)}
        write_json(directory / 'summary.json', summary)
        write_json(directory / 'attempts.json', ([{'outcome': 'failed', 'reason': 'synthetic retry'}]
                   if retried else []) + [{'outcome': 'completed', 'started_at': start.isoformat()}])
        write_csv(directory / 'metrics.csv', [
            {'epoch': epoch, 'lr': .01, 'train_loss': .1, 'train_acc': value + .01,
             'val_loss': .2, 'val_acc': value - .005 * (1 - epoch / epochs),
             'val_loss_raw': .2, 'val_acc_raw': value - .001, 'epoch_time': 120 / epochs}
            for epoch in range(1, epochs + 1)])
        truth = self.labels[self.indices[fold]]
        predictions = truth.astype(np.int8).copy()
        predictions[::20] = (predictions[::20] + 1) % 10
        np.save(directory / 'val_predictions.npy', predictions)
        gain_count = 2 * (fold - 2)
        write_json(directory / 'posthoc.json', {
            'config_hash': summary['config_hash'], 'acc_float32': value - .0001,
            'acc_flip': value - .0001 + gain_count / len(truth),
            'n_wrong_to_right': 20 + gain_count, 'n_right_to_wrong': 20,
            'n_images': len(truth)})

    def build_fixture(self):
        manifests = {'cv': self.plan.cv_runs(None), 'report': []}
        context = FixtureContext(self.pipeline, self.runs, manifests)
        for i, spec in enumerate(manifests['cv']):
            self.make_run(spec, retried=i == 0)
        self.assertIsNone(self.plan.pick_top2(context))
        manifests['seeds'] = self.plan.seeds_runs(context)
        for spec in manifests['seeds']:
            self.make_run(spec)
        self.assertIsNone(self.plan.decide(context))
        for i, stage in enumerate(('cv', 'seeds', 'report')):
            write_json(self.pipeline / f'stage{i}_{stage}_runs.json', manifests[stage])
        references = []
        for name in self.names:
            reference_name = name.replace('_e120', '_e60') if name in self.names[3:] else name
            for seed in range(3):
                references.append({'name': reference_name, 'seed': seed, 'final_val_acc': .96 + seed * .001})
        write_csv(self.pipeline.parent / 'stage4_recipe' / 'results.csv', references)
        return manifests

    def run_report(self):
        with patch.object(self.report, 'load_train_labels', return_value=self.labels), \
                patch.object(self.report, 'get_val_indices', side_effect=lambda f, labels: self.indices[f]), \
                redirect_stdout(io.StringIO()):
            return self.report.main(self.pipeline, self.runs)

    def test_complete_report_numbers_and_all_figures(self):
        self.build_fixture()
        tables = self.run_report()
        saved = json.loads((self.pipeline / 'stage5_results.json').read_text(encoding='utf-8'))
        self.assertEqual(tables, saved)
        text = (self.pipeline / 'stage5_results.md').read_text(encoding='utf-8')
        expected_sections = ('Result', 'Five configurations', 'Top two', 'EMA against raw weights', 'Flip averaging',
                             'float32 against bf16', 'Training length', 'Per-class recall', 'Time and completeness', 'Notes')
        positions = [text.index('## ' + section) for section in expected_sections]
        self.assertEqual(positions, sorted(positions))
        figures = {'fig_cv_folds.png', 'fig_paired.png', 'fig_curves.png', 'fig_flip.png', 'fig_confusion.png'}
        self.assertEqual(set(saved['figures']), figures)
        for filename in figures:
            self.assertGreater((self.pipeline / filename).stat().st_size, 1000)
        row = next(r for r in saved['configurations'] if r['name'] == self.names[0])
        expected = [95 + f * .1 for f in range(5)]
        self.assertEqual(row['n'], 5)
        np.testing.assert_allclose(row['per_fold_pct'], expected)
        self.assertAlmostEqual(row['mean_pct'], 95.2)
        self.assertAlmostEqual(row['std_pct'], np.sqrt(.025))
        self.assertAlmostEqual(row['mean_raw_pct'], 95.1)
        self.assertAlmostEqual(row['mean_float32_pct'], 95.19)
        self.assertAlmostEqual(row['mean_flip_pct'], 95.19)
        self.assertAlmostEqual(row['holdout']['mean_pct'], 96.1)
        self.assertAlmostEqual(row['cv_minus_holdout_pp'], -.9)
        self.assertEqual(row['minutes_per_run'], 2)
        extra = next(r for r in saved['configurations'] if r['name'] == self.names[-1])
        self.assertEqual(extra['holdout']['epochs'], 60)
        top = saved['top_two']
        self.assertTrue(top['complete'])
        self.assertAlmostEqual(top['rows'][0]['mean_pct'], 95.21)
        np.testing.assert_allclose(top['per_fold_diffs_pp'], [.09, .11, .13, .15, .17])
        self.assertAlmostEqual(top['gap_pp'], .13)
        self.assertAlmostEqual(top['paired_std_pp'], np.sqrt(.001))
        self.assertFalse(top['tie'])
        self.assertEqual(top['winner'], self.names[0])
        ema = next(r for r in saved['ema'] if r['name'] == self.names[0])
        self.assertEqual(ema['n_pairs'], 15)
        self.assertAlmostEqual(ema['mean_gain_pp'], .1)
        flip = next(r for r in saved['flip'] if r['name'] == self.names[0])
        self.assertEqual(flip['n'], 15)
        self.assertAlmostEqual(flip['mean_gain_pp'], 0)
        self.assertAlmostEqual(flip['fraction_improved'], .4)
        self.assertEqual(flip['n_wrong_to_right'], 300)
        self.assertEqual(flip['n_right_to_wrong'], 300)
        precision = next(r for r in saved['precision'] if r['name'] == self.names[0])
        self.assertAlmostEqual(precision['mean_difference_pp'], -.01)
        self.assertAlmostEqual(precision['mean_absolute_difference_pp'], .01)
        length = next(r for r in saved['training_length'] if r['name'] == self.names[0])
        self.assertEqual(length['n'], 15)
        self.assertAlmostEqual(length['checkpoint_pct']['50'], 94.96)
        self.assertAlmostEqual(length['mean_best_pct'], 95.25)
        self.assertAlmostEqual(length['train_val_gap_pp'], 1)
        self.assertEqual(saved['confusion']['n_images'], 60_000)
        self.assertEqual(len(saved['largest_confusions']), 5)
        self.assertAlmostEqual(saved['time']['total_gpu_hours'], 1.5)
        self.assertEqual(saved['time']['n_retried_runs'], 1)
        self.assertEqual([s['planned'] for s in saved['time']['stages']], [25, 20, 0])
        final = read_json(self.pipeline / 'final_config.json')
        self.assertAlmostEqual(saved['result']['cv']['mean_pct'], final['cv']['mean'] * 100)
        self.assertEqual(saved['result']['flip_cv']['n_runs'], 15)

    def test_missing_final_posthoc_and_runs_are_listed(self):
        manifests = self.build_fixture()
        (self.pipeline / 'final_config.json').unlink()
        for path in self.runs.glob('*/posthoc.json'):
            path.unlink()
        missing_id = manifests['cv'][0]['run_id']
        (self.runs / missing_id / 'summary.json').unlink()
        tables = self.run_report()
        self.assertTrue((self.pipeline / 'stage5_results.md').is_file())
        self.assertTrue((self.pipeline / 'stage5_results.json').is_file())
        notes = '\n'.join(tables['notes'])
        self.assertIn('final_config.json', notes)
        self.assertIn('posthoc', notes)
        self.assertIn(missing_id, notes)
        self.assertIn('4/5', notes)
        self.assertIsNone(tables['result']['name'])
        self.assertFalse(tables['top_two']['complete'])
        self.assertIsNone(tables['top_two']['tie'])
        self.assertEqual(tables['flip'][-1]['n'], 0)
        self.assertIn(missing_id, tables['time']['stages'][0]['missing_run_ids'])

    def test_empty_pipeline_and_figure_failure_still_write_tables(self):
        tables = self.run_report()
        self.assertEqual(tables['time']['planned_runs'], 0)
        self.assertIn('stage0_cv_runs.json', '\n'.join(tables['notes']))
        with patch.object(self.report, 'plot_cv', side_effect=RuntimeError('synthetic figure failure')):
            tables = self.run_report()
        self.assertIn('synthetic figure failure', '\n'.join(tables['notes']))
        self.assertTrue((self.pipeline / 'stage5_results.md').is_file())
        self.assertTrue((self.pipeline / 'stage5_results.json').is_file())

    def test_raw_final_weights_are_not_claimed_as_ema_flip_cv(self):
        self.build_fixture()
        final = read_json(self.pipeline / 'final_config.json')
        final['ema']['keep'] = False
        final['cv']['weights'] = 'raw'
        write_json(self.pipeline / 'final_config.json', final)
        # The numerical logic can be checked without making another set of figures.
        with patch.object(self.report, 'write_figures', return_value=[]):
            tables = self.run_report()
        self.assertIsNone(tables['result']['flip_cv'])
        self.assertEqual(tables['result']['saved_weights_flip_cv']['n_runs'], 15)
        self.assertIn('Raw-weight float32/flip CV is unavailable', '\n'.join(tables['notes']))

    def test_missing_manifest_recovery_stale_posthoc_and_csv_fallback(self):
        manifests = self.build_fixture()
        (self.pipeline / 'stage1_seeds_runs.json').unlink()
        recovered = manifests['seeds'][0]['run_id']
        stale_id = manifests['cv'][0]['run_id']
        stale_path = self.runs / stale_id / 'posthoc.json'
        stale = read_json(stale_path)
        stale['config_hash'] = 'stale'
        write_json(stale_path, stale)
        fallback_id = manifests['cv'][1]['run_id']
        directory = self.runs / fallback_id
        posthoc, summary = read_json(directory / 'posthoc.json'), read_json(directory / 'summary.json')
        (directory / 'posthoc.json').unlink()
        write_csv(self.pipeline / 'posthoc.csv', [dict(
            run_id=fallback_id, acc_logged=summary['final_val_acc'], acc_float32=posthoc['acc_float32'],
            acc_flip=posthoc['acc_flip'], n_wrong_to_right=posthoc['n_wrong_to_right'],
            n_right_to_wrong=posthoc['n_right_to_wrong'])])
        with patch.object(self.report, 'write_figures', return_value=[]):
            tables = self.run_report()
        notes = '\n'.join(tables['notes'])
        self.assertIn(recovered + ': recovered', notes)
        self.assertIn(stale_id + ': stale posthoc', notes)
        self.assertIn(fallback_id + ': posthoc.json missing; using posthoc.csv', notes)
        self.assertEqual(tables['time']['planned_runs'], 25)
        self.assertEqual(tables['time']['recovered_completed_runs'], 20)
        self.assertEqual(tables['flip'][-1]['n'], 44)
        self.assertTrue(tables['top_two']['complete'])

    def test_tie_uses_sample_std_of_paired_fold_differences(self):
        first, simpler = self.names[:2]
        cells = {}
        # Large common fold difficulty cancels in the exact pairs. The modest
        # remaining difference changes sign, so the lower mean wins on simplicity.
        differences = [.2, -.1, .1, -.1, .1]
        for fold in range(5):
            for seed in range(3):
                value = 94 + fold * .5 + seed * .01
                cells[(first, fold, seed)] = {'acc_pct': value}
                cells[(simpler, fold, seed)] = {'acc_pct': value - differences[fold]}
        result = self.report.top_two_tables(cells, {'top2': [first, simpler]}, {}, [])
        np.testing.assert_allclose(result['per_fold_diffs_pp'], differences)
        self.assertAlmostEqual(result['gap_pp'], .04)
        self.assertAlmostEqual(result['paired_std_pp'], np.std(differences, ddof=1))
        self.assertTrue(result['tie'])
        self.assertEqual(result['winner'], simpler)


class PosthocEvalTests(unittest.TestCase):
    def test_cpu_averages_logits_caches_folds_and_continues_after_failure(self):
        import torch
        from experiments import posthoc_eval
        from submission.fashion_model import Net

        with tempfile.TemporaryDirectory(prefix='.stage5_eval_test_', dir=REPO_ROOT) as temporary:
            root = Path(temporary)
            pipeline, runs = root / 'pipeline', root / 'runs'
            pipeline.mkdir()
            specs = []
            # A hand-built MLP: the two edge pixels produce [10,9,0] and
            # [0,9,10]. Averaging logits predicts class 1; averaging softmax
            # probabilities instead predicts class 0 or 2.
            model = Net(arch='mlp', hidden_size=8)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
                model.body.fc1.weight[0, 0] = 1
                model.body.fc1.weight[1, 27] = 1
                model.body.fc2.weight[0, 0] = 10
                model.body.fc2.weight[1, :2] = 9
                model.body.fc2.weight[2, 1] = 10
            images = torch.zeros(4, 1, 28, 28)
            images[0, 0, 0, 0] = 1
            images[1, 0, 0, 27] = 1
            images[2, 0, 0, [0, 27]] = 1
            labels = torch.tensor([1, 2, 1, 0])
            with torch.inference_mode():
                a, b = model.body(images), model.body(torch.flip(images, dims=[3]))
                expected_plain = a.argmax(1)
                expected_flip = ((a + b) / 2).argmax(1)
                self.assertEqual(expected_flip.tolist(), [1, 1, 1, 0])
                self.assertNotEqual(((a.softmax(1) + b.softmax(1)) / 2).argmax(1)[0].item(), 1)
            for seed in range(2):
                spec = {'run_id': f'mlp__cv0__s{seed}', 'name': 'tiny', 'fold': 0, 'seed': seed, 'split': 'cv',
                        'model': {'arch': 'mlp', 'hidden_size': 8}, 'train': {}}
                specs.append(spec)
                directory = runs / spec['run_id']
                write_json(directory / 'config.json', spec)
                write_json(directory / 'summary.json', {'config_hash': config_hash(spec), 'final_val_acc': .75})
                torch.save(model.state_dict(), directory / 'weights.pth')
            write_json(pipeline / 'stage0_cv_runs.json', specs)
            calls = []
            def data_loader(config):
                calls.append(config['fold'])
                return images, labels
            with redirect_stdout(io.StringIO()):
                code = posthoc_eval.main(pipeline, runs, cpu=True, data_loader=data_loader)
            self.assertEqual(code, 0)
            self.assertEqual(calls, [0])
            path = runs / specs[0]['run_id'] / 'posthoc.json'
            result = read_json(path)
            direct = posthoc_eval.evaluate(model, (images, labels), torch.device('cpu'))
            self.assertEqual(direct['predictions_float32'], expected_plain.tolist())
            self.assertEqual(direct['predictions_flip'], expected_flip.tolist())
            self.assertNotIn('predictions_flip', result)   # kept out of the JSON, which stays small in git
            self.assertEqual(result['acc_float32'], .75)
            self.assertEqual(result['acc_flip'], .75)
            self.assertEqual(result['n_wrong_to_right'], 1)
            self.assertEqual(result['n_right_to_wrong'], 1)
            self.assertEqual(result['recall_float32'][:3], [1., .5, 1.])
            self.assertEqual(result['recall_flip'][:3], [1., 1., 0.])
            self.assertEqual(result['device'], 'cpu')
            self.assertEqual(result['weights_size'], (path.parent / 'weights.pth').stat().st_size)
            with redirect_stdout(io.StringIO()), patch.object(posthoc_eval, 'evaluate', side_effect=AssertionError('cache miss')):
                self.assertEqual(posthoc_eval.main(pipeline, runs, cpu=True, data_loader=data_loader), 0)
            self.assertEqual(calls, [0])
            # Touching the weights invalidates the cache even with the same config hash.
            weights = path.parent / 'weights.pth'
            stat = weights.stat()
            os.utime(weights, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(posthoc_eval.main(pipeline, runs, cpu=True, data_loader=data_loader), 0)
            self.assertEqual(calls, [0, 0])
            self.assertNotEqual(result['weights_mtime_ns'], read_json(path)['weights_mtime_ns'])
            # A broken earlier run must not suppress a later cached, valid run.
            weights.write_bytes(b'invalid weights')
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(posthoc_eval.main(pipeline, runs, cpu=True, data_loader=data_loader), 1)
            self.assertIn('FAILED ' + specs[0]['run_id'], output.getvalue())
            self.assertIn('CACHED ' + specs[1]['run_id'], output.getvalue())
            self.assertEqual(len(output.getvalue().splitlines()), 2)
            with (pipeline / 'posthoc.csv').open(newline='', encoding='utf-8') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([r['run_id'] for r in rows], [specs[1]['run_id']])


if __name__ == '__main__':
    unittest.main()
