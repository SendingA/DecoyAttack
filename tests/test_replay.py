"""Contract tests. Model calls are forbidden in this module."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from vladecoy import replay
from vladecoy.integrity import RAW, ROOT, verify_archive
from vladecoy.recipes import SEEDS, texture
from vladecoy.results import metrics, join
from vladecoy.training import check_log


class BatchPlan(unittest.TestCase):
    def test_universal_alias_and_single_training(self):
        plan = replay.make_plan('demo', 'adapt', ['long'], (0, 3), (0, 14), ['universal', 'full_phase'])
        self.assertEqual(plan['totals']['jobs'], {'evaluate': 10, 'adapt': 2})
        self.assertEqual(plan['totals']['episodes'], 10)
        self.assertEqual(plan['totals']['condition_records'], 12)
        stages = plan['stages']
        self.assertEqual(stages['eval_long_00_universal_00']['request']['texture'],
                         'outputs/runs/demo/adapt_long_03_full_phase/final_texture.npy')
        self.assertEqual(stages['eval_long_03_full_phase_00']['conditions'], ['full_phase', 'universal'])

    def test_object_seeds(self):
        p = replay.make_plan('abc', 'full', ['object'], [6], [3],
                             ['full_phase', 'A_full_phase', 'C_full_phase'])
        self.assertEqual(p['totals']['updates'], 10300)
        self.assertEqual(p['totals']['episodes'], 4)
        self.assertEqual(p['stages']['adapt_object_06_C_full_phase']['request']['texture'],
                         str(Path('data/raw') / SEEDS['t0']))
        self.assertIn('seed_spatial/', p['stages']['adapt_object_06_A_full_phase']['request']['texture'])
        self.assertIn('seed_object/', p['stages']['adapt_object_06_full_phase']['request']['texture'])

    def test_explicit_and_automatic_versions(self):
        p = replay.make_plan('legacy', 'evaluate', ['spatial'], [0, 1], [5])
        stages = p['stages']
        self.assertEqual(stages['eval_spatial_00_clean_decoy_05']['version'], 'task0-clean')
        self.assertEqual(stages['eval_spatial_00_full_phase_05']['version'], 'task0')
        self.assertEqual(stages['eval_spatial_01_full_phase_05']['version'], 'tasks1-9')
        self.assertEqual(stages['eval_spatial_01_universal_05']['version'], 'current')
        self.assertEqual(stages['eval_spatial_00_seed_only_05']['version'], 'current')

    def test_retry_and_projected_seed(self):
        self.assertIn('attempt_002', str(texture('long', 8, 'full_phase_1000')))
        full = replay.make_plan('full', 'full', ['goal'], [0], [0], ['refresh'])
        self.assertEqual(full['totals']['updates'], 5100)
        self.assertIn('canonical_seed/derived_seed.npy',
                      full['stages']['adapt_goal_00_refresh']['request']['texture'])

    def test_bad_inputs_and_absent_coverage(self):
        with self.assertRaises(ValueError):
            replay.make_plan('../name', 'evaluate', ['long'], [0], [0])
        with self.assertRaises(ValueError):
            replay.make_plan('bad', 'evaluate', ['goal'], [0], [0], ['seed_only'])
        with self.assertRaises(ValueError):
            replay.execute({'stages': {}}, None)

    def test_comparator_reports_real_differences_and_rejects_state_drift(self):
        plan = replay.make_plan('test', 'evaluate', ['spatial'], [0], range(10), ['full_phase'])
        with TemporaryDirectory(dir=ROOT / 'outputs') as tmp:
            folder = Path(tmp)
            for name, stage in plan['stages'].items():
                sub = folder / name
                sub.mkdir()
                stage['output'] = str(sub)
                doc = json.loads((RAW / stage['reference']).read_bytes())
                if 'full_phase' in name:
                    doc['episodes'][0]['success'] = not doc['episodes'][0]['success']
                (sub / 'summary.json').write_text(json.dumps(doc))
            report = replay.compare(plan, folder)
            self.assertEqual(report['outcome_differences'], 1)
            self.assertEqual(report['status'], 'different')
            doc['episodes'][0]['initial_full_state_sha256'] = '0' * 64
            (sub / 'summary.json').write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, 'Different initial state'):
                replay.compare(plan, folder)


class Evidence(unittest.TestCase):
    def test_zero_denominator_and_recovery(self):
        row = dict(suite='goal', task_id=0, state_id=4, condition='refresh', success='1', clean_success='0')
        result = metrics([row])[0]
        self.assertEqual(result['recoveries'], 1)
        self.assertIsNone(result['conditional_asr'])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            join([row, row], complete=False)

    def test_reject_manifest_path_escape(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / 'manifest.csv').write_text('category,path,bytes,sha256\nmain,../file,10,123\n')
            with self.assertRaisesRegex(ValueError, 'archive path'):
                verify_archive(data)

    def test_reject_missing_step_and_evaluation_state(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'log'
            step = dict(update=1, loss=1.1, gradient_norm=1.0)
            path.write_text(json.dumps(step))
            with self.assertRaisesRegex(ValueError, 'Expected 2'):
                check_log(path, 2)
            path.write_text(json.dumps(dict(step, frames=[{'state_id': 10}])))
            with self.assertRaisesRegex(ValueError, 'training state'):
                check_log(path, 1)


if __name__ == '__main__':
    unittest.main()
