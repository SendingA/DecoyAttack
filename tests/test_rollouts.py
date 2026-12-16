import json
from unittest import TestCase
from zipfile import BadZipFile

from vladecoy.integrity import ROOT
from vladecoy.rollouts import check_artifact, episodes
from vladecoy.results import read_table


class RolloutArchive(TestCase):
    def test_manifest_coverage_and_aliases(self):
        rows = {r['path']: r for r in read_table(ROOT / 'data/rollouts.csv')}
        self.assertEqual(len(rows), 13750)
        self.assertEqual(sum(len(row['conditions'].split(',')) for row in rows.values()), 14000)
        for path, origin, _, conditions in episodes():
            self.assertEqual(rows[str(path)]['source'], str(origin))
            self.assertEqual(rows[str(path)]['conditions'], ','.join(conditions))

    def test_missing_or_corrupt_media(self):
        for artifact in ['first_native.png', 'rollout.mp4', 'trajectory.npz']:
            with self.subTest(artifact=artifact), self.assertRaises((ValueError, BadZipFile)):
                check_artifact(artifact, b'broken', {})

    def test_episode_validation(self):
        path, _, row, _ = next(episodes())
        data = (ROOT / 'data/rollouts' / path / 'result.json').read_bytes()
        check_artifact('result.json', data, row)
        doc = json.loads(data)
        doc['complete'] = False
        with self.assertRaisesRegex(ValueError, 'metadata mismatch'):
            check_artifact('result.json', json.dumps(doc), row)
