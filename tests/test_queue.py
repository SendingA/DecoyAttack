"""Exercise launch, revalidation and resumption without connecting to a GPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from decoy_attack.layout import Project
from vladecoy import replay
from vladecoy.integrity import RAW, ROOT, sha256
from vladecoy.results import save


class Queue(TestCase):
    def test_denied_second_job_can_resume_and_rechecks_prior_output(self):
        plan = replay.make_plan('resume', 'evaluate', ['spatial'], [0], range(10), ['full_phase'])
        with TemporaryDirectory(dir=ROOT / 'outputs') as work:
            root = Path(work)
            (root / 'data').symlink_to(ROOT / 'data', target_is_directory=True)
            launched = []

            def fake_job(stage, gpu):
                launched.append(stage['output'])
                if len(launched) == 2:
                    raise RuntimeError('GPU busy')
                folder = root / stage['output']
                folder.mkdir()
                data = (RAW / stage['reference']).read_bytes()
                (folder / 'summary.json').write_bytes(data)
                save(folder / 'launcher_status.json', {'status': 'complete'})
                save(folder / 'validation.json', {'passed': True, 'optimizer_updates': 0,
                                                  'summary_sha256': sha256(folder / 'summary.json')})
                request = dict(stage['request'], gpu=gpu)
                save(folder / 'plan.json', {'request': request,
                     'input_sha256': sha256(root / request['texture']) if request['texture'] else None,
                     'profile_provenance': {'options_sha256': stage['options_sha256'],
                                            'source_version': stage['version']}})

            with patch.object(replay, 'ROOT', root), patch.object(replay, 'PROJECT', Project(root)), \
                    patch.object(replay, 'run_stage', fake_job):
                with self.assertRaisesRegex(RuntimeError, 'GPU busy'):
                    replay.execute(plan, 0)
                with self.assertRaises(FileExistsError):
                    replay.execute(plan, 0)
                report = replay.execute(plan, 0, resume=True)
                self.assertEqual(report['status'], 'matched')
                self.assertEqual(len(launched), 3)
                self.assertEqual(launched[1], launched[2])
                tamper = root / launched[0] / 'summary.json'
                tamper.write_text('{}')
                with self.assertRaisesRegex(ValueError, 'Unverified result'):
                    replay.execute(plan, 0, resume=True)
