"""Historical OFT records must remain immutable and auditable after import."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/archive_oft_evidence.py'
SPEC = importlib.util.spec_from_file_location('archive_oft_evidence', SCRIPT)
evidence = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evidence)


class ArchiveTests(unittest.TestCase):
    def test_conflicting_import_and_local_tamper_never_update_the_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'source'
            raw = Path(folder) / 'raw'
            source.mkdir()
            name = Path('episodes.jsonl')
            (source / name).write_bytes(b'{"success":true}\n')
            with patch.object(evidence, 'evidence_paths', return_value=[name]):
                imported = evidence.archive(source, raw)
                self.assertEqual(evidence.archive(raw, raw), imported)
                original = (raw / 'manifest.csv').read_bytes()
                (source / name).write_bytes(b'{"success":false}\n')
                with self.assertRaisesRegex(ValueError, 'Conflicting'):
                    evidence.archive(source, raw)
                self.assertEqual((raw / name).read_bytes(), b'{"success":true}\n')
                (raw / name).write_bytes(b'replaced')
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    evidence.archive(raw, raw)
                self.assertEqual(original, (raw / 'manifest.csv').read_bytes())

    def test_reject_symlink_and_directory_escape(self):
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / 'raw'
            raw.mkdir()
            (raw / 'target').write_text('valid')
            (raw / 'linked').symlink_to('target')
            for invalid in ('../target', 'linked', str(raw / 'target')):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    evidence.checked_file(raw, invalid)

    def test_duplicate_episode_rejected_before_aggregation(self):
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder)
            work = raw / evidence.CLEAN / 'worker_0'
            work.mkdir(parents=True)
            (work / 'manifest.json').write_text(json.dumps({
                'model_loaded': True, 'identity': {'suite': 'libero_spatial', 'task_ids': [0], 'init_indices': [0, 1]}}))
            (work / 'summary.json').write_text(json.dumps({
                'completed_episodes': 2, 'successes': 2, 'errors': 0, 'artifact_errors': 0}))
            (work / 'video.mp4').write_bytes(b'0000ftyp')
            row = {'task_id': 0, 'init_index': 0, 'errors': [], 'success': True, 'status': 'success',
                   'video': 'video.mp4', 'task_description': 'example', 'video_frames': 1}
            (work / 'episodes.jsonl').write_text((json.dumps(row) + '\n') * 2)
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                evidence.load_rows(raw, raw)


if __name__ == '__main__':
    unittest.main()
