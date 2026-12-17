"""Checkpoint acquisition contracts using tiny files and a mocked public hub."""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/download_oft_checkpoint.py"
SPEC = importlib.util.spec_from_file_location("oft_download", SCRIPT)
download = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(download)


def metadata(name, payload, lfs=False):
    blob = hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest()
    return SimpleNamespace(rfilename=name, size=len(payload), blob_id=blob,
                           lfs=SimpleNamespace(sha256=hashlib.sha256(payload).hexdigest()) if lfs else None)


class DownloadTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.destination = self.root / "checkpoint"
        self.output = self.root / "manifest.json"
        self.config = download.get_suite("goal")
        self.payloads = {
            "config.json": b"{}",
            "dataset_statistics.json": b'{"libero_goal": {}}',
            "model.safetensors.index.json": b'{"weight_map": {"tensor": "model-00001.safetensors"}}',
            "model-00001.safetensors": b"tiny fixture, not model data",
            self.config["action_head_filename"]: b"head fixture",
            self.config["proprio_projector_filename"]: b"projector fixture",
            "lora_adapter/redundant.pt": b"unused",
        }
        self.info = SimpleNamespace(sha=self.config["revision"], siblings=[
            metadata(name, value, name.endswith((".pt", ".safetensors")))
            for name, value in self.payloads.items()
        ])
        self.api = mock.Mock()
        self.api.model_info.return_value = self.info
        self.transfer = mock.Mock(side_effect=self.fake_transfer)
        self.hub = SimpleNamespace(HfApi=mock.Mock(return_value=self.api), hf_hub_download=self.transfer)

    def fake_transfer(self, repository, filename, revision, local_dir, **kwargs):
        self.assertEqual(repository, self.config["repository"])
        self.assertEqual(revision, self.config["revision"])
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.payloads[filename])
        return str(path)

    def run_main(self, *options):
        args = ["--suite", "goal", "--destination", str(self.destination), "--output", str(self.output), *options]
        with mock.patch.dict(sys.modules, {"huggingface_hub": self.hub}), contextlib.redirect_stdout(io.StringIO()):
            return download.main(args)

    def test_default_and_suite_specific_paths(self):
        args = download.parse_args([])
        self.assertEqual(args.suite, "libero_spatial")
        self.assertEqual(args.revision, download.REVISION)
        self.assertEqual(args.output, "outputs/runs/oft-checkpoints/libero_spatial/manifest.json")
        for suite in ("object", "goal", "long"):
            args = download.parse_args(["--suite", suite])
            config = download.get_suite(suite)
            self.assertEqual(args.destination, config["checkpoint_dir"])
            self.assertEqual(args.revision, config["revision"])
            self.assertEqual(args.output, f"outputs/runs/oft-checkpoints/{config['suite']}/manifest.json")

    def test_metadata_only_records_exact_commit_without_model_files(self):
        self.assertEqual(self.run_main("--metadata-only"), 0)
        manifest = json.loads(self.output.read_text())
        self.assertEqual(manifest["status"], "planned")
        self.assertEqual(manifest["suite"], "libero_goal")
        self.assertEqual(manifest["revision"], self.config["revision"])
        self.assertFalse(self.destination.exists())
        self.transfer.assert_not_called()
        self.assertEqual(len(manifest["files"]), 6)
        self.assertEqual(len(manifest["skipped"]), 1)

    def test_download_and_verify_only_never_load_model(self):
        self.assertEqual(self.run_main(), 0)
        first = json.loads(self.output.read_text())
        self.assertEqual(first["status"], "verified")
        self.assertFalse(first["model_loaded"])
        self.assertEqual(first["indexed_shards"], ["model-00001.safetensors"])
        self.assertTrue(all(item["verified"] for item in first["verified_files"]))
        self.transfer.reset_mock()
        self.assertEqual(self.run_main("--verify-only", "--resume"), 0)
        self.transfer.assert_not_called()

    def test_existing_files_are_verified_without_download(self):
        self.destination.mkdir()
        for name, value in self.payloads.items():
            if not name.startswith("lora_adapter/"):
                (self.destination / name).write_bytes(value)
        self.assertEqual(self.run_main(), 0)
        self.transfer.assert_not_called()

    def test_mismatched_local_file_is_preserved_and_reported(self):
        self.destination.mkdir()
        path = self.destination / "config.json"
        path.write_bytes(b"different local content")
        self.assertEqual(self.run_main(), 1)
        self.assertEqual(path.read_bytes(), b"different local content")
        self.assertEqual(json.loads(self.output.read_text())["status"], "failed")

    def test_existing_manifest_requires_explicit_matching_resume(self):
        self.assertEqual(self.run_main("--metadata-only"), 0)
        before = self.output.read_bytes()
        with self.assertRaises(FileExistsError):
            self.run_main("--metadata-only")
        self.assertEqual(self.output.read_bytes(), before)
        self.info.sha = "0" * 40
        with self.assertRaisesRegex(ValueError, "revision"):
            self.run_main("--resume")
        self.assertEqual(self.output.read_bytes(), before)

    def test_missing_or_wrong_suite_components_rejected_before_download(self):
        self.info.siblings = [item for item in self.info.siblings if not item.rfilename.startswith("action_head")]
        with self.assertRaisesRegex(ValueError, "required OFT"):
            self.run_main()
        self.assertFalse(self.output.exists())
        self.transfer.assert_not_called()

    def test_checksum_and_escaping_paths_rejected(self):
        self.destination.mkdir()
        (self.destination / "sample").write_bytes(b"data")
        item = {"name": "sample", "size_bytes": 4, "expected_sha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "SHA256"):
            download.verify_file(self.destination, item)
        item = {"name": "sample", "size_bytes": 4, "expected_git_blob": "0" * 40}
        with self.assertRaisesRegex(ValueError, "blob"):
            download.verify_file(self.destination, item)
        (self.destination / "link").symlink_to(self.root / "outside")
        for name in ("../outside", str(self.root / "absolute"), "link"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "escapes"):
                download.checked_repository_path(self.destination, name)

    def test_paths_and_help_do_not_depend_on_caller_directory(self):
        old = Path.cwd()
        try:
            os.chdir(self.root)
            self.assertEqual(download.resolve_path("outputs/example"), download.PROJECT_ROOT / "outputs/example")
        finally:
            os.chdir(old)
        process = subprocess.run([sys.executable, str(SCRIPT), "--help"], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn("--suite", process.stdout)


if __name__ == "__main__":
    unittest.main()
