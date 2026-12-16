"""A real TERM must reap the owned worker group, leaving unrelated jobs alive."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]

LAUNCHER = r'''
import json, os, signal, sys, types
from pathlib import Path
root, fixture = map(Path, sys.argv[1:])
sys.path.insert(0, str(root / "src"))
from decoy_attack import engine
from decoy_attack.layout import Project
from decoy_attack.config import Request
real_base = engine.helpers(Project.discover(root))
project = Project.discover(fixture)
request = Request("seed", "object", 0, "outputs/runs/signal_test", gpu=0)
def environment(*args):
    return dict(os.environ, PYTHONPATH=str(fixture / "src"))
base = types.SimpleNamespace(environment=environment, stop_owned_process=real_base.stop_owned_process)
engine.helpers = lambda project: base
engine.snapshot_sources = lambda project, version, output: {}
sys.modules["decoy_gpu_admission"] = types.SimpleNamespace(admit_gpu=lambda *args, **kwargs: {"gpu_uuid": "CPU-TEST"})
engine.plan = lambda project, request: {
    "profile_provenance": {"source_version": "current"}, "output": request.output, "python": sys.executable,
    "checkpoint": str(project.checkpoint(request.suite)), "texture": None,
    "command": ["fake_cpu_worker"], "optimizer_updates": 2, "evaluation_episodes": 0}
def previous_handler(signum, frame):
    raise AssertionError("Previous handler must be restored, not invoked during execute")
signal.signal(signal.SIGTERM, previous_handler)
try:
    engine.execute(project, request)
except KeyboardInterrupt:
    (fixture / "handler_restored.json").write_text(json.dumps({"restored": signal.getsignal(signal.SIGTERM) is previous_handler}))
else:
    raise AssertionError("Expected TERM to interrupt the launcher")
'''

WORKER = r'''
import json, os, subprocess, sys, time
from pathlib import Path
grandchild = subprocess.Popen([sys.executable, "-B", "-c", "import time; time.sleep(120)"])
Path("cpu_worker_ready.json").write_text(json.dumps({"worker": os.getpid(), "grandchild": grandchild.pid}))
while True:
    time.sleep(1)
'''


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


@unittest.skipUnless(sys.platform == "linux", "Process-group proof uses Linux /proc")
class ProcessCleanupContracts(unittest.TestCase):
    def test_sigterm_reaps_owned_worker_and_restores_handler(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = Path(temporary)
            for name in ("assets/conda_docker_exact_v1", "assets/models/openvla-7b-finetuned-libero-object",
                         "vendor/tex3d/openvla", "vendor/tex3d/reproduction", "src/decoy_attack"):
                (fixture / name).mkdir(parents=True, exist_ok=True)
            (fixture / "assets/conda_docker_exact_v1/preparation.json").write_text("{}")
            (fixture / "assets/models/openvla-7b-finetuned-libero-object/model.safetensors.index.json").write_text("{}")
            (fixture / "src/decoy_attack/__init__.py").write_text("")
            (fixture / "src/decoy_attack/worker.py").write_text(WORKER)
            unrelated = subprocess.Popen([sys.executable, "-B", "-c", "import time; time.sleep(120)"], start_new_session=True)
            launcher = subprocess.Popen([sys.executable, "-B", "-c", LAUNCHER, str(ROOT), str(fixture)],
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
            owned = None
            try:
                ready = fixture / "outputs/runs/signal_test/cpu_worker_ready.json"
                deadline = time.monotonic() + 15
                while not ready.exists():
                    if launcher.poll() is not None:
                        output, error = launcher.communicate()
                        self.fail(f"CPU fixture launcher failed: {output}\n{error}")
                    if time.monotonic() > deadline:
                        self.fail("CPU fixture worker did not become ready")
                    time.sleep(.05)
                owned = json.loads(ready.read_text())
                launcher.send_signal(signal.SIGTERM)
                output, error = launcher.communicate(timeout=15)
                self.assertEqual(launcher.returncode, 0, output + error)
                self.assertFalse(alive(owned["worker"]))
                deadline = time.monotonic() + 2
                while alive(owned["grandchild"]) and time.monotonic() < deadline:
                    time.sleep(.02)
                self.assertFalse(alive(owned["grandchild"]))
                self.assertIsNone(unrelated.poll(), "An unrelated process was signaled")
                status = json.loads((fixture / "outputs/runs/signal_test/launcher_status.json").read_text())
                self.assertEqual(status["status"], "interrupted")
                self.assertEqual(status["worker_pid"], owned["worker"])
                self.assertNotIn("cleanup_error", status)
                self.assertTrue(json.loads((fixture / "handler_restored.json").read_text())["restored"])
            finally:
                if launcher.poll() is None:
                    launcher.kill()
                    launcher.wait(timeout=5)
                if owned and alive(owned["worker"]):
                    os.killpg(owned["worker"], signal.SIGKILL)
                if unrelated.poll() is None:
                    unrelated.terminate()
                    unrelated.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
