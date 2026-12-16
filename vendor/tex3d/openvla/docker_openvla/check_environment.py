"""CPU-only acceptance checks for the OpenVLA Docker image; no model weights.

Run inside the image. JSON is written to stdout and dependency diagnostics to
stderr. --configure-only primes LIBERO without its interactive first-run prompt.
--render additionally checks one task-0 initial observation through OSMesa.
"""
import argparse
import contextlib
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


EXPECTED_VERSIONS = {
    "python": "3.10.5", "torch": "2.2.0+cu121", "mujoco": "3.4.0",
    "transformers": "4.40.1", "tokenizers": "0.19.1", "peft": "0.11.1",
    "draccus": "0.8.0", "huggingface-hub": "0.25.2",
    "tensorflow": "2.15.0", "tensorflow-metadata": "1.17.2",
}
IMPORT_MODULES = (
    "torch", "tensorflow", "tensorflow_datasets",
    "tensorflow_metadata.proto.v0.schema_pb2",
    "peft", "transformers", "mujoco", "draccus",
    "prismatic.extern.hf.configuration_prismatic",
    "prismatic.extern.hf.modeling_prismatic",
    "prismatic.extern.hf.processing_prismatic",
    "nvdiffrast.torch", "robosuite", "libero.libero.benchmark",
    "experiments.robot.openvla_utils",
    "experiments.robot.libero.attack_openvla",
)


def prepare_cpu_environment(environ=None):
    """Must precede every third-party import; never expose CUDA devices here."""
    environ = os.environ if environ is None else environ
    for key, value in {
        "CUDA_VISIBLE_DEVICES": "", "MUJOCO_GL": "osmesa",
        "PYOPENGL_PLATFORM": "osmesa", "TF_CPP_MIN_LOG_LEVEL": "2",
        "TF_NUM_INTRAOP_THREADS": "2", "TF_NUM_INTEROP_THREADS": "1",
        "OMP_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false",
        "WANDB_MODE": "disabled", "PYTHONDONTWRITEBYTECODE": "1",
    }.items():
        environ[key] = value
    sys.dont_write_bytecode = True


def configure_libero(libero_root, config_directory):
    """Create only image-local config/data directories, never overwrite a config."""
    root = Path(libero_root).resolve()
    directory = Path(config_directory).resolve()
    base = root / "libero/libero"
    values = {
        "benchmark_root": str(base), "bddl_files": str(base / "bddl_files"),
        "init_states": str(base / "init_files"),
        "datasets": str(root / "libero/datasets"), "assets": str(base / "assets"),
    }
    for key in ("benchmark_root", "bddl_files", "init_states", "assets"):
        if not Path(values[key]).is_dir():
            raise FileNotFoundError(f"Missing LIBERO {key}: {values[key]}")
    # JSON is valid YAML, so this stage does not require an installed YAML reader.
    payload = json.dumps(values, indent=2, sort_keys=True) + "\n"
    destination = directory / "config.yaml"
    if destination.exists():
        if destination.read_text() != payload:
            raise ValueError(f"Refusing to overwrite a different LIBERO config: {destination}")
    else:
        directory.mkdir(parents=True, exist_ok=True)
        with destination.open("x") as stream:
            stream.write(payload)
    Path(values["datasets"]).mkdir(parents=True, exist_ok=True)
    return {"file": str(destination), "paths": values}


def installed_versions():
    versions = {"python": platform.python_version()}
    for name in EXPECTED_VERSIONS:
        if name != "python":
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
    return versions


def version_mismatches(versions):
    return {name: {"expected": expected, "actual": versions.get(name)}
            for name, expected in EXPECTED_VERSIONS.items()
            if versions.get(name) != expected}


def check_imports(loader=None):
    loader = importlib.import_module if loader is None else loader
    records = {}
    for name in IMPORT_MODULES:
        try:
            module = loader(name)
            records[name] = {"ok": True, "file": getattr(module, "__file__", None),
                             "version": getattr(module, "__version__", None)}
        except Exception as exc:
            records[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return records


def git_source_info(directory):
    directory = Path(directory).resolve()
    record = {"path": str(directory)}
    try:
        result = subprocess.run(["git", "-C", str(directory), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True, timeout=20)
        record["commit"] = result.stdout.strip()
        result = subprocess.run(["git", "-C", str(directory), "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True, check=True, timeout=20)
        record["tracked_changes"] = result.stdout.splitlines()
    except (OSError, subprocess.SubprocessError) as exc:
        record["commit"] = None
        record["error"] = str(exc)
    return record


def check_pip():
    result = subprocess.run([sys.executable, "-m", "pip", "check"],
                            capture_output=True, text=True, timeout=60)
    return {"ok": result.returncode == 0, "returncode": result.returncode,
            "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}


def render_initial_state():
    """No policy, CUDA rasterizer or action inference; only MuJoCo/OSMesa."""
    import numpy as np
    from libero.libero import benchmark
    from experiments.robot.libero.libero_utils import get_libero_env

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = suite.get_task(0)
    states = suite.get_task_init_states(0)
    env, instruction = get_libero_env(task, "openvla", resolution=256)
    try:
        env.reset()
        observation = env.set_init_state(states[0])
        image = np.asarray(observation["agentview_image"])
        if image.shape != (256, 256, 3) or image.dtype != np.uint8 or not np.any(image):
            raise ValueError(f"Invalid initial RGB image: {image.shape}, {image.dtype}")
        return {"ok": True, "suite": "libero_spatial", "task_id": 0,
                "initial_state": 0, "available_initial_states": len(states),
                "instruction": instruction, "shape": list(image.shape),
                "dtype": str(image.dtype), "raw_agentview_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                "initial_goal_satisfied": bool(env.check_success()),
                "policy_loaded": False, "backend": "osmesa"}
    finally:
        env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configure-only", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--libero-root", default=os.environ.get("LIBERO_ROOT", "/opt/libero"))
    parser.add_argument("--config-dir", default=os.environ.get("LIBERO_CONFIG_PATH", "/opt/libero-config"))
    args = parser.parse_args(argv)
    if args.configure_only and args.render:
        parser.error("--configure-only and --render cannot be combined")
    prepare_cpu_environment()
    os.environ["LIBERO_ROOT"] = str(Path(args.libero_root).resolve())
    os.environ["LIBERO_CONFIG_PATH"] = str(Path(args.config_dir).resolve())
    report = {"ok": False, "cpu_only": True, "weights_loaded": False,
              "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
              "backend": os.environ["MUJOCO_GL"], "configure_only": args.configure_only}
    try:
        # Third-party import diagnostics must not corrupt the JSON stdout stream.
        with contextlib.redirect_stdout(sys.stderr):
            report["configuration"] = configure_libero(args.libero_root, args.config_dir)
            if args.configure_only:
                report["ok"] = True
            else:
                report["expected_versions"] = dict(EXPECTED_VERSIONS)
                report["versions"] = installed_versions()
                report["version_mismatches"] = version_mismatches(report["versions"])
                report["pip_check"] = check_pip()
                report["imports"] = check_imports()
                report["sources"] = {
                    "openvla": git_source_info(os.environ.get("OPENVLA_ROOT", "/opt/openvla")),
                    "nvdiffrast": git_source_info(os.environ.get("NVDIFFRAST_ROOT", "/opt/nvdiffrast")),
                    "libero": git_source_info(args.libero_root),
                }
                imports_ok = all(item["ok"] for item in report["imports"].values())
                report["ok"] = not report["version_mismatches"] and report["pip_check"]["ok"] and imports_ok
                if args.render:
                    if not report["ok"]:
                        report["render"] = {"ok": False, "skipped": "Dependency/import checks did not pass"}
                    else:
                        report["render"] = render_initial_state()
    except Exception as exc:
        report["ok"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
