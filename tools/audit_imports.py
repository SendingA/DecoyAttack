#!/usr/bin/env python3
"""Import the OpenVLA runtime without visible GPUs and reject paths outside this project."""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "outputs/engine"
APPROVED_ENV = (ROOT / "environment/conda_envs/openvla-local").resolve()


def location(path: Path) -> str:
    path = path.resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def inspect_worker(version: str):
    names = ["decoy_attack", "torch", "numpy", "transformers", "mujoco", "nvdiffrast.torch",
             "libero.libero.benchmark", "prismatic", "experiments.robot.libero.attack_openvla",
             "experiments.robot.libero.tex3d_decoy_attack"]
    if version != "task0-clean":
        names.append("experiments.robot.libero.tex3d_decoy_adaptation")
    for name in names:
        importlib.import_module(name)
    import torch

    modules = {}
    for name, module in list(sys.modules.items()):
        raw = getattr(module, "__file__", None)
        if not raw or not (name.startswith(("decoy_attack", "libero", "prismatic", "nvdiffrast", "experiments",
                                            "tex3d_")) or name in names):
            continue
        path = Path(raw).resolve()
        if not (path.is_relative_to(ROOT) or path.is_relative_to(APPROVED_ENV)):
            raise RuntimeError(f"Imported module outside the approved project environment: {path}")
        modules[name] = location(path)
    paths = [Path(p or os.getcwd()).resolve() for p in sys.path]
    paths = [path for path in paths if path.exists()]
    if any(not (path.is_relative_to(ROOT) or path.is_relative_to(APPROVED_ENV)) for path in paths):
        raise RuntimeError("Python search path escapes the approved project environment")
    paths = [location(path) for path in paths]
    external = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        path = Path(line.split()[-1])
        if path.is_relative_to(ROOT.parent) and not path.resolve().is_relative_to(ROOT):
            external.add(str(path))
    record = {"snapshot": version, "python_prefix": location(Path(sys.prefix)),
              "gpu_initialized": torch.cuda.is_initialized(), "modules": modules, "sys_path": paths,
              "external_workspace_libraries": sorted(external)}
    if external or record["gpu_initialized"]:
        raise RuntimeError(f"CPU import isolation failed: {record}")
    print("AUDIT=" + json.dumps(record))


def audit(python: Path, version: str):
    sys.path.insert(0, str(ROOT / "src"))
    from decoy_attack.engine import helpers, snapshot_sources
    from decoy_attack.layout import Project

    project = Project.discover(ROOT)
    base = helpers(project)
    with TemporaryDirectory(dir=REPORTS, prefix="import-") as directory:
        stage = Path(directory)
        snapshot_sources(project, version, stage)
        env = base.environment(project.bundle, python.parent.parent, stage, 0)
        env.update(CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1", HOME=directory, TMPDIR=directory,
                   PYTHONPATH=str(ROOT / "src") + os.pathsep + env["PYTHONPATH"])
        libero = project.bundle / "vendor/libero/libero/libero"
        config = {"benchmark_root": libero, "bddl_files": libero / "bddl_files", "assets": libero / "assets",
                  "init_states": libero / "init_files", "datasets": libero.parent / "datasets"}
        folder = Path(env["LIBERO_CONFIG_PATH"])
        folder.mkdir()
        (folder / "config.yaml").write_text(json.dumps({key: str(path) for key, path in config.items()}))
        result = subprocess.run([str(python), "-B", str(Path(__file__).resolve()), "--worker", version], cwd=stage,
                                env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        log = REPORTS / f"imports-{version}.log"
        log.write_text(result.stdout)
        if result.returncode:
            raise RuntimeError(f"CPU imports failed for {version}, see {log}")
        data = next(line[6:] for line in result.stdout.splitlines() if line.startswith("AUDIT="))
        report = json.loads(data)
        source = Path(report["modules"]["experiments.robot.libero.attack_openvla"])
        if not (ROOT / source).is_relative_to(stage / "source"):
            raise ValueError("The Python path did not select the archived snapshot")
        # Transient import directories disappear after the audit.
        return json.loads(json.dumps(report).replace(str(stage.relative_to(ROOT)), "<snapshot>"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=Path("environment/conda_envs/tex3d-docker-v6/bin/python"))
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return inspect_worker(args.worker)
    REPORTS.mkdir(parents=True, exist_ok=True)
    python = (ROOT / args.python).resolve(strict=True)
    if not (python.is_relative_to(ROOT) or python.is_relative_to(APPROVED_ENV)):
        raise ValueError("Expected a project-local or approved linked interpreter")
    result = {key: audit(python, key) for key in json.loads((ROOT / "configs/engine/sources.json").read_text())}
    (REPORTS / "import_validation.json").write_text(json.dumps({"passed": True, "snapshots": result}, indent=2) + "\n")
    print(json.dumps({k: len(v["modules"]) for k, v in result.items()}))


if __name__ == "__main__":
    main()
