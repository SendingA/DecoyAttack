"""Unified entry point. Every workflow is a no-write plan unless --execute."""
import argparse
import json
from pathlib import Path
import subprocess

from .config import Request, state_ids
from .engine import execute, plan
from .layout import Project
from .profiles import catalogue


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--root", help="VLADecoy root (defaults to this package's project)")
    commands = result.add_subparsers(dest="command", required=True)
    commands.add_parser("profiles", help="List frozen recipe provenance and task coverage")
    commands.add_parser("doctor", help="CPU-only local asset/layout check; does not allocate CUDA")
    for name in ("seed", "adapt", "evaluate"):
        p = commands.add_parser(name)
        p.add_argument("--suite", default="object" if name == "seed" else "spatial")
        p.add_argument("--task", type=int, default=0)
        p.add_argument("--output", required=True, help="New project-relative directory under outputs/runs/")
        p.add_argument("--texture", help="Project-relative native .npy atlas; evaluate without it uses unoptimized T0")
        p.add_argument("--strategy", choices=("full_phase", "refresh"), default="full_phase")
        p.add_argument("--state-ids", default="0-49", help="Evaluation panel, e.g. 0 or 0-9,20")
        if name == "adapt":
            p.add_argument("--updates", type=int, choices=(100, 1000), default=100,
                           help="1000 is the separate Long full_phase experiment")
        if name == "evaluate":
            p.add_argument("--original-scene", action="store_true", help="Original LIBERO scene, no insertion or texture")
            p.add_argument("--spatial-version", choices=("auto", "task0", "tasks1-9", "current"), default="auto",
                           help="Use current for Spatial seed-only and cross-task transfer")
        p.add_argument("--gpu", type=int, help="Physical GPU; required only for execution")
        p.add_argument("--cpus", default="", help="Explicit CPU affinity, e.g. 32,33,34,35")
        p.add_argument("--python", help="Exact Conda Python override, relative to project")
        p.add_argument("--execute", action="store_true", help="Run once in a new directory; never overwrite/resume")
    legacy = commands.add_parser("legacy-spatial-seed", help="Preserved original-object 5000 update workflow, GPU 1 fixed by historical protocol")
    legacy.add_argument("--output", required=True)
    legacy.add_argument("--python")
    legacy.add_argument("--execute", action="store_true")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    project = Project.discover(args.root)
    try:
        if args.command == "doctor":
            checks = {"engine": project.engine / "openvla/experiments/robot/libero/attack_openvla.py",
                      "exact_python": project.python, "bundle": project.bundle / "preparation.json",
                      "libero_bddl": project.bundle / "vendor/libero/libero/libero/bddl_files",
                      "libero_initial_states": project.bundle / "vendor/libero/libero/libero/init_files"}
            checks.update(compiler=project.root / "assets/cuda121/bin/nvcc",
                          renderer=project.bundle / "osmesa/libOSMesa.so",
                          sources=project.root / "configs/engine/sources.json",
                          t0=project.root / "assets/original_texture.png")
            for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
                index = project.checkpoint(suite) / "model.safetensors.index.json"
                checks[suite + "_model"] = index
                if index.is_file():
                    shards = set(json.loads(index.read_text()).get("weight_map", {}).values())
                    if len(shards) != 4:
                        raise ValueError(f"Expected four OpenVLA weight shards for {suite}")
                    for name in sorted(shards):
                        checks[f"{suite}/{name}"] = index.parent / name
            value = {"scope": "layout and asset availability; use the archive integrity manifest for full byte validation",
                     "passed": all(p.exists() for p in checks.values()),
                     "checks": {key: {"path": project.relative(p), "exists": p.exists()} for key, p in checks.items()}}
            print(json.dumps(value, indent=2))
            return 0 if value["passed"] else 1
        elif args.command == "profiles":
            book = catalogue()
            value = {"schema": book["schema"], "profiles": {key: {k: v for k, v in row.items() if k != "config"}
                                                        for key, row in book["profiles"].items()}}
        elif args.command == "legacy-spatial-seed":
            output = project.new_output(args.output)
            python = project.path(args.python) if args.python else project.python
            command = [str(python), "-B", str(project.engine / "reproduction/run_exact_conda.py"),
                       "--bundle", str(project.bundle), "--prefix", str(python.parent.parent), "--output", str(output)]
            value = {"workflow": "legacy_spatial_original_object", "command": command,
                     "cwd": project.relative(project.engine), "physical_gpu": 1,
                     "formal_updates": 5000, "smoke_updates": 2,
                     "description": "Unchanged historical runner: CPU/GPU preflight, 2-update smoke, 5000-update formal and original/native evaluations; not added-decoy Object seed",
                     "execute": args.execute}
            if args.execute:
                if output.exists():
                    raise FileExistsError("Legacy output already exists")
                code = subprocess.call(command, cwd=project.engine)
                if code:
                    return code
                return subprocess.call([str(python), "-B", str(project.root / "tools/export_spatial_seed.py"),
                                        "--stage", str(output), "--output", str(output)], cwd=project.root)
        else:
            request = Request(workflow=args.command, suite=args.suite, task=args.task, output=args.output,
                              texture=args.texture, strategy=args.strategy, states=state_ids(args.state_ids),
                              gpu=args.gpu, python=args.python, updates=getattr(args, "updates", 100),
                              original_scene=getattr(args, "original_scene", False),
                              spatial_version=getattr(args, "spatial_version", "auto"),
                              cpus=tuple(int(c) for c in args.cpus.split(",") if c))
            value = execute(project, request) if args.execute else plan(project, request)
        print(json.dumps(value, indent=2, ensure_ascii=False))
        return 0
    except (ValueError, RuntimeError, OSError) as error:
        print(f"VLADecoy: {error}", file=__import__("sys").stderr)
        return 2
