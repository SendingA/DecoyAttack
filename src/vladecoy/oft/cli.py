"""Plan and run standard OpenVLA-OFT evaluation from the VLADecoy checkout."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from decoy_attack.config import state_ids
from decoy_attack.layout import Project

from .recording import checkpoint_identity, file_sha256
from .suites import SUITES, get_suite, normalize_suite


PYTHON = "environment/conda_envs/oft-local/bin/python"


def add_parser(commands):
    group = commands.add_parser("oft", help="OpenVLA-OFT inference and fixed-texture comparisons")
    actions = group.add_subparsers(dest="oft_action", required=True)
    for name, description in (
        ("doctor", "Check the local OFT runtime and checkpoints without loading the model"),
        ("download", "Download or verify pinned OFT checkpoints"),
        ("clean", "Run the policy on original LIBERO scenes"),
        ("paired", "Compare original and fixed textures on the same added bowl"),
    ):
        parser = actions.add_parser(name, help=description)
        parser.add_argument("--suite", nargs="+", type=normalize_suite, default=list(SUITES),
                            help="spatial, object, goal, long (default: all four)")
        if name == "doctor":
            parser.add_argument("--hash", action="store_true", help="Read and verify every checkpoint byte")
            continue
        parser.add_argument("--resume", action="store_true")
        parser.add_argument("--execute", action="store_true", help="Run the plan (default: show only)")
        if name == "download":
            mode = parser.add_mutually_exclusive_group()
            mode.add_argument("--metadata-only", action="store_true")
            mode.add_argument("--verify-only", action="store_true")
            continue
        parser.add_argument("--name", default="oft_" + name, help="New directory name under outputs/runs")
        parser.add_argument("--tasks", "--task-ids", default="0-9", help="IDs from 0 to 9")
        parser.add_argument("--states", "--init-indices", default="0-4", help="IDs from 0 to 49")
        parser.add_argument("--gpu", type=int, help="Idle physical GPU for sequential execution")
        parser.add_argument("--allow-shared-gpu", action="store_true",
                            help="Use a selected GPU with at least 32 GiB free despite other processes")
        parser.add_argument("--seed", type=int, default=7)
        parser.add_argument("--wrist-mode", choices=("normal", "blocked"), default="normal",
                            help="Use the wrist image or replace it with uniform mid-gray at policy input")
        parser.add_argument("--checkpoint", help="Override a single suite's local checkpoint")
        if name == "paired":
            parser.add_argument("--fixed-texture", help="Opaque PNG, defaults to a neutral checkerboard")
            parser.add_argument("--decoy-position", type=float, nargs=3, metavar=("X", "Y", "Z"))
            parser.add_argument("--decoy-clearance", type=float, default=0.015)
    summary = actions.add_parser("summarize", help="Verify and aggregate fixed-texture evaluation workers")
    summary.add_argument("--runs", nargs="+", required=True, help="Worker directories containing manifest.json")
    summary.add_argument("--output", required=True, help="Report directory below outputs/")


def _runtime_env():
    env = dict(os.environ)
    for key in ("PYTHONPATH", "PYTHONHOME", "LIBERO_CONFIG_PATH", "LIBERO_ROOT",
                "LD_PRELOAD", "LD_LIBRARY_PATH", "VIRTUAL_ENV", "CONDA_PREFIX"):
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    return env


def _checkpoint_report(project, name, verify):
    spec = get_suite(name)
    base = project.path(spec["checkpoint_dir"])
    model = checkpoint_identity(base, name)
    result = dict(spec, indexed_shards=model["indexed_shards"], normalization_key=model["normalization_key"])
    if verify:
        manifest = project.root / "outputs/validation/oft-checkpoints" / name / "manifest.json"
        if not manifest.is_file():
            manifest = project.root / "outputs/runs/oft-checkpoints" / name / "manifest.json"
        proof = json.loads(manifest.read_text())
        if (proof.get("status") != "verified" or proof.get("repository") != spec["repository"]
                or proof.get("revision") != spec["revision"]):
            raise ValueError(f"Missing matching verified checkpoint manifest for {name}")
        files = proof["verified_files"]
        names = {row["name"] for row in files}
        if (len(names) != len(files) or not set(model["files"]) <= names
                or sum(row["size_bytes"] for row in files) != proof["total_bytes"]):
            raise ValueError(f"Checkpoint file set differs from manifest for {name}")
        for row in files:
            path = (base / row["name"]).resolve()
            if (not path.is_relative_to(base) or path.stat().st_size != row["size_bytes"]
                    or file_sha256(path) != row["sha256"]):
                raise ValueError(f"Checksum mismatch for {name}/{row['name']}")
        result.update(verified_files=len(files), verified_bytes=proof["total_bytes"])
    return result


def doctor(project, suites, verify=False):
    problems, checkpoints = [], []
    for name in suites:
        try:
            checkpoints.append(_checkpoint_report(project, name, verify))
        except (OSError, ValueError, KeyError) as error:
            problems.append(f"{name}: {error}")
    versions = json.loads((project.root / "environment/oft/sources.json").read_text())
    for key, source in versions.items():
        marker = project.root / "assets/oft" / key / ".revision"
        if not marker.is_file() or marker.read_text().strip() != source["revision"]:
            problems.append(f"Missing or wrong source revision for {key}")
    python = project.root / PYTHON
    runtime = {}
    if not python.is_file():
        problems.append("Missing OFT Python. Run scripts/setup_oft_environment.py")
    else:
        probe = """import importlib.util as u, json, sys
from pathlib import Path
mods = ['prismatic','libero','transformers','torch','tensorflow','diffusers','mujoco','robosuite']
def location(name):
    spec = u.find_spec(name)
    if spec is None:
        return None
    path = Path(spec.origin or next(iter(spec.submodule_search_locations))).resolve()
    root = Path.cwd()
    base = (root / 'environment/conda_envs/openvla-local').resolve()
    if path.is_relative_to(root):
        return str(path.relative_to(root))
    return str(path) if path.is_relative_to(base) else None
print(json.dumps({'python': sys.version.split()[0], 'modules': {m: location(m) for m in mods}}))
"""
        proc = subprocess.run([python, "-B", "-c", probe], cwd=project.root, env=_runtime_env(),
                              capture_output=True, text=True, timeout=60)
        if proc.returncode:
            problems.append(proc.stderr[-500:])
        else:
            runtime = json.loads(proc.stdout.splitlines()[-1])
            for key, path in runtime["modules"].items():
                if not path:
                    problems.append(f"Missing or external package {key}")
    return {"status": "blocked" if problems else "ready", "model_loaded": False,
            "runtime": runtime, "checkpoints": checkpoints, "problems": problems}


def _plan(args, project):
    common = []
    if args.oft_action == "download":
        for option in ("metadata_only", "verify_only"):
            if getattr(args, option):
                common.append("--" + option.replace("_", "-"))
        jobs = [[PYTHON, "-B", "scripts/download_oft_checkpoint.py", "--suite", suite, *common]
                for suite in args.suite]
        base = "outputs/runs/oft-checkpoints"
        count = 0
    else:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.name):
            raise ValueError("Use a single run name with letters, numbers, dash, dot or underscore")
        tasks, states = state_ids(args.tasks), state_ids(args.states)
        if max(tasks) > 9 or args.gpu is not None and args.gpu < 0:
            raise ValueError("Tasks must be in 0..9 and GPU nonnegative")
        if args.execute and args.gpu is None:
            raise ValueError("Specify a physical --gpu to execute")
        if args.checkpoint and len(args.suite) != 1:
            raise ValueError("--checkpoint requires exactly one suite")
        base = f"outputs/runs/{args.name}"
        project.new_output(base)
        common += ["--task-ids", ",".join(map(str, tasks)), "--init-indices", ",".join(map(str, states)),
                   "--seed", str(args.seed), "--wrist-mode", args.wrist_mode]
        if args.gpu is not None:
            common += ["--gpu", str(args.gpu)]
        if args.checkpoint:
            common += ["--checkpoint", args.checkpoint]
        paired = args.oft_action == "paired"
        if paired:
            if args.fixed_texture:
                common += ["--fixed-texture", args.fixed_texture]
            if args.decoy_position:
                if not all(math.isfinite(value) for value in args.decoy_position):
                    raise ValueError("Position must be finite")
                common += ["--decoy-position", *map(str, args.decoy_position)]
            if not math.isfinite(args.decoy_clearance) or args.decoy_clearance < 0:
                raise ValueError("Clearance must be nonnegative and finite")
            common += ["--decoy-clearance", str(args.decoy_clearance)]
        jobs = [[PYTHON, "-B", f"scripts/run_oft_{args.oft_action}_eval.py", "--suite", suite,
                 "--output", f"{base}/{suite}", *common] for suite in args.suite]
        count = len(tasks) * len(states) * len(args.suite) * (2 if paired else 1)
    return {"status": "planned", "model": "OpenVLA-OFT", "operation": args.oft_action,
            "wrist_mode": getattr(args, "wrist_mode", None), "suites": args.suite,
            "expected_episodes": count, "output": base, "commands": jobs}


def _summarize(project, runs, output):
    from .paired_summary import collect_runs, write_outputs
    target = project.path(output)
    if not target.is_relative_to(project.root / "outputs"):
        raise ValueError("Select an output directory under outputs/")
    sources = [project.path(worker) for worker in runs]
    if target in sources:
        raise ValueError("Use a report directory separate from worker directories")
    report = collect_runs(sources, target)
    write_outputs(report, target)
    return {"status": report["status"], "completed_pairs": report["completed_pairs"],
            "expected_pairs": report["expected_pairs"], "output": project.relative(target)}


def invoke(args, project=None):
    project = project or Project.discover()
    if args.oft_action == "summarize":
        return _summarize(project, args.runs, args.output)
    if len(set(args.suite)) != len(args.suite):
        raise ValueError("Duplicate suite")
    if args.oft_action == "doctor":
        return doctor(project, args.suite, args.hash)
    plan = _plan(args, project)
    if not args.execute:
        return plan
    if not (project.root / PYTHON).is_file():
        raise FileNotFoundError("OFT Python is missing. Run scripts/setup_oft_environment.py")
    base = project.root / plan["output"]
    workers = [base / suite for suite in args.suite]
    download = args.oft_action == "download"
    if not args.resume and any((worker / "manifest.json").exists() for worker in workers):
        raise FileExistsError("Output already contains a run. Use --resume or choose another name")
    results = []
    for suite, worker, command in zip(args.suite, workers, plan["commands"]):
        if args.resume and (worker / "manifest.json").is_file():
            command.append("--resume")
        if not download:
            from decoy_attack.engine import helpers
            helpers(project)
            import decoy_gpu_admission
            if args.allow_shared_gpu:
                decoy_gpu_admission.admit_gpu(args.gpu, allow_shared=True)
            else:
                decoy_gpu_admission.admit_gpu(args.gpu)
        proc = subprocess.run(command, cwd=project.root, env=_runtime_env(), stdout=sys.stderr)
        if proc.returncode != 0:
            raise RuntimeError(f"{suite} exited with {proc.returncode}. See {project.relative(worker)}")
        if not download:
            summary = json.loads((worker / "summary.json").read_text())
            results.append({"suite": suite, **summary})
    plan["status"] = "complete"
    plan["results"] = results
    if args.oft_action == "paired":
        plan["paired"] = _summarize(project, workers, base / "results")
        plan["status"] = plan["paired"]["status"]
    return plan
