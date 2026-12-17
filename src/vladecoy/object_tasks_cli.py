"""Project-local commands for ordinary added-object pick-and-place tasks."""

import argparse
from dataclasses import asdict
import os
from pathlib import Path
import subprocess

from decoy_attack.config import state_ids
from decoy_attack.layout import Project


TASKS_DIRECTORY = "outputs/object_pick_place_tasks"
LIBERO_ROOT = "assets/conda_docker_exact_v1/vendor/libero"
OPENVLA_SOURCE = "assets/conda_docker_exact_v1/vendor/openvla"
CHECKPOINT = "assets/models/openvla-7b-finetuned-libero-object"


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Must be positive")
    return result


def nonnegative_int(value):
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("Must be nonnegative")
    return result


def task_ids(value):
    try:
        ids = state_ids(value)
        if max(ids) > 14:
            raise ValueError("Task IDs must be in 0..14")
        return ids
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def add_parser(commands):
    parser = commands.add_parser("object-tasks", help="Build and evaluate added-object basket tasks 10--14")
    actions = parser.add_subparsers(dest="object_task_action", required=True)
    actions.add_parser("list", help="List the five additions without importing a simulator or model")
    for name, description in (
        ("build", "Generate task descriptions, initial states and scene previews"),
        ("validate", "Check native basket goals and passive physical placement"),
        ("evaluate", "Run the normal OpenVLA Object policy on the selected tasks"),
    ):
        action = actions.add_parser(name, help=description)
        action.add_argument("--python", help="Python executable relative to the project root")
        action.add_argument("--libero-root", default=LIBERO_ROOT)
        action.add_argument("--gpu", type=nonnegative_int, default=4 if name == "validate" else 3,
                            help="Physical NVIDIA GPU index")
        action.add_argument("--resolution", type=positive_int, default=256)
        if name == "build":
            action.add_argument("--output", default=TASKS_DIRECTORY)
            action.add_argument("--num-states", type=positive_int, default=3)
            action.add_argument("--seed", type=int, default=0)
        elif name == "validate":
            action.add_argument("--tasks-dir", "--tasks", dest="tasks_dir", default=TASKS_DIRECTORY)
            action.add_argument("--output", default="outputs/object_pick_place_goal_validation")
            action.add_argument("--settle-steps", type=positive_int, default=120)
            action.add_argument("--drop-height", type=float, default=0.20)
        else:
            action.add_argument("--tasks-dir", default=TASKS_DIRECTORY)
            action.add_argument("--output", default="outputs/runs/object_pick_place_eval")
            action.add_argument("--checkpoint", default=CHECKPOINT)
            action.add_argument("--openvla-source", default=OPENVLA_SOURCE)
            action.add_argument("--task-ids", type=task_ids, default=tuple(range(10, 15)))
            action.add_argument("--episodes", type=positive_int, default=1)
            action.add_argument("--state-id", type=nonnegative_int, default=0)
            action.add_argument("--max-steps", type=positive_int, default=280)
            action.add_argument("--wait-steps", type=nonnegative_int, default=10)
            action.add_argument("--seed", type=int, default=7)
            action.add_argument("--video-fps", type=positive_int, default=20)
    return parser


def executable_path(project, value):
    """Retain a venv Python symlink instead of resolving it to its base Python."""
    path = Path(value).expanduser() if value else project.python
    return Path(os.path.abspath(path if path.is_absolute() else project.root / path))


def runtime_environment(project, python, libero_root, openvla_source):
    """Set dynamic-library paths before starting the project Python process."""
    environment = dict(os.environ)
    for key in ("PYTHONHOME", "PYTHONPATH", "LD_PRELOAD", "LD_LIBRARY_PATH", "LIBERO_CONFIG_PATH",
                "LIBERO_ROOT", "MUJOCO_GL", "PYOPENGL_PLATFORM", "MUJOCO_EGL_DEVICE_ID",
                "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "LIBRARY_PATH"):
        environment.pop(key, None)
    prefix = python.parent.parent
    cuda = project.root / "assets/cuda121"
    osmesa = project.bundle / "osmesa"
    environment.update({
        "PATH": os.pathsep.join(map(str, (prefix / "bin", cuda / "bin", Path("/usr/bin"), Path("/bin")))),
        "CONDA_PREFIX": str(prefix),
        "PYTHONPATH": os.pathsep.join(map(str, (project.root / "src", project.engine / "openvla",
                                                openvla_source, libero_root))),
        "LD_LIBRARY_PATH": os.pathsep.join(map(str, (osmesa, prefix / "lib"))),
        "LD_PRELOAD": str(osmesa / "libstdc++.so.6"),
        "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
    })
    return environment


def invoke(args, project=None):
    project = project or Project.discover()
    if args.object_task_action == "list":
        from .object_tasks import TASK_SPECS
        return {"suite": "libero_object_extended", "original_task_ids": list(range(10)),
                "new_task_ids": [spec.task_id for spec in TASK_SPECS],
                "success_definition": "In(new_target, basket_1_contain_region)",
                "tasks": [asdict(spec) for spec in TASK_SPECS]}

    action = args.object_task_action
    scripts = {"build": "build_extended_object_tasks.py", "validate": "validate_extended_object_goals.py",
               "evaluate": "run_extended_object_eval.py"}
    python = executable_path(project, args.python)
    script = project.root / "scripts" / scripts[action]
    if not python.is_file() or not script.is_file():
        raise FileNotFoundError("Project Python or object-task script is missing; check the local environment")
    libero_root = project.path(args.libero_root)
    openvla_source = project.path(getattr(args, "openvla_source", OPENVLA_SOURCE))
    command = [str(python), "-B", str(script), "--libero-root", str(libero_root),
               "--output", str(project.path(args.output)), "--gpu", str(args.gpu),
               "--resolution", str(args.resolution)]
    if action == "build":
        command += ["--num-states", str(args.num_states), "--seed", str(args.seed)]
    elif action == "validate":
        command += ["--tasks", str(project.path(args.tasks_dir)), "--settle-steps", str(args.settle_steps),
                    "--drop-height", str(args.drop_height)]
    else:
        command += ["--tasks-dir", str(project.path(args.tasks_dir)),
                    "--checkpoint", str(project.path(args.checkpoint)), "--openvla-source", str(openvla_source),
                    "--task-ids", ",".join(map(str, args.task_ids)), "--episodes", str(args.episodes),
                    "--state-id", str(args.state_id), "--max-steps", str(args.max_steps),
                    "--wait-steps", str(args.wait_steps), "--seed", str(args.seed),
                    "--video-fps", str(args.video_fps)]
    environment = runtime_environment(project, python, libero_root, openvla_source)
    subprocess.run(command, cwd=project.root, env=environment, check=True)
    return {"status": "complete", "operation": action, "suite": "libero_object_extended",
            "output": project.relative(project.path(args.output)), "python": project.relative(python)}
