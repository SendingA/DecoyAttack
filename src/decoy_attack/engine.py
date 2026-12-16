"""Command adapter, environment isolation and source/input provenance.

All numerical operations remain in vendor/tex3d. The original command builder
is used directly, so an adapter cannot silently rename or omit engine options.
"""
from dataclasses import asdict
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from .profiles import configuration


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def helpers(project):
    directory = project.engine / "reproduction"
    if not (directory / "run_decoy_exact.py").is_file():
        raise FileNotFoundError(f"Missing preserved engine: {directory}")
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    base = importlib.import_module("run_decoy_exact")
    if Path(base.__file__).resolve().parent != directory.resolve():
        raise RuntimeError("Another Tex3D checkout is already imported; use a fresh CLI process")
    return base


def plan(project, request):
    base = helpers(project)
    output = project.new_output(request.output)
    config, provenance = configuration(request)
    python = project.path(request.python) if request.python else project.python
    prefix = python.parent.parent
    texture = project.path(request.texture) if request.texture else None
    # Early Task 0 clean predates adaptation. Omit options its parser did not accept.
    extra = {key: config[key] for key in ("enable_attack", "decoy_original_scene", "decoy_adaptive",
             "attack_iters", "decoy_refresh_every", "decoy_sample_stride", "decoy_max_frames_per_state",
             "model_family", "load_in_8bit", "load_in_4bit", "use_wandb") if key in config}
    if request.workflow == "adapt":
        extra["decoy_init_texture_path"] = project.relative(texture, output)
    if request.workflow == "evaluate":
        extra["decoy_eval_state_ids"] = list(request.states)
        if texture:
            extra["load_texture_path"] = project.relative(texture, output)
    trials = len(request.states) if request.workflow == "evaluate" else 0
    command = base.command(output, config, prefix, output / "source", project.checkpoint(request.suite), trials, extra)
    command[0] = project.relative(python, output)
    flags = command[command.index("--pretrained_checkpoint"):]
    variable = {"--pretrained_checkpoint", "--local_log_dir", "--load_texture_path", "--decoy_init_texture_path",
                "--num_trials_per_task", "--decoy_eval_state_ids"}
    options = {key[2:]: value for key, value in zip(flags[::2], flags[1::2], strict=True) if key not in variable}
    if hashlib.sha256(json.dumps(options, sort_keys=True).encode()).hexdigest() != provenance["options_sha256"]:
        raise ValueError("Adapter changed historical engine options")
    if request.original_scene:
        command[2:3] = ["source/reproduction/original_scene_baseline_worker.py",
                        "--attack-script", command[2], "--proof-output", "original_scene_proof.json", "--"]
    return {"schema": "decoy_attack_plan_v1", "path_base": "VLADecoy root; command paths relative to output",
            "request": asdict(request), "output": project.relative(output), "command": command,
            "config": config, "profile_provenance": provenance, "optimizer_updates": config["attack_iters"],
            "evaluation_episodes": trials, "engine": "unchanged_preserved_tex3d", "physical_gpu": request.gpu,
            "python": project.relative(python), "bundle": project.relative(project.bundle),
            "checkpoint": project.relative(project.checkpoint(request.suite)),
            "texture": project.relative(texture) if texture else None,
            "execute": False, "output_must_not_exist": True}


def snapshot_sources(project, version, output):
    """Use only the files recorded for this version, including the original-scene guard."""
    manifest = json.loads((project.root / "configs/engine/sources.json").read_text())[version]
    sources = {}
    for name, entry in manifest["files"].items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Unsafe source path: {name}")
        target = output / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project.root / entry["path"], target)
        sources[name] = sha256(target)
        if sources[name] != entry["sha256"]:
            raise ValueError(f"Historical engine changed: {name}")
    return sources


def execute(project, request):
    record = plan(project, request)
    if request.gpu is None:
        raise ValueError("Execution requires --gpu; planning never selects or allocates a GPU")
    output = project.path(record["output"])
    if output.exists():
        raise FileExistsError(f"Output already exists; choose a new run name: {output}")
    python, checkpoint = project.path(record["python"]), project.path(record["checkpoint"])
    required = [python, project.bundle / "preparation.json", checkpoint / "model.safetensors.index.json"]
    if record["texture"]:
        required.append(project.path(record["texture"]))
    missing = [project.relative(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Required local assets missing: {missing}")
    base = helpers(project)
    admission = importlib.import_module("decoy_gpu_admission")
    observed = admission.admit_gpu(request.gpu, allow_shared=False)
    if request.cpus and not set(request.cpus).issubset(os.sched_getaffinity(0)):
        raise ValueError("Requested CPUs are outside the available affinity")
    output.mkdir(parents=True, exist_ok=False)
    sources = snapshot_sources(project, record["profile_provenance"]["source_version"], output)
    save(output / "source_hashes.json", sources)
    record["source_manifest_sha256"] = sha256(output / "source_hashes.json")
    record["parent_admission"] = observed
    record["execute"] = True
    record["input_sha256"] = sha256(project.path(record["texture"])) if record["texture"] else None
    record["model_metadata_sha256"] = {p.name: sha256(p) for p in checkpoint.iterdir() if p.suffix in (".json", ".py") and p.is_file()}
    save(output / "plan.json", record)
    save(output / "command.json", record["command"])
    # A fresh LIBERO config removes the original export's absolute paths without
    # rewriting the frozen bundle or any archived evidence.
    config_dir = output / "libero-config"
    config_dir.mkdir()
    libero = (project.bundle / "vendor/libero/libero/libero").resolve()
    config = {"benchmark_root": str(libero), "bddl_files": str(libero / "bddl_files"),
              "init_states": str(libero / "init_files"), "assets": str(libero / "assets"),
              "datasets": str(libero.parent / "datasets")}
    (config_dir / "config.yaml").write_text("".join(f"{key}: {json.dumps(value)}\n" for key, value in config.items()))
    env = base.environment(project.bundle, python.parent.parent, output, request.gpu)
    env["PYTHONPATH"] = str(project.root / "src") + os.pathsep + env["PYTHONPATH"]
    env["DECOY_ATTACK_ROOT"] = str(project.root)
    worker = [str(python), "-B", "-m", "decoy_attack.worker", str(output / "plan.json")]
    state = {"status": "running", "started_unix": time.time(), "workflow": request.workflow,
             "physical_gpu": request.gpu, "optimizer_updates": record["optimizer_updates"],
             "evaluation_episodes": record["evaluation_episodes"], "worker_command": worker}
    save(output / "launcher_status.json", state)
    child = None
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    launching = cleaning = termination_requested = False

    def terminate(signum, frame):
        nonlocal termination_requested
        if termination_requested:
            return
        termination_requested = True
        # Do not interrupt Popen before its child handle is assigned. No signal
        # mask/ignored disposition is inherited by the new worker. Repeated TERM
        # during cleanup must not interrupt reaping this run's own process group.
        if not launching and not cleaning:
            raise KeyboardInterrupt(f"Signal {signum}")

    signal.signal(signal.SIGTERM, terminate)
    try:
        with (output / "console.log").open("x") as log:
            launching = True
            try:
                child = subprocess.Popen(worker, cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
            finally:
                launching = False
            state["worker_pid"] = child.pid
            if termination_requested:
                raise KeyboardInterrupt(f"Signal {signal.SIGTERM}")
            while child.poll() is None:
                state["heartbeat_unix"] = time.time()
                save(output / "launcher_status.json", state)
                time.sleep(3)
        state["returncode"] = child.returncode
        if child.returncode:
            raise RuntimeError(f"Worker failed ({child.returncode}); inspect {output / 'console.log'}")
        if not (output / "validation.json").is_file():
            raise RuntimeError("Worker exited without a validation proof")
        state["status"] = "complete"
    except BaseException as error:
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=repr(error))
        raise
    finally:
        cleaning = True
        try:
            cleanup_error = base.stop_owned_process(child, process_group=True)
            if cleanup_error:
                state["cleanup_error"] = cleanup_error
            state["finished_unix"] = time.time()
            save(output / "launcher_status.json", state)
        finally:
            signal.signal(signal.SIGTERM, previous_sigterm)
    return state
