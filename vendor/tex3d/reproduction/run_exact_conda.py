"""Run the byte-identical Docker v6 attack payload on host Conda, without FBD fixes.

From tex3d/: python3 -B reproduction/run_exact_conda.py --detach
The only adaptations to the frozen workflow are ROOT and CHECKPOINT paths.
Defaults: new run, GPU 1 only, two-step smoke then 5000 updates + 50-state pairs.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from paths import PROJECT_ROOT, project_path, relative_path
from prepare_exact_conda import digest, save

BUNDLE = "../tex3d_runtime/conda_docker_exact_v1"
PREFIX = "../conda_envs/tex3d-docker-v6"
OUTPUT = "../tex3d_runtime/runs/conda_docker_exact_task0_5000_v1"
REFERENCE = "../tex3d_runtime/runs/docker_spatial_task0_v1"
CHECKPOINT = "../tex3d_runtime/models/openvla-7b-finetuned-libero-spatial"


def environment(bundle, prefix):
    result = dict(os.environ)
    cuda = project_path("../tex3d_runtime/cuda121")
    for key in ("PYTHONHOME", "PYTHONPATH", "MUJOCO_EGL_DEVICE_ID", "LD_PRELOAD", "LD_LIBRARY_PATH",
                "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "LIBRARY_PATH"):
        result.pop(key, None)
    result.update(CUDA_VISIBLE_DEVICES="1", MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa",
        CUDA_HOME=str(cuda), CC=str(cuda / "bin/x86_64-conda-linux-gnu-cc"),
        CXX=str(cuda / "bin/x86_64-conda-linux-gnu-c++"),
        PATH=f"{prefix}/bin:{cuda}/bin:/usr/bin:/bin", CONDA_PREFIX=str(prefix),
        PYTHONPATH=f"{bundle}/project/openvla:{bundle}/vendor/openvla:{bundle}/vendor/nvdiffrast:{bundle}/vendor/libero",
        LIBERO_ROOT=str(bundle / "vendor/libero"), LIBERO_CONFIG_PATH=str(bundle / "libero-config"),
        LD_PRELOAD=str(bundle / "osmesa/libstdc++.so.6"),
        LD_LIBRARY_PATH=f"{bundle}/osmesa:{prefix}/lib", TORCH_CUDA_ARCH_LIST="8.9", MAX_JOBS="4",
        PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled",
        TF_CPP_MIN_LOG_LEVEL="2", TF_NUM_INTRAOP_THREADS="4", TF_NUM_INTEROP_THREADS="2",
        OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8")
    headers = [prefix / "lib/python3.10/site-packages/nvidia" / name / "include"
               for name in ("cublas", "cusparse", "cusolver", "curand")]
    result["CPATH"] = ":".join(map(str, headers))
    for key, folder in (("HF_HOME", "huggingface"), ("TORCH_HOME", "torch"),
                        ("TORCH_EXTENSIONS_DIR", "torch_extensions"), ("NUMBA_CACHE_DIR", "numba"),
                        ("MPLCONFIGDIR", "matplotlib"), ("XDG_CACHE_HOME", "xdg"),
                        ("MESA_SHADER_CACHE_DIR", "mesa")):
        result[key] = str(bundle / "cache" / folder)
    return result


def verify_bundle(bundle):
    preparation = json.loads((bundle / "preparation.json").read_text())
    if preparation["status"] != "complete" or not preparation["exact_package_versions"]:
        raise RuntimeError("Environment preparation incomplete")
    for relative, sha in json.loads((bundle / "frozen-files.json").read_text()).items():
        if digest(bundle / relative) != sha:
            raise RuntimeError(f"Frozen payload changed: {relative}")
    for name, sha in preparation["osmesa_sha256"].items():
        if digest(bundle / "osmesa" / name) != sha:
            raise RuntimeError(f"Mesa library changed: {name}")
    protocol = json.loads((bundle / "project/reproduction/docker_openvla/task0_protocol.json").read_text())
    expected = {"attack_iters": 5000, "evaluation_trials": 50, "physical_gpu": 1,
                "attack_epsilon": 128/255, "attack_lr": .05, "num_train_init_states": 10,
                "train_frames_per_state": 1, "frame_collect_with_policy": False,
                "taao": False, "multiview": False, "eot": False}
    if any(protocol.get(k) != v for k, v in expected.items()):
        raise RuntimeError("Frozen protocol differs from approved experiment")
    reference = json.loads((project_path(REFERENCE) / "formal/status.json").read_text())
    for name, sha in reference["source_hashes"].items():
        if digest(bundle / "project" / name) != sha:
            raise RuntimeError(f"Source differs from completed Docker experiment: {name}")
    config = bundle / "project/reproduction/docker_openvla/task0_protocol.json"
    if digest(config) != reference["config_sha256"]:
        raise RuntimeError("Protocol differs from completed Docker experiment")
    return preparation


def gpu_guard():
    row = subprocess.check_output(["nvidia-smi", "-i", "1", "--query-gpu=uuid,memory.used,utilization.gpu",
                                   "--format=csv,noheader,nounits"], text=True).strip().split(",")
    uuid, memory, utilization = [v.strip() for v in row]
    pids = subprocess.check_output(["nvidia-smi", "-i", "1", "--query-compute-apps=pid",
                                   "--format=csv,noheader,nounits"], text=True).strip()
    if int(memory) >= 500 or int(utilization) >= 10 or pids:
        raise RuntimeError("GPU 1 is occupied; no unrelated process stopped, no GPU switched")
    return uuid


def load_workflow(bundle):
    source = bundle / "project/reproduction/docker_openvla/run_container.py"
    spec = importlib.util.spec_from_file_location("frozen_docker_workflow", source)
    workflow = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(workflow)
    workflow.ROOT = bundle / "project"
    workflow.CHECKPOINT = project_path(CHECKPOINT)
    return workflow


def version_mismatches(expected, actual):
    # pip list canonicalizes PEP 440 versions; importlib returns raw metadata.
    # e.g. thop's 0.1.1-2209072238 == 0.1.1.post2209072238.
    from packaging.version import Version
    return {r["name"]: [r["version"], actual[r["name"]]] for r in expected
            if Version(actual[r["name"]]) != Version(r["version"])}


def preflight(bundle, output, prefix):
    import importlib.metadata
    import numpy as np
    import torch
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    import nvdiffrast.torch as dr
    from OpenGL import GL
    from libero.libero import benchmark
    from experiments.robot.libero.libero_utils import get_libero_env, get_libero_dummy_action

    if Path(sys.prefix).resolve() != prefix or sys.version_info[:3] != (3, 10, 10):
        raise RuntimeError("Wrong relocated Conda interpreter")
    expected = json.loads((bundle / "export/docker-pip-list.json").read_text())
    actual = {r["name"]: importlib.metadata.version(r["name"]) for r in expected}
    mismatch = version_mismatches(expected, actual)
    if mismatch:
        raise RuntimeError(f"A package version has changed since Docker export: {mismatch}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Require exactly one CUDA device")
    ctx = dr.RasterizeCudaContext(device="cuda")
    pos = torch.tensor([[[-.5,-.5,0,1],[.5,-.5,0,1],[0,.5,0,1]]], device="cuda")
    faces = torch.tensor([[0,1,2]], device="cuda", dtype=torch.int32)
    colors = torch.ones(1,3,3, device="cuda", requires_grad=True)
    raster, _ = dr.rasterize(ctx, pos, faces, resolution=(32,32))
    image, _ = dr.interpolate(colors, raster, faces)
    image.sum().backward()
    if not torch.isfinite(colors.grad).all() or colors.grad.norm() <= 0:
        raise RuntimeError("Differentiable rasterizer gradient failed")
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    states = suite.get_task_init_states(0)
    if len(states) != 50:
        raise RuntimeError("Initial-state count differs from Docker")
    env, instruction = get_libero_env(suite.get_task(0), "openvla", 256)
    try:
        env.reset()
        obs = env.set_init_state(states[0])
        for _ in range(10):
            obs, _, _, _ = env.step(get_libero_dummy_action("openvla"))
        rgb = obs["agentview_image"]
        if rgb.shape != (256,256,3) or rgb.std() < 1:
            raise RuntimeError("Invalid LIBERO image")
        from PIL import Image
        Image.fromarray(rgb).save(output / "preflight-native.png")
        graphics = {name: GL.glGetString(token).decode() for name, token in (
            ("version", GL.GL_VERSION), ("renderer", GL.GL_RENDERER))}
    finally:
        env.close()
    reference = json.loads((project_path(REFERENCE) / "preflight.json").read_text())
    sha = hashlib.sha256(rgb.tobytes()).hexdigest()
    report = dict(passed=False, python=sys.version, package_count=len(expected), package_versions=actual,
        cuda_device_count=1, cuda_device_name=torch.cuda.get_device_name(0), gradient_norm=float(colors.grad.norm()),
        instruction=instruction, initial_state_count=len(states), native_frame_sha256=sha,
        docker_native_frame_sha256=reference["native_frame_sha256"],
        native_frame_identical=(sha == reference["native_frame_sha256"]), opengl=graphics,
        execution="host_conda_not_docker", renderer="unchanged_legacy_with_occlusion_artifacts",
        compiler=subprocess.check_output([os.environ["CXX"], "--version"], text=True).splitlines()[0],
        nvcc=subprocess.check_output([str(Path(os.environ["CUDA_HOME"]) / "bin/nvcc"), "--version"], text=True),
        host_os=Path("/etc/os-release").read_text())
    save(output / "preflight.json", report)
    if not report["native_frame_identical"]:
        raise RuntimeError("Native preflight pixels differ from Docker; stop for diagnosis before training")
    report["passed"] = True
    save(output / "preflight.json", report)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", default=BUNDLE)
    parser.add_argument("--prefix", default=PREFIX)
    parser.add_argument("--output", default=OUTPUT)
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--child-phase", choices=("preflight", "smoke", "formal"))
    args = parser.parse_args()
    bundle, prefix, output = map(project_path, (args.bundle, args.prefix, args.output))
    if args.child_phase:
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:8])
        verify_bundle(bundle)
        if args.child_phase == "preflight":
            preflight(bundle, output, prefix)
        else:
            workflow = load_workflow(bundle)
            sys.argv = [str(workflow.__file__), "--phase", args.child_phase,
                        "--output", relative_path(output / args.child_phase)]
            if args.child_phase == "formal":
                sys.argv += ["--smoke-result", relative_path(output / "smoke/status.json")]
            workflow.main()
        return
    if output.exists():
        raise FileExistsError("Use a NEW output directory; historical experiments are immutable")
    if args.detach:
        output.parent.mkdir(parents=True, exist_ok=True)
        log = output.with_name(output.name + ".launch.log")
        command = [relative_path(sys.executable), "-B", relative_path(__file__)]
        command += [a for a in sys.argv[1:] if a != "--detach"]
        with log.open("x") as handle:
            child = subprocess.Popen(command, cwd=PROJECT_ROOT, stdin=subprocess.DEVNULL,
                                     stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        launch = dict(pid=child.pid, command=command, output=relative_path(output), log=relative_path(log))
        save(log.with_suffix(".json"), launch)
        print(json.dumps(launch, indent=2))
        return
    prepared = verify_bundle(bundle)
    uuid = gpu_guard()
    output.mkdir(parents=True)
    shutil.copyfile(__file__, output / "host-launcher.py")
    save(output / "environment-preparation.json", prepared)
    env = environment(bundle, prefix)
    # Only path relocation: keep the frozen Docker payload untouched after a move.
    config_path = output / "libero-config"
    config_path.mkdir()
    libero = (bundle / "vendor/libero/libero/libero").resolve()
    save(config_path / "config.yaml", {
        "benchmark_root": str(libero), "bddl_files": str(libero / "bddl_files"),
        "init_states": str(libero / "init_files"), "assets": str(libero / "assets"),
        "datasets": str(libero.parent / "datasets"),
    })
    env["LIBERO_CONFIG_PATH"] = str(config_path)
    state = dict(status="running", stage="preflight", pid=os.getpid(), started_unix=time.time(),
        physical_gpu=1, gpu_uuid=uuid, execution="host_conda", bundle=relative_path(bundle), prefix=relative_path(prefix),
        docker_reference=REFERENCE, artifact_paths_relative_to="this_run_directory", phases={},
        unchanged_docker_attack_source=True, occlusion_fixes=False,
        budget=dict(training_updates=5000, evaluation_states=50, formal_episodes=150))
    child = None

    def update():
        state["heartbeat_unix"] = time.time()
        save(output / "status.json", state)

    def stop(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    update()
    try:
        for phase in ("preflight", "smoke", "formal"):
            if gpu_guard() != uuid:
                raise RuntimeError("GPU UUID changed")
            command = [relative_path(prefix / "bin/python"), "-B", relative_path(__file__), "--child-phase", phase,
                "--bundle", relative_path(bundle), "--prefix", relative_path(prefix), "--output", relative_path(output)]
            save(output / (phase + ".command.json"), command)
            state["stage"] = phase
            state["phases"][phase] = dict(status="running", started_unix=time.time())
            update()
            with (output / (phase + ".log")).open("x") as log:
                child = subprocess.Popen(command, cwd=PROJECT_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
                while child.poll() is None:
                    progress = read_json(output / phase / "status.json")
                    if progress:
                        state["phases"][phase]["progress"] = progress
                        stage = progress.get("current_stage")
                        if stage:
                            for summary_path in (output / phase / stage).glob("*.summary.json"):
                                summary = read_json(summary_path)
                                if summary:
                                    state["phases"][phase]["evaluation"] = {
                                        k: summary[k] for k in ("total_episodes", "successes", "task_failure_rate")}
                    update()
                    time.sleep(5)
            progress = read_json(output / phase / "status.json")
            if progress:
                state["phases"][phase]["progress"] = progress
            state["phases"][phase].update(status="complete" if child.returncode == 0 else "failed",
                                          exit_code=child.returncode, finished_unix=time.time())
            update()
            if child.returncode:
                raise RuntimeError(f"{phase} failed; inspect {phase}.log and stage console.log")
            if phase == "preflight" and not read_json(output / "preflight.json")["passed"]:
                raise RuntimeError("Preflight did not pass")
            if phase == "smoke" and not (progress["status"] == "complete" and progress["smoke_passed"]):
                raise RuntimeError("Smoke failed; formal training not started")
        verify_bundle(bundle)
        actual = json.loads((output / "formal/results.json").read_text())
        reference = json.loads((project_path(REFERENCE) / "formal/results.json").read_text())
        compare = {mode: {group: {key: dict(conda=actual[mode][group][key], docker=reference[mode][group][key])
                     for key in ("clean_task_failure_rate", "attack_task_failure_rate", "conditional_ASR")}
                     for group in ("seen_0_9", "unseen_10_49", "all_0_49")}
                   for mode in ("composite", "native")}
        save(output / "comparison.json", dict(execution="host_conda", source_and_protocol_identical=True,
            rendering_fixes=False, metrics=compare,
            caveats=["Same seed does not guarantee identical floating-point GPU optimization",
                     "Host system/compiler differences are recorded in preflight.json",
                     "Legacy composite occlusion and shared-asset behavior deliberately retained"]))
        state.update(status="complete", stage="complete", results="formal/results.json", comparison="comparison.json")
    except BaseException as error:
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=repr(error))
        if child is not None and child.poll() is None:
            # This is an isolated process group containing ONLY this run's children.
            os.killpg(child.pid, signal.SIGTERM)
            child.wait(timeout=55)
        raise
    finally:
        state["elapsed_seconds"] = time.time() - state["started_unix"]
        update()


if __name__ == "__main__":
    main()
