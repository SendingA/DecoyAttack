#!/usr/bin/env python3
"""Prepare or verify the project-local OFT overlay and its three source snapshots.

By default this uses the already bundled sources and wheels, without network
access. Use --fetch to restore missing inputs at their pinned revisions.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "environment/conda_envs/openvla-local"
PREFIX = ROOT / "environment/conda_envs/oft-local"
ASSETS = ROOT / "assets/oft"
LOCK = ROOT / "environment/oft"
REPORT = ROOT / "outputs/validation/oft-runtime"
SOURCES = json.loads((LOCK / "sources.json").read_text())
WHEELS = ASSETS / "wheels"
PIP = ["-B", "-m", "pip"]


def runtime_env():
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "CONDA_PREFIX", "VIRTUAL_ENV", "LD_PRELOAD",
                "PIP_PREFIX", "PIP_TARGET", "PIP_USER"):
        env.pop(key, None)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               PIP_DISABLE_PIP_VERSION_CHECK="1", CUDA_VISIBLE_DEVICES="",
               MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", TF_CPP_MIN_LOG_LEVEL="3", WANDB_MODE="disabled")
    return env


def run(*cmd, **kwargs):
    return subprocess.run(cmd, check=True, cwd=ROOT, env=runtime_env(), **kwargs)


def source_digest(folder):
    digest = hashlib.sha256()
    count = 0
    if folder.is_symlink():
        raise ValueError(f"Source snapshot must be a directory inside the project: {folder.name}")
    for path in sorted(folder.rglob("*"), key=lambda x: x.as_posix()):
        if path.is_symlink():
            raise ValueError(f"Unexpected link inside source snapshot: {path.name}")
        if path.is_dir() or path == folder / ".revision" or "__pycache__" in path.parts:
            continue
        filename = path.relative_to(folder).as_posix()
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        digest.update(f"{filename}\0{sha}\n".encode())
        count += 1
    return count, digest.hexdigest()


def check_source(folder, spec):
    if (folder / ".revision").read_text().strip() != spec["revision"]:
        raise ValueError(f"Revision mismatch for {folder.name}")
    if source_digest(folder) != (spec["files"], spec["sha256"]):
        raise ValueError(f"Source content mismatch for {folder.name}")


def fetch_source(name, spec):
    with tempfile.TemporaryDirectory(dir=ASSETS) as temporary:
        repo, snapshot = Path(temporary) / "upstream", Path(temporary) / name
        snapshot.mkdir()
        run("git", "init", "-q", repo)
        run("git", "-C", repo, "fetch", "--no-tags", "--depth=1", spec["repo"], spec["revision"])
        archive = Path(temporary) / "source.tar"
        run("git", "-C", repo, "archive", "--output", archive, spec["revision"], "--", *spec["paths"])
        run("tar", "--extract", "--file", archive, "--no-same-owner", "-C", snapshot)
        (snapshot / ".revision").write_text(spec["revision"] + "\n")
        check_source(snapshot, spec)
        snapshot.rename(ASSETS / name)


def prepare_inputs(fetch):
    if fetch:
        ASSETS.mkdir(parents=True, exist_ok=True)
    for name, spec in SOURCES.items():
        folder = ASSETS / name
        if not folder.exists():
            if not fetch:
                raise FileNotFoundError(f"Missing assets/oft/{name}. Restore the bundle or use --fetch")
            fetch_source(name, spec)
        check_source(folder, spec)
    hashes = {line.split("--hash=sha256:")[1].strip() for line in
              (LOCK / "requirements.txt").read_text().splitlines() if line.strip()}
    actual = {hashlib.sha256(p.read_bytes()).hexdigest() for p in WHEELS.glob("*.whl")}
    if not hashes <= actual and fetch:
        run(BASE / "bin/python", *PIP, "download", "--dest", WHEELS, "--only-binary=:all:",
            "--no-deps", "--require-hashes", "-r", LOCK / "requirements.txt")
        actual = {hashlib.sha256(p.read_bytes()).hexdigest() for p in WHEELS.glob("*.whl")}
    if not hashes <= actual:
        raise ValueError("Missing or incorrect wheels in assets/oft/wheels. Restore the bundle or use --fetch")


def install(prefix):
    python = prefix / "bin/python"
    if not prefix.exists():
        run(BASE / "bin/python", "-B", "-m", "venv", "--system-site-packages", "--without-pip", prefix)
    if (prefix.is_symlink() or not (prefix / "pyvenv.cfg").is_file()
            or not python.is_symlink() or python.resolve() != (BASE / "bin/python").resolve()):
        raise ValueError("OFT prefix must be a local overlay of the project's openvla-local interpreter")
    if python.readlink().is_absolute():
        link = python.with_suffix(".new")
        link.symlink_to(os.path.relpath(BASE / "bin/python", python.parent))
        link.replace(python)
    # Verify the interpreter selected the overlay before using pip to avoid
    # modifying the original OpenVLA base packages.
    interpreter = run(python, "-B", "-c", "import sys; print(sys.prefix)", text=True, capture_output=True)
    if Path(interpreter.stdout.strip()).resolve() != prefix.resolve():
        raise RuntimeError("The interpreter did not select the isolated OFT prefix")
    site = prefix / "lib/python3.10/site-packages"
    sources = ("openvla-oft", "libero", "transformers-openvla-oft/src")
    (site / "oft_local_sources.pth").write_text("".join(os.path.relpath(ASSETS / name, site) + "\n"
                                                        for name in sources))
    run(python, *PIP, "install", "--no-compile", "--no-index", "--find-links", WHEELS,
        "--only-binary=:all:", "--no-deps", "--ignore-installed", "--require-hashes",
        "-r", LOCK / "requirements.txt")


def probe(prefix):
    """Run the actual official imports in the overlay with GPU visibility disabled."""
    with tempfile.TemporaryDirectory() as temporary:
        root = ASSETS / "libero/libero/libero"
        cfg = {"benchmark_root": str(root), "bddl_files": str(root / "bddl_files"),
               "init_states": str(root / "init_files"), "assets": str(root / "assets"),
               "datasets": temporary}
        (Path(temporary) / "config.yaml").write_text(json.dumps(cfg))
        env = runtime_env()
        env.update(LIBERO_CONFIG_PATH=temporary, MPLCONFIGDIR=temporary, NUMBA_CACHE_DIR=temporary,
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        result = subprocess.run([prefix / "bin/python", "-B", __file__, "--probe"],
                                cwd=ROOT, env=env, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stdout[-1500:] + result.stderr[-3000:])
    return json.loads(result.stdout.splitlines()[-1])


def probe_child():
    import importlib.metadata
    import diffusers
    import prismatic
    import tensorflow
    import torch
    import transformers
    from experiments.robot.libero import run_libero_eval
    from libero.libero import benchmark
    from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK, PROPRIO_DIM

    if Path(sys.base_prefix).resolve() != BASE.resolve():
        raise RuntimeError("OFT base interpreter points outside the expected project environment")
    if (NUM_ACTIONS_CHUNK, ACTION_DIM, PROPRIO_DIM) != (8, 7, 8):
        raise ValueError("Incorrect OFT LIBERO action/proprioception configuration")
    origins = {}
    for module, directory in ((run_libero_eval, ASSETS / "openvla-oft"),
                              (prismatic, ASSETS / "openvla-oft"),
                              (transformers, ASSETS / "transformers-openvla-oft/src"),
                              (benchmark, ASSETS / "libero"), (diffusers, Path(sys.prefix)),
                              (tensorflow, BASE), (torch, BASE)):
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(directory.resolve()):
            raise ValueError(f"Unexpected import source for {module.__name__}")
        origins[module.__name__] = (str(path.relative_to(ROOT)) if path.is_relative_to(ROOT)
                                    else str(path))
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    if not set(suites) <= set(benchmark.get_benchmark_dict()):
        raise ValueError("Missing LIBERO suites")
    packages = {}
    for requirement in (LOCK / "requirements.txt").read_text().splitlines():
        name, version = requirement.split()[0].split("==")
        dist = importlib.metadata.distribution(name)
        if dist.version != version or not Path(dist.locate_file("")).resolve().is_relative_to(Path(sys.prefix)):
            raise ValueError(f"Missing isolated package or incorrect version: {name}")
        packages[name] = dist.version
    print(json.dumps({"status": "passed", "model_loaded": False, "suites": suites,
                      "origins": origins, "overlay_packages": packages, "python": sys.version.split()[0],
                      "torch": torch.__version__, "tensorflow": tensorflow.__version__,
                      "transformers": transformers.__version__, "sources": SOURCES}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--fetch", action="store_true", help="Recover missing pinned sources or wheels online")
    options.add_argument("--verify", action="store_true", help="Only check sources, wheels and actual imports")
    options.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.probe:
        probe_child()
        return
    if not (BASE / "bin/python").is_file():
        raise FileNotFoundError("Restore openvla-local first using tools/prepare_environment.py")
    prepare_inputs(args.fetch)
    if not args.verify:
        install(PREFIX)
    report = probe(PREFIX)
    REPORT.mkdir(parents=True, exist_ok=True)
    dest = REPORT / "imports.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(f"OFT runtime verified. Report at {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
