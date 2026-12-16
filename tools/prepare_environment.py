#!/usr/bin/env python3
"""Restore the exact offline Docker Conda export into a NEW project-local prefix.

No download, pip install, solver, or GPU job is used. For a project moved to a new
machine, restore to a fresh prefix from the retained original archive; do not
reuse an already relocated binary environment at a different filesystem path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "assets/conda_docker_exact_v1"
DEFAULT_PREFIX = ROOT / "environment/conda_envs/tex3d-docker-v6"


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def capture_editables(source_root: Path) -> None:
    source = source_root / "conda_envs/tex3d-docker-v6/lib/python3.10/site-packages"
    target = ROOT / "environment/editable_metadata"
    target.mkdir(parents=True, exist_ok=True)
    selected = [source / name for name in ("easy-install.pth", "libero.egg-link", "nvdiffrast.egg-link")]
    selected += list(source.glob("*openvla*"))
    selected = [path for path in selected if path.name != "__pycache__"]
    for path in selected:
        copied = target / path.name
        if path.is_dir():
            shutil.copytree(path, copied, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy2(path, copied)
    save(ROOT / "environment/editable_metadata.json", {
        "purpose": "Original package metadata only; restored paths are rewritten inside the new prefix",
        "original_vendor_prefix": str(source_root / "tex3d_runtime/conda_docker_exact_v1/vendor"),
        "files_sha256": {str(p.relative_to(target)): digest(p) for p in target.rglob("*") if p.is_file()},
    })


def clean_environment(prefix: Path) -> dict:
    env = dict(os.environ)
    for name in ("PYTHONHOME", "PYTHONPATH", "LD_PRELOAD", "LD_LIBRARY_PATH", "CONDA_PREFIX"):
        env.pop(name, None)
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", PIP_NO_INDEX="1", WANDB_MODE="disabled",
               CONDA_PREFIX=str(prefix), PATH=f"{prefix}/bin:/usr/bin:/bin",
               PYTHONNOUSERSITE="1", PYTHONPYCACHEPREFIX=str(ROOT / "cache/pycache"),
               PIP_CACHE_DIR=str(ROOT / "cache/pip"))
    return env


def configure(prefix: Path) -> None:
    metadata = ROOT / "environment/editable_metadata"
    manifest = json.loads((ROOT / "environment/editable_metadata.json").read_text())
    for relative, expected in manifest["files_sha256"].items():
        if digest(metadata / relative) != expected:
            raise RuntimeError(f"Editable metadata snapshot changed: {relative}")
    site = prefix / "lib/python3.10/site-packages"
    old, new = manifest["original_vendor_prefix"], str(BUNDLE / "vendor")
    for source in metadata.rglob("*"):
        target = site / source.relative_to(metadata)
        if source.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            # Only the three existing editable-install path records are relocated.
            data = source.read_bytes().replace(old.encode(), new.encode())
            target.write_bytes(data)
            shutil.copymode(source, target)
    # LIBERO paths are generated afresh inside each run by the launchers.


def verify(prefix: Path) -> dict:
    env = clean_environment(prefix)
    expected = json.loads((BUNDLE / "export/docker-pip-list.json").read_text())
    code = "import importlib.metadata as m,json; print(json.dumps({r['name']:m.version(r['name']) for r in json.loads(input())}))"
    actual = json.loads(subprocess.check_output([str(prefix / "bin/python"), "-B", "-c", code],
                                               input=json.dumps(expected), text=True, env=env))
    compare = "from packaging.version import Version; import json; a,e=json.loads(input()); print(json.dumps({r['name']:[r['version'],a[r['name']]] for r in e if Version(a[r['name']])!=Version(r['version'])}))"
    mismatches = json.loads(subprocess.check_output([str(prefix / "bin/python"), "-B", "-c", compare],
                                                   input=json.dumps([actual, expected]), text=True, env=env))
    if mismatches:
        raise RuntimeError(f"Package versions differ from exact Docker export: {mismatches}")
    checked = subprocess.run([str(prefix / "bin/python"), "-B", "-m", "pip", "check"], env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if checked.returncode:
        raise RuntimeError(checked.stdout)
    frozen = json.loads((BUNDLE / "frozen-files.json").read_text())
    for relative, expected_hash in frozen.items():
        if digest(BUNDLE / relative) != expected_hash:
            raise RuntimeError(f"Frozen Docker source changed: {relative}")
    # The default prefix may be an explicitly linked existing environment.
    # A relocation always creates a private prefix and updates only its editable metadata.
    shared = not prefix.is_relative_to(ROOT)
    return {"status": "complete", "prefix": os.path.relpath(prefix, ROOT),
            "python": subprocess.check_output([str(prefix / "bin/python"), "--version"], text=True, env=env).strip(),
            "package_count": len(expected), "package_versions": actual, "exact_package_versions": True,
            "pip_check": checked.stdout.strip(), "frozen_files_verified": len(frozen),
            "external_prefix": shared, "gpu_validation_run": False,
            "restore_source": "assets/conda_docker_exact_v1/export/environment.tar.gz"}


def restore(prefix: Path) -> dict:
    if not prefix.is_relative_to(ROOT):
        raise ValueError("New environment prefix must remain inside VLADecoy")
    if prefix.exists():
        raise FileExistsError("Use a NEW prefix for archive relocation; existing environments are never overwritten")
    archive = BUNDLE / "export/environment.tar.gz"
    expected = json.loads((BUNDLE / "preparation.json").read_text())["environment_archive_sha256"]
    if digest(archive) != expected:
        raise RuntimeError("Original exact Conda archive checksum mismatch")
    prefix.mkdir(parents=True)
    env = clean_environment(prefix)
    subprocess.run(["tar", "-xzf", str(archive), "-C", str(prefix)], check=True, env=env)
    subprocess.run([str(prefix / "bin/python"), str(prefix / "bin/conda-unpack")], check=True, env=env)
    configure(prefix)
    return verify(prefix)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, default=DEFAULT_PREFIX)
    parser.add_argument("--capture-editables", type=Path, metavar="SOURCE_ROOT")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.capture_editables:
        capture_editables(args.capture_editables.resolve())
        return
    prefix = (ROOT / args.prefix).resolve()
    started = time.time()
    report = verify(prefix) if args.verify else restore(prefix)
    report.update(elapsed_seconds=time.time() - started, finished_unix=time.time())
    save(ROOT / "outputs/engine/environment_validation.json", report)
    print(json.dumps({k: report[k] for k in ("status", "prefix", "python", "package_count", "elapsed_seconds")}))


if __name__ == "__main__":
    main()
