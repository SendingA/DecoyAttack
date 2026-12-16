"""Export the completed Docker v6 Conda environment into a NEW host prefix.

Only preparation uses Docker. Training uses the relocated host Python directly.
Original source, assets, environments and historical results are never edited.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from paths import PROJECT_ROOT, project_path, relative_path

IMAGE = "sha256:275161a8250fcea639ff47acc8f921d783d165be06dd15f10ec386cbcbc16ded"
REFERENCE = "../tex3d_runtime/docker/openvla_build_v6"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", default="../tex3d_runtime/conda_docker_exact_v1")
    parser.add_argument("--prefix", default="../conda_envs/tex3d-docker-v6")
    args = parser.parse_args()
    bundle, prefix = project_path(args.bundle), project_path(args.prefix)
    if bundle.exists() or prefix.exists():
        raise FileExistsError("Use NEW bundle and prefix; preserve previous attempts")
    docker = ["docker", "--context", "rootless"]
    inspected = json.loads(subprocess.check_output(docker + ["image", "inspect", IMAGE], text=True))[0]
    if inspected["Id"] != IMAGE:
        raise RuntimeError("Unexpected source image")
    bundle.mkdir(parents=True)
    export = bundle / "export"
    export.mkdir()
    state = dict(status="running", stage="export", started_unix=time.time(),
                 image_id=IMAGE, prefix=relative_path(prefix), bundle=relative_path(bundle),
                 reference=REFERENCE, paths_relative_to="tex3d_project_root")
    save(bundle / "preparation.json", state)
    save(bundle / "image-inspect.json", inspected)

    def run(label, command):
        state["stage"] = label
        save(bundle / "preparation.json", state)
        print(label, flush=True)
        with (bundle / (label + ".log")).open("x") as log:
            subprocess.run(command, check=True, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT)

    name = "tex3d-conda-export-" + bundle.name
    try:
        script = """set -euo pipefail
/opt/conda/bin/python -m pip install --no-cache-dir conda-pack==0.8.1
/opt/conda/envs/vla_render/bin/python -m pip list --format=json > /export/docker-pip-list.json
/opt/conda/bin/conda list -p /opt/conda/envs/vla_render --explicit > /export/conda-explicit.txt
/opt/conda/bin/conda-pack -p /opt/conda/envs/vla_render --ignore-editable-packages --ignore-missing-files --compress-level 1 --n-threads 4 -o /export/environment.tar.gz
"""
        run("export", docker + ["run", "--name", name, "--cpus", "4", "--memory", "8g",
            "--entrypoint", "/bin/bash", "--mount", f"type=bind,src={export},dst=/export",
            IMAGE, "-c", script])
        prefix.mkdir(parents=True)
        run("extract", ["tar", "-xzf", str(export / "environment.tar.gz"), "-C", str(prefix)])
        run("relocate", [str(prefix / "bin/python"), str(prefix / "bin/conda-unpack")])
        reference = project_path(REFERENCE)
        provenance = json.loads((reference / "provenance.json").read_text())
        # Copy the exact build payload, not the changing working tree.
        for directory in ("project", "vendor"):
            shutil.copytree(reference / directory, bundle / directory)
        shutil.copytree(reference / "docker", bundle / "project/reproduction/docker_openvla")
        shutil.copyfile(reference / "provenance.json", bundle / "project/docker-build-provenance.json")
        manifest = {}
        for relative, expected in provenance["context_files"].items():
            source = reference / relative
            copied = (bundle / "project/reproduction/docker_openvla" / Path(relative).relative_to("docker")
                      if relative.startswith("docker/") else bundle / relative)
            if digest(source) != expected or digest(copied) != expected:
                raise RuntimeError(f"Frozen source mismatch: {relative}")
            manifest[str(copied.relative_to(bundle))] = expected
        save(bundle / "frozen-files.json", manifest)
        # Mesa/LLVM userspace libraries previously extracted from this same image.
        shutil.copytree(project_path("../tex3d_runtime/osmesa_docker_v6"), bundle / "osmesa", symlinks=True)
        run("system-cxx", docker + ["cp", "-L", name + ":/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
                                    str(bundle / "osmesa/libstdc++.so.6")])
        # Replace ONLY editable-install locations, never dependency versions.
        run("editable-paths", [str(prefix / "bin/python"), "-m", "pip", "install", "--no-deps",
            "--no-build-isolation", "--no-index", "-e", str(bundle / "vendor/openvla"),
            "-e", str(bundle / "vendor/nvdiffrast"), "-e", str(bundle / "vendor/libero")])
        run("pip-check", [str(prefix / "bin/python"), "-m", "pip", "check"])
        actual = json.loads(subprocess.check_output([str(prefix / "bin/python"), "-m", "pip", "list", "--format=json"], text=True))
        expected = json.loads((export / "docker-pip-list.json").read_text())
        def versions(rows):
            return {r["name"].lower().replace("_", "-"): r["version"] for r in rows}
        if versions(actual) != versions(expected):
            save(bundle / "host-pip-list.json", actual)
            raise RuntimeError("Relocated package versions differ from Docker")
        save(bundle / "host-pip-list.json", actual)
        (bundle / "libero-config").mkdir()
        libero = bundle / "vendor/libero/libero"
        settings = {"benchmark_root": str(libero / "libero"), "bddl_files": str(libero / "libero/bddl_files"),
                    "init_states": str(libero / "libero/init_files"), "assets": str(libero / "libero/assets"),
                    "datasets": str(libero / "datasets")}
        # JSON is a YAML subset; paths are runtime-derived for LIBERO's loader.
        save(bundle / "libero-config/config.yaml", settings)
        state.update(status="complete", stage="ready", python=subprocess.check_output(
            [str(prefix / "bin/python"), "--version"], text=True).strip(),
            exact_package_versions=True, package_count=len(expected), frozen_file_count=len(manifest),
            osmesa_sha256={p.name: digest(p) for p in (bundle / "osmesa").iterdir() if p.is_file()},
            environment_archive_sha256=digest(export / "environment.tar.gz"),
            caveats=["Host glibc/kernel/process isolation differ from Ubuntu container",
                     "Editable installation metadata and runtime prefixes are relocated",
                     "conda-pack ignore-missing-files used because source image cleaned Conda cache; full pip versions and runtime tests are checked"])
    except BaseException as error:
        state.update(status="failed", error=repr(error))
        raise
    finally:
        state["elapsed_seconds"] = time.time() - state["started_unix"]
        save(bundle / "preparation.json", state)


if __name__ == "__main__":
    main()
