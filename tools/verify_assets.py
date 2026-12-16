"""Verify the offline checkpoint, toolkit and Conda export bytes without allocating a GPU."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify_file(item):
    path, expected = item
    if path.is_symlink():
        raise ValueError(f"Unexpected linked file: {path}")
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch: {path}")
    return size


def verify_tree(root, files, links=None, workers=4):
    if root.is_symlink():
        raise ValueError(f"Expected a local directory: {root}")
    links = links or {}
    entries = set()
    unresolved = []
    for folder, dirs, names in os.walk(root):
        for name in dirs + names:
            path = Path(folder) / name
            relative = str(path.relative_to(root))
            if path.is_symlink():
                if os.readlink(path) != links.get(relative) or not path.resolve().is_relative_to(root.resolve()):
                    raise ValueError(f"Unexpected link: {path}")
                if not path.exists():
                    unresolved.append(relative)
                entries.add(relative)
            elif name in names:
                entries.add(relative)
    if entries != set(files) | set(links):
        raise ValueError(f"File inventory differs: {root}")
    with ThreadPoolExecutor(workers) as pool:
        size = sum(pool.map(verify_file, ((root / name, expected) for name, expected in files.items())))
    return {"files": len(files), "bytes": size, "links": len(links), "unresolved": sorted(unresolved)}


def verify_asset(name, path):
    if name == "environment.tar.gz":
        preparation = ROOT / "assets/conda_docker_exact_v1/preparation.json"
        expected = json.loads(preparation.read_text())["environment_archive_sha256"]
        return {"bytes": verify_file((path, expected)), "files": 1, "sha256": expected}
    if name == "cuda121":
        toolkit = json.loads((ROOT / "environment/cuda121_sha256.json").read_text())
        return verify_tree(path, toolkit["files"], toolkit["symlinks"], workers=12)
    models = json.loads((ROOT / "environment/model_sha256.json").read_text())
    return verify_tree(path, models[name], workers=2)


def locations():
    for name in json.loads((ROOT / "environment/model_sha256.json").read_text()):
        yield name, ROOT / "assets/models" / name
    yield "cuda121", ROOT / "assets/cuda121"
    yield "environment.tar.gz", ROOT / "assets/conda_docker_exact_v1/export/environment.tar.gz"


if __name__ == "__main__":
    results = {name: verify_asset(name, path) for name, path in locations()}
    print(json.dumps({"passed": True, "assets": results}, indent=2))
