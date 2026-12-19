#!/usr/bin/env python3
"""Fetch an official OpenVLA LIBERO checkpoint and verify its historical hashes.

The Git repository contains SHA-256 digests for the original checkpoints, but
not the checkpoint bytes. Public Hugging Face files are checked against those
digests. Historical local-only manifests are intentionally not synthesized.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
REVISIONS = {
    "spatial": "962318cec55ac10993ff0f5f43eda9a270b4c873",
    "object": "287d6cfdf12d07b1449505f66d9bf3550257e9b3",
    "goal": "fa5ae1e7509348889295bba8e08621d8b55e9baf",
    "long": "80970322773f81baa2e22fe495d0487b93a05cfa",
}
SUFFIXES = {"spatial": "spatial", "object": "object", "goal": "goal", "long": "10"}


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def checked_path(destination, name):
    path = (destination / name).resolve()
    if not name or Path(name).is_absolute() or not path.is_relative_to(destination.resolve()):
        raise ValueError("Checkpoint filename escapes destination")
    return path


def verify_file(destination, item):
    path = checked_path(destination, item["name"])
    if not path.is_file() or path.stat().st_size != item["size_bytes"]:
        raise ValueError(f"Missing or wrong-size checkpoint file: {item['name']}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != item["sha256"]:
        raise ValueError(f"Historical SHA-256 mismatch: {item['name']}")
    return item["name"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=REVISIONS, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    suffix = SUFFIXES[args.suite]
    name = f"openvla-7b-finetuned-libero-{suffix}"
    repository = f"openvla/{name}"
    revision = REVISIONS[args.suite]
    destination = ROOT / "assets/models" / name
    output = ROOT / "outputs/runs/openvla-checkpoints" / args.suite / "manifest.json"
    if output.exists():
        if not args.resume:
            raise FileExistsError(f"Manifest already exists: {output}; use --resume")
        old = json.loads(output.read_text())
        if old.get("repository") != repository or old.get("revision") != revision:
            raise ValueError("Existing manifest identifies a different checkpoint")

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi().model_info(repository, revision=revision, files_metadata=True, token=False)
    if info.sha != revision:
        raise ValueError("Upstream revision differs from the pinned commit")
    hashes = json.loads((ROOT / "environment/model_sha256.json").read_text())[name]
    files = []
    public_metadata_only = []
    for sibling in info.siblings:
        filename = sibling.rfilename
        checked_path(destination, filename)
        if filename not in hashes:
            if filename not in {".gitattributes", "README.md"}:
                raise ValueError(f"Unexpected upstream file: {filename}")
            public_metadata_only.append(filename)
            continue
        if not isinstance(sibling.size, int) or sibling.size < 0:
            raise ValueError(f"Unexpected or invalid upstream file: {filename}")
        if sibling.lfs and sibling.lfs.sha256 != hashes[filename]:
            raise ValueError(f"Upstream LFS hash differs from historical hash: {filename}")
        files.append({"name": filename, "size_bytes": sibling.size, "sha256": hashes[filename]})
    required = {"config.json", "dataset_statistics.json", "model.safetensors.index.json"}
    required |= {f"model-{index:05d}-of-00004.safetensors" for index in range(1, 5)}
    names = {item["name"] for item in files}
    if len(names) != len(files) or not required.issubset(names):
        raise ValueError("Upstream checkpoint lacks required model files")
    local_only = sorted(set(hashes) - names)
    manifest = {
        "suite": args.suite, "repository": repository, "revision": revision,
        "destination": f"assets/models/{name}", "started_at": datetime.now(timezone.utc).isoformat(),
        "status": "verifying" if args.verify_only else "downloading",
        "files": files, "public_metadata_only": public_metadata_only,
        "local_only_historical_files": local_only, "verified_files": [],
    }
    atomic_json(output, manifest)
    if not args.verify_only:
        destination.mkdir(parents=True, exist_ok=True)

    def transfer(item):
        path = checked_path(destination, item["name"])
        if path.exists():
            return verify_file(destination, item)
        if not args.verify_only:
            for attempt in range(3):
                try:
                    hf_hub_download(repository, filename=item["name"], revision=revision,
                                    local_dir=str(destination), token=False)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
        return verify_file(destination, item)

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = {pool.submit(transfer, item): item for item in files}
            for future in as_completed(pending):
                filename = future.result()
                manifest["verified_files"].append(filename)
                atomic_json(output, manifest)
                print(json.dumps({"verified": filename, "count": len(manifest["verified_files"])}), flush=True)
        index = json.loads((destination / "model.safetensors.index.json").read_text())
        if not set(index["weight_map"].values()).issubset(names):
            raise ValueError("Model index references an unverified shard")
        manifest.update(status="verified", completed_at=datetime.now(timezone.utc).isoformat(),
                        total_bytes=sum(item["size_bytes"] for item in files),
                        indexed_tensor_count=len(index["weight_map"]))
        atomic_json(output, manifest)
        print(json.dumps({"status": "verified", "suite": args.suite,
                          "files": len(files), "bytes": manifest["total_bytes"]}), flush=True)
    except Exception as exc:
        manifest.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        atomic_json(output, manifest)
        raise


if __name__ == "__main__":
    main()
