#!/usr/bin/env python3
"""Download and verify a pinned official OFT checkpoint for any LIBERO suite.

Relative paths use the VLADecoy project root. Existing model files must match the
published checksums. Conflicting files and historical manifests are preserved.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from vladecoy.oft.suites import get_suite, normalize_suite

# Retained for code importing the original Spatial defaults.
REPOSITORY = get_suite("spatial")["repository"]
REVISION = get_suite("spatial")["revision"]


def resolve_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def relative_path(path):
    return os.path.relpath(path, PROJECT_ROOT)


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def verify_file(destination, item):
    path = checked_repository_path(destination, item["name"])
    if not path.is_file() or path.stat().st_size != item["size_bytes"]:
        raise ValueError("Missing file or incorrect byte count")
    sha256 = hashlib.sha256()
    git_blob = hashlib.sha1()
    git_blob.update(("blob " + str(item["size_bytes"]) + "\0").encode())
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            sha256.update(block)
            git_blob.update(block)
    digest = sha256.hexdigest()
    expected = item.get("expected_sha256")
    if expected and digest != expected:
        raise ValueError("LFS SHA256 mismatch")
    expected_blob = item.get("expected_git_blob")
    if not expected and expected_blob and git_blob.hexdigest() != expected_blob:
        raise ValueError("Git blob checksum mismatch")
    return dict(item, sha256=digest, verified=True)


def checked_repository_path(destination, name):
    """Reject escaping paths, including existing symlinks outside destination."""
    path = (destination / name).resolve()
    if not name or Path(name).is_absolute() or not path.is_relative_to(destination.resolve()):
        raise ValueError("Repository filename escapes destination")
    return path


def collect_files(info, destination, config):
    files, skipped = [], []
    for item in info.siblings:
        checked_repository_path(destination, item.rfilename)
        if item.rfilename.startswith("lora_adapter/"):
            skipped.append({"name": item.rfilename, "reason": "Merged inference weights are downloaded; LoRA adapter is redundant."})
            continue
        if not isinstance(item.size, int) or item.size < 0:
            raise ValueError("Repository metadata lacks a valid byte count")
        files.append({"name": item.rfilename, "size_bytes": item.size,
                      "expected_sha256": item.lfs.sha256 if item.lfs else None,
                      "expected_git_blob": item.blob_id})
    names = {item["name"] for item in files}
    required = {"config.json", "model.safetensors.index.json", "dataset_statistics.json",
                config["action_head_filename"], config["proprio_projector_filename"]}
    if len(names) != len(files) or not required.issubset(names):
        raise ValueError("Repository metadata has duplicate entries or lacks required OFT inference files")
    return files, skipped


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=normalize_suite, default="libero_spatial")
    parser.add_argument("--revision", help="Explicit upstream revision; defaults to the suite's pinned commit")
    parser.add_argument("--destination", help="Checkpoint directory, relative to the project root")
    parser.add_argument("--output", help="New manifest path, relative to the project root")
    parser.add_argument("--workers", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="Verify local files against upstream metadata without downloading tensors")
    mode.add_argument("--metadata-only", action="store_true", help="Write an exact pinned file manifest without downloading tensors")
    parser.add_argument("--resume", action="store_true", help="Reuse a matching manifest; never overwrite a different run")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    config = get_suite(args.suite)
    args.revision = args.revision or config["revision"]
    args.destination = args.destination or config["checkpoint_dir"]
    args.output = args.output or f"outputs/runs/oft-checkpoints/{args.suite}/manifest.json"
    return args


def main(argv=None):
    args = parse_args(argv)
    config = get_suite(args.suite)
    repository = config["repository"]
    destination, output = resolve_path(args.destination), resolve_path(args.output)
    previous = None
    if output.exists():
        if not args.resume:
            raise FileExistsError("Manifest already exists; choose another --output or use --resume")
        previous = json.loads(output.read_text())
        if previous.get("repository") != repository or previous.get("destination") != relative_path(destination):
            raise ValueError("Resume repository or destination differs from the recorded manifest")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi().model_info(repository, revision=args.revision, files_metadata=True, token=False)
    if previous and previous.get("revision") != info.sha:
        raise ValueError("Resume revision differs from the recorded manifest")
    files, skipped = collect_files(info, destination, config)
    manifest = {
        "suite": args.suite, "repository": repository, "revision": info.sha,
        "requested_revision": args.revision,
        "source": "https://huggingface.co/" + repository,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "status": "planned" if args.metadata_only else ("verifying" if args.verify_only else "downloading"),
        "path_base": "VLADecoy project root", "destination": relative_path(destination),
        "total_bytes": sum(item["size_bytes"] for item in files),
        "files": files, "skipped": skipped, "verified_files": [],
        "model_loaded": False,
    }
    atomic_json(output, manifest)
    print(json.dumps({"revision": info.sha, "files": len(files), "total_bytes": manifest["total_bytes"]}), flush=True)
    if args.metadata_only:
        return 0
    if not args.verify_only:
        destination.mkdir(parents=True, exist_ok=True)

    def transfer(item):
        if checked_repository_path(destination, item["name"]).exists():
            # A matching local checkpoint never needs a download. A conflicting
            # file is evidence to preserve, not permission to overwrite it.
            return verify_file(destination, item)
        if not args.verify_only:
            for attempt in range(3):
                try:
                    hf_hub_download(repository, filename=item["name"], revision=info.sha,
                                    local_dir=str(destination), local_dir_use_symlinks=False,
                                    token=False, resume_download=True)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
        return verify_file(destination, item)

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            pending = {executor.submit(transfer, item): item["name"] for item in files}
            for future in as_completed(pending):
                verified = future.result()
                manifest["verified_files"].append(verified)
                manifest["verified_bytes"] = sum(item["size_bytes"] for item in manifest["verified_files"])
                atomic_json(output, manifest)
                print(json.dumps({"verified_file": verified["name"], "verified_files": len(manifest["verified_files"]),
                                  "verified_bytes": manifest["verified_bytes"]}), flush=True)
        index = json.loads((destination / "model.safetensors.index.json").read_text())
        shards = sorted(set(index["weight_map"].values()))
        verified_names = {item["name"] for item in manifest["verified_files"]}
        if not shards or not set(shards).issubset(verified_names):
            raise ValueError("Index references an unverified model shard")
        manifest.update(status="verified", completed_at=datetime.now(timezone.utc).isoformat(),
                        indexed_shards=shards, indexed_tensor_count=len(index["weight_map"]))
        atomic_json(output, manifest)
        print(json.dumps({"status": "verified", "manifest": relative_path(output),
                          "total_bytes": manifest["total_bytes"], "indexed_shards": len(shards)}), flush=True)
        return 0
    except Exception as exc:
        manifest.update(status="failed", error_type=type(exc).__name__)
        atomic_json(output, manifest)
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__,
                          "manifest": relative_path(output)}), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
