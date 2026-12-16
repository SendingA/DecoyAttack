"""Verify every archived byte or the full OpenVLA and LIBERO inputs."""
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data/raw'
PROOFS = Path('tex3d_runtime/runs/original_scene_four_suites_20261108_01/inputs')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_one(item):
    path, expected, size = item
    if size is not None and path.stat().st_size != size:
        raise ValueError(f'Unexpected file size: {path}')
    if sha256(path) != expected:
        raise ValueError(f'SHA-256 mismatch: {path}')
    return path.stat().st_size


def verify_archive(data=ROOT / 'data'):
    with (data / 'manifest.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    paths = [Path(r['path']) for r in rows]
    if not rows or len(set(paths)) != len(rows) or any(
            p.is_absolute() or '..' in p.parts for p in paths):
        raise ValueError('Invalid or duplicate archive path')
    checks = [(data / 'raw' / p, r['sha256'], int(r['bytes'])) for p, r in zip(paths, rows)]
    with ThreadPoolExecutor(6) as pool:
        total = sum(pool.map(verify_one, checks))
    return {'verified': len(rows), 'bytes': total, 'manifest_sha256': sha256(data / 'manifest.csv'),
            'categories': dict(Counter(r['category'] for r in rows))}


def verify_assets(root=ROOT, raw=RAW):
    proofs = raw / PROOFS
    manifest = json.loads((proofs / 'benchmark_assets.json').read_text())
    checks = []
    for entry, expected in manifest['files'].items():
        if entry.startswith('../DecoyAttack/assets/'):
            file = root / 'assets' / entry.removeprefix('../DecoyAttack/assets/')
        elif entry.startswith('openvla/'):
            file = root / 'vendor/tex3d' / entry
        else:
            raise ValueError(f'Unknown LIBERO source: {entry}')
        checks.append((file, expected, None))
    if len(checks) != 84 or manifest['task_count'] != 40:
        raise ValueError('Missing LIBERO evidence')
    revisions = {}
    for suite in ('spatial', 'object', 'goal', '10'):
        proof = json.loads((proofs / f'libero_{suite}_checkpoint_proof.json').read_text())
        folder = root / 'assets/models' / f'openvla-7b-finetuned-libero-{suite}'
        if proof['suite'] != f'libero_{suite}' or proof['repo_id'] != f'openvla/{folder.name}':
            raise ValueError(f'Wrong checkpoint for {suite}')
        revisions[suite] = proof['revision']
        checks.append((folder / 'download_manifest.json', proof['download_manifest_sha256'], None))
        if sum(k.endswith('.safetensors') for k in proof['files']) != 4:
            raise ValueError(f'Incomplete checkpoint for {suite}')
        for name, item in proof['files'].items():
            checks.append((folder / name, item['sha256'], item['bytes']))
    with ThreadPoolExecutor(3) as pool:
        total = sum(pool.map(verify_one, checks))
    return {'revisions': revisions, 'task_count': 40, 'verified': len(checks),
            'bytes': total, 'weight_shards': 16, 'benchmark_files': 84}
