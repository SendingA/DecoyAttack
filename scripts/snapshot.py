"""Freeze curated results locally. No writes to the experiment trees."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
SKIP = set("""cache __pycache__ .git .pytest_cache episodes rollouts originals _work sessions
sampling_clean sampling_refresh training_frames monitoring figures frame_caches workers
libero-config resource_sessions logs source evaluation_source training_validation_worker
monitoring_logs code depth_envelopes depth_envelopes_v2 preflight_cpu""".split())
TYPES = {'.json', '.csv', '.sha256', '.py', '.jsonl', '.rst', '.txt', '.html',
         '.md', '.toml', '.sh', '.yaml', '.yml', '.npy', '.npz', '.png', '.jpg', '.pdf'}
# Exclude redundant 48 MiB copies of static inputs at every adaptation.
def selected(path, rel, category):
    if category == 'legacy_reports':
        return len(rel.parts) == 2 and path.suffix in {'.json', '.csv', '.md', '.html'}
    if category == 'legacy_code':
        return path.suffix in {'.py', '.json', '.md', '.rst', '.sh', '.toml', '.yaml', '.txt'}
    if path.suffix == '.mp4':
        return path.name.startswith('OpenVLA_') or path.name == 'all_states_comparison.mp4'
    if path.suffix not in TYPES:
        return False
    if category == 'supplement' and path.suffix in {'.png', '.jpg'} and len(rel.parts)>3:
        return False
    if path.name == 'seed_texture.npy' and 'inputs' not in rel.parts:
        return False
    if path.suffix == '.jsonl' and path.name not in {'training.jsonl', 'changes.jsonl'}:
        return False
    if path.name in {'parent_admission.json', 'worker_admission.json', 'memory.json',
                     'launch.json', 'validation_command.json', 'attempt_status.json'}:
        return False
    return True


def files(source, spec):
    for category, folders in spec.items():
        for folder in folders:
            base = source / folder
            if category == 'reference':
                if not base.is_file() or base.is_symlink():
                    raise FileNotFoundError(base)
                yield category, base.relative_to(source)
                continue
            if not base.is_dir():
                raise FileNotFoundError(base)
            for directory, dirs, names in os.walk(base, onerror=lambda e: (_ for _ in ()).throw(e)):
                here = Path(directory)
                depth = len(here.relative_to(base).parts)
                dirs[:] = sorted(d for d in dirs if d not in SKIP and not d.startswith('.')
                                 and not (here / d).is_symlink()
                                 and not (category == 'legacy_reports' and depth >= 1))
                for name in sorted(names):
                    path = here / name
                    if (not name.startswith('.') and selected(path, path.relative_to(base), category)
                            and path.is_file() and not path.is_symlink()):
                        yield (category, path.relative_to(source))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def snapshot(source, target, spec, extend=False):
    # The workspace may keep updating progress files. Preserve the first copy.
    frozen = {}
    if extend:
        with (target.parent / 'manifest.csv').open(newline='') as stream:
            for row in csv.DictReader(stream):
                frozen[Path(row['path'])] = row

    def freeze(entry):
        category, rel = entry
        src = source / rel
        dst = target / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel in frozen:
            checksum = frozen[rel]['sha256']
            if digest(dst) != checksum:
                raise ValueError(f'Previously archived content changed: {rel}')
        elif dst.exists():
            checksum = digest(src)
            if digest(dst) != checksum:
                raise ValueError(f'Refusing to overwrite changed file: {rel}')
        else:
            h = hashlib.sha256()
            with src.open('rb') as reader, NamedTemporaryFile(dir=dst.parent, delete=False) as writer:
                for block in iter(lambda: reader.read(2**20), b''):
                    h.update(block)
                    writer.write(block)
            checksum = h.hexdigest()
            Path(writer.name).replace(dst)
        return category, str(rel), dst.stat().st_size, checksum

    with ThreadPoolExecutor(8) as pool:
        rows = sorted(pool.map(freeze, files(source, spec)))
    if not set(frozen).issubset(Path(r[1]) for r in rows):
        raise ValueError('Extension would drop historical records')
    if not rows or len({r[1] for r in rows}) != len(rows):
        raise ValueError('Empty or overlapping selections')
    tmp = target.parent / 'manifest.csv.tmp'
    with tmp.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('category', 'path', 'bytes', 'sha256'))
        writer.writerows(rows)
    tmp.replace(target.parent / 'manifest.csv')
    print(f'{len(rows)} files, {sum(r[2] for r in rows):,} bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Parent of the original experiment directories')
    parser.add_argument('--target', type=Path, default=ROOT / 'data/raw')
    parser.add_argument('--extend', action='store_true', help='Keep and re-verify existing snapshots, add new paths')
    args = parser.parse_args()
    snapshot(args.source.resolve(), args.target.resolve(),
             json.loads((ROOT / 'configs/snapshot.json').read_text()), args.extend)
