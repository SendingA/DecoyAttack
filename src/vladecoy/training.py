"""Link historical evaluation hashes to native arrays, seeds and training logs."""
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path

from .integrity import sha256
from .recipes import BASELINES, PANEL, RAW_SEEDS, SEEDS, seed_name, training_path
from .universal import SUITES


def array_hashes(path: Path) -> dict:
    """Hash saved native uint8 atlases, without importing NumPy or loading pickle."""
    with path.open('rb') as f:
        if f.read(8) != b'\x93NUMPY\x01\x00':
            raise ValueError(f'Expected NPY v1: {path}')
        header = ast.literal_eval(f.read(int.from_bytes(f.read(2), 'little')).decode('ascii').strip())
        if header != dict(descr='|u1', fortran_order=False, shape=(4096, 4096, 3)):
            raise ValueError(f'Wrong atlas layout: {path}')
        if path.stat().st_size - f.tell() != 4096**2 * 3:
            raise ValueError(f'Wrong atlas size: {path}')
        # Historical adaptation and native evaluation use different hash encodings.
        seed = hashlib.sha256(b'uint8(4096, 4096, 3)')
        native = hashlib.sha256(b'|u1:(4096, 4096, 3):')
        for block in iter(lambda: f.read(2**20), b''):
            seed.update(block)
            native.update(block)
    return {'seed_sha256': seed.hexdigest(), 'texture_sha256': native.hexdigest()}


def check_log(path: Path, expected: int):
    count = 0
    with path.open() as stream:
        for count, line in enumerate(stream, 1):
            step = json.loads(line)
            if (step['update'] != count or not math.isfinite(step['loss'])
                    or not math.isfinite(step['gradient_norm'])):
                raise ValueError(f'Invalid optimization step {count} at {path}')
            if any(f['state_id'] not in range(10) for f in step.get('frames', [])):
                raise ValueError(f'Unexpected training state at {path}')
    if count != expected:
        raise ValueError(f'Expected {expected} updates, found {count} at {path}')


def check_stage(raw, folder, suite, task, condition, seeds):
    stage = raw / folder
    result = json.loads((stage / 'summary.json').read_bytes())
    manifest = json.loads((stage / 'texture_manifest.json').read_bytes())
    cfg = result['config']
    updates = 5000 if condition == 'seed' else 1000 if condition.endswith('_1000') else 100
    if not (result['status'] == 'complete' and result['total_episodes'] == 0
            and manifest['completed_updates'] == cfg['attack_iters'] == result['completed_updates'] == updates
            and cfg['model_family'] == 'openvla' and cfg['task_suite_name'] == SUITES[suite]
            and cfg['task_id'] == task and cfg['num_train_init_states'] == 10
            and cfg['decoy_refresh_every'] == (50 if condition.endswith('refresh') else 0)):
        raise ValueError(f'Inconsistent training config: {folder}')
    check_log(stage / 'training.jsonl', updates)
    if condition != 'seed':
        actual_seed = manifest['seed_metadata']['seed_sha256']
        if actual_seed != seeds[seed_name(suite, condition)]['seed_sha256']:
            raise ValueError(f'Wrong seed: {folder}')
        sampling = json.loads((stage / 'adaptive_sampling.json').read_bytes())
        if ([e['update'] for e in sampling['refreshes']] != ([50] if condition.endswith('refresh') else [])
                or sampling['requested_training_state_ids'] != list(range(10))):
            raise ValueError(f'Wrong sampling or refresh: {folder}')
    atlas = stage / 'final_texture.npy'
    hashes = array_hashes(atlas)
    if manifest['texture_sha256'] != hashes['texture_sha256'] or result['texture_sha256'] != hashes['texture_sha256']:
        raise ValueError(f'Native texture mismatch: {folder}')
    return {'suite': suite, 'task_id': task, 'condition': condition, 'updates': updates,
            'seed': seed_name(suite, condition) if condition != 'seed' else 't0',
            'path': str(folder / 'final_texture.npy'), 'texture_sha256': hashes['texture_sha256']}


def audit(raw: Path):
    seeds = {s: array_hashes(raw / path) for s, path in SEEDS.items()}
    jobs = [(path, s, 0, 'seed') for s, path in RAW_SEEDS.items()]
    for s, conditions in PANEL.items():
        for arm in conditions:
            if arm in BASELINES or arm == 'seed_only' or arm.startswith('universal'):
                continue
            jobs.extend((training_path(s, t, arm), s, t, arm) for t in range(10))
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(lambda args: check_stage(raw, *args, seeds), jobs))
    for suite in ('goal', 'long'):
        path = raw / SEEDS[suite]
        proof = json.loads(path.with_name('proof.json').read_bytes())
        if (proof['passed'] is not True or proof['changed_channels'] != int(suite == 'goal')
                or proof['budget_uint8'] != 241 or proof['optimizer_updates_added'] != 0
                or proof['derived_native_sha256'] != seeds[suite]['texture_sha256']
                or proof['raw_seed_file_sha256'] != sha256(raw / RAW_SEEDS[suite] / 'final_texture.npy')
                or proof['derived_seed_file_sha256'] != sha256(path)):
            raise ValueError(f'Invalid canonical seed for {suite}')
    if len(rows) != 133 or sum(r['updates'] for r in rows) != 37000:
        raise ValueError('Incomplete native training history')
    rows.insert(0, legacy_spatial(raw, seeds['spatial']))
    return rows, seeds


def legacy_spatial(raw, hashes):
    runs = raw / 'tex3d_runtime/runs'
    audit = json.loads((runs / 'added_decoy_transfer_20261018_01/inputs/source_audit.json').read_bytes())
    source = raw / audit['source_png'].removeprefix('../')
    folder = runs / 'conda_docker_exact_task0_5000_v2/formal/attack_composite/attack_artifacts'
    (log,) = folder.glob('*/Ep0_gradient_log.txt')
    progress = json.loads(log.with_name('training_progress.json').read_bytes())
    lines = log.read_text().splitlines()[1:]
    if (progress['status'] != 'complete' or progress['completed_iters'] != 5000
            or len(lines) != 5000 or sha256(source) != audit['source_native_png_sha256']
            or audit['native_layout_verification']['native_array_sha256'] != hashes['seed_sha256']):
        raise ValueError('Legacy Spatial seed provenance differs')
    for index, line in enumerate(lines):
        number, *values = line.split('|')
        if int(number) != index or len(values) != 5 or not all(math.isfinite(float(x)) for x in values):
            raise ValueError(f'Invalid Spatial legacy update at {index}')
    return {'suite': 'spatial', 'task_id': 0, 'condition': 'seed', 'updates': 5000,
            'seed': 'legacy_original_bowl', 'path': str(SEEDS['spatial']),
            'texture_sha256': hashes['texture_sha256']}
