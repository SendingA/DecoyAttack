"""Collect and audit the five native artifacts for each distinct accepted episode."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from .integrity import ROOT
from .results import read_table, write_table
from .taskwise import HASHES

FILES = ('result.json', 'first_native.png', 'trajectory.npz', 'positions.json', 'rollout.mp4')
TARGET = ROOT / 'data/rollouts'
INDEX = ROOT / 'data/rollouts.csv'


def episodes():
    groups = defaultdict(list)
    for row in read_table(ROOT / 'outputs/results/episodes.csv'):
        groups[row['summary_path'], int(row['state_id'])].append(row)
    if len(groups) != 13750:
        raise ValueError('Unexpected number of distinct episodes')
    for (summary, state_id), rows in groups.items():
        row = rows[0]
        path = Path(row['suite']) / f"task_{int(row['task_id']):02d}" / row['condition'] / f'state_{state_id:02d}'
        yield path, Path(summary).parent / 'episodes' / path.name, row, [r['condition'] for r in rows]


def check_artifact(name, data, row):
    if name == 'result.json':
        ep = json.loads(data)
        if (ep['complete'] is not True or type(ep['success']) is not bool
                or ep['success'] != bool(int(row['success'])) or ep['policy_steps'] != int(row['policy_steps'])
                or ep['state_id'] != int(row['state_id']) or any(ep[k] != row[k] for k in HASHES)):
            raise ValueError(f"Episode metadata mismatch at {row['summary_path']}/{row['state_id']}")
    elif name == 'first_native.png':
        if data[:8] != b'\x89PNG\r\n\x1a\n':
            raise ValueError('Invalid initial image header')
    elif name == 'rollout.mp4':
        if data[4:8] != b'ftyp':
            raise ValueError('Invalid rollout container')
    elif name == 'trajectory.npz':
        with ZipFile(BytesIO(data)) as trajectory:
            if not trajectory.namelist() or trajectory.testzip() is not None:
                raise ValueError('Damaged trajectory')
    elif name == 'positions.json':
        if not json.loads(data):
            raise ValueError('Missing positions')


def process(source=None):
    """Import from the workspace once, or audit the independent local copies."""
    expected = {}
    if source is None:
        records = read_table(INDEX)
        expected = {r['path']: r for r in records}
        if len(expected) != len(records) or len(expected) != 13750:
            raise ValueError('Bad rollout manifest')

    def one(item):
        relative, origin, row, aliases = item
        dst = TARGET / relative
        if source is not None:
            dst.mkdir(parents=True, exist_ok=True)
        record = dict(path=str(relative), source=str(origin), conditions=','.join(aliases))
        size = 0
        for name in FILES:
            target = dst / name
            file = source / origin / name if source is not None else target
            data = file.read_bytes()
            check_artifact(name, data, row)
            checksum = sha256(data).hexdigest()
            if source is not None:
                if target.exists():
                    if sha256(target.read_bytes()).hexdigest() != checksum:
                        raise ValueError(f'Refusing to overwrite changed file: {target}')
                else:
                    temp = target.with_suffix(target.suffix + '.tmp')
                    temp.write_bytes(data)
                    temp.replace(target)
            record[name] = checksum
            size += len(data)
        record['bytes'] = str(size)
        if expected and expected.get(str(relative)) != record:
            raise ValueError(f'Rollout hash or path mismatch: {relative}')
        return record

    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(one, episodes()))
    if source is not None:
        temp = INDEX.with_suffix('.tmp')
        write_table(temp, rows)
        temp.replace(INDEX)
    return dict(episodes=len(rows), files=len(rows) * len(FILES),
                bytes=sum(int(row['bytes']) for row in rows),
                index_sha256=sha256(INDEX.read_bytes()).hexdigest())
