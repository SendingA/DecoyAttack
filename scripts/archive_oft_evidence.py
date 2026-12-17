#!/usr/bin/env python3
"""Import the two published local OFT runs once, or audit and rebuild their report offline."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/oft'
OUTPUT = ROOT / 'outputs/oft/history'
CLEAN = 'oft_clean_eval_20261216'
SMOKE = 'oft_fixed_texture_20261216_01'
SUITES = {'spatial': 'libero_spatial', 'object': 'libero_object', 'goal': 'libero_goal', 'long': 'libero_10'}
PAIRED = ('clean_decoy', 'fixed_texture')


def workers():
    for i in range(4):
        yield Path(CLEAN) / f'worker_{i}', 'libero_spatial', ('original_clean',)
    for alias, suite in SUITES.items():
        yield Path(SMOKE) / 'clean' / alias, suite, ('original_clean',)
        yield Path(SMOKE) / 'paired' / alias, suite, PAIRED


def checked_file(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Expected a local evidence path, got {relative}')
    file = root / relative
    if file.resolve() != root.resolve() / relative or not file.is_file():
        raise ValueError(f'Expected an independent regular file at {file}')
    return file


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def table(rows):
    text = io.StringIO(newline='')
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode()


def evidence_paths(source):
    # Import only the recorded artifacts. Never traverse checkpoint or Python symlinks.
    for work, _, conditions in workers():
        for name in ('manifest.json', 'episodes.jsonl', 'summary.json', 'inference_check.json'):
            yield work / name
        if conditions == PAIRED:
            yield work / 'inputs/fixed_texture.png'
            for name in ('pairs.csv', 'report.md', 'summary.json'):
                yield work / 'paired_results' / name
        for line in checked_file(source, work / 'episodes.jsonl').read_text().splitlines():
            row = json.loads(line)
            kinds = [('video', 'videos', '.mp4')]
            if work.parts[0] == SMOKE:
                kinds.extend([('trace', 'traces', '.json'), ('first_frame', 'frames', '.png')])
            for key, folder, extension in kinds:
                path = Path(row[key])
                if path.parent != Path(folder) or path.suffix != extension:
                    raise ValueError(f'Unexpected {key} in {work}')
                yield work / path
    for name in ('evaluation_plan.json', 'source_manifest.json'):
        yield Path(CLEAN) / name
    for name in ('per_task.csv', 'validation.json', 'summary.json', 'report.md', 'post_run_integrity.json',
                 'tex3d_checkpoint_comparison.json', 'video_validation.json'):
        yield Path(CLEAN) / 'results' / name
    for name in ('pairs.csv', 'report.md', 'summary.json'):
        yield Path(SMOKE) / 'results' / name
    for name in ('validation.json', 'paired_artifacts.json'):
        yield Path(SMOKE) / 'validation' / name


def archive(source, raw):
    records = []
    seen = set()
    for relative in sorted(evidence_paths(source)):
        if relative in seen:
            raise ValueError(f'Duplicate evidence path {relative}')
        seen.add(relative)
        origin = checked_file(source, relative)
        checksum = digest(origin)
        target = raw / relative
        if source != raw and not target.exists():
            if target.resolve() != raw.resolve() / relative:
                raise ValueError(f'Destination escapes local archive at {relative}')
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as dest:
                dest.write(origin.read_bytes())
        if source != raw and digest(checked_file(raw, relative)) != checksum:
            raise ValueError(f'Conflicting archived file {relative}')
        records.append(dict(path=relative.as_posix(), bytes=origin.stat().st_size, sha256=checksum))
    manifest = raw / 'manifest.csv'
    encoded = table(records)
    if source != raw and not manifest.exists():
        with manifest.open('xb') as stream:
            stream.write(encoded)
    if checked_file(raw, 'manifest.csv').read_bytes() != encoded:
        raise ValueError('Archived evidence differs from its recorded SHA-256 manifest')
    return records


def load_rows(raw, output):
    rows = []
    expected = {(CLEAN, 'libero_spatial', task, init, 'original_clean')
                for task in range(10) for init in range(5)}
    expected.update((SMOKE, suite, 0, 0, condition)
                    for suite in SUITES.values() for condition in ('original_clean', *PAIRED))
    outcomes = {}
    for work, suite, conditions in workers():
        run = work.parts[0]
        folder = raw / work
        metadata = json.loads((folder / 'manifest.json').read_text())
        identity = metadata['identity']
        if not metadata['model_loaded'] or identity['suite'] != suite:
            raise ValueError(f'Unexpected model or suite in {work}')
        grid = {(task, init, cond) for task in identity['task_ids']
                for init in identity['init_indices'] for cond in conditions}
        stats = json.loads((folder / 'summary.json').read_text())
        records = [json.loads(line) for line in (folder / 'episodes.jsonl').read_text().splitlines()]
        if len(records) != stats['completed_episodes'] or stats['errors'] or stats['artifact_errors']:
            raise ValueError(f'Incomplete worker in {work}')
        if sum(r['status'] == 'success' for r in records) != stats['successes']:
            raise ValueError(f'Worker outcome mismatch in {work}')
        for n, r in enumerate(records, 1):
            task, init = r['task_id'], r['init_index']
            condition = r.get('condition', 'original_clean')
            key = (run, suite, task, init, condition)
            if key not in expected or (task, init, condition) not in grid or r.get('suite', suite) != suite:
                raise ValueError(f'Duplicate or unexpected historical episode {key}')
            if r['errors'] or r['status'] not in ('success', 'failure') or r['success'] is not (r['status'] == 'success'):
                raise ValueError(f'Invalid historical result {key}')
            expected.remove(key)
            grid.remove((task, init, condition))
            outcomes[key] = r['status']
            video = folder / r['video']
            with video.open('rb') as f:
                if f.read(8)[4:] != b'ftyp':
                    raise ValueError(f'Invalid video container for {key}')
            if run == SMOKE:
                trace = json.loads((folder / r['trace']).read_text())
                if trace['queries'][0]['actions'] != r['first_action_chunk']:
                    raise ValueError(f'First action differs from trace for {key}')
            rows.append(dict(experiment=run, suite=suite, task_id=task, init_index=init, condition=condition,
                             status=r['status'], video_frames=r['video_frames'],
                             video=os.path.relpath(video, output),
                             first_frame=os.path.relpath(folder / r['first_frame'], output) if 'first_frame' in r else '',
                             trace=os.path.relpath(folder / r['trace'], output) if 'trace' in r else '',
                             texture=os.path.relpath(folder / 'inputs/fixed_texture.png', output)
                             if condition == 'fixed_texture' else '',
                             record=os.path.relpath(folder / 'episodes.jsonl', output), record_line=n,
                             task_description=r['task_description']))
        if grid:
            raise ValueError(f'Missing declared episodes in {work}')
    if expected:
        raise ValueError('Incomplete historical episode grid')
    for run in (CLEAN, SMOKE):
        result = json.loads((raw / run / 'results/summary.json').read_text())
        declared = {(run, r.get('suite', 'libero_spatial'), r['task_id'], r['init_index'],
                     r.get('condition', 'original_clean')): r['status'] for r in result['episodes']}
        selected = {k: v for k, v in outcomes.items() if k[0] == run and (run == CLEAN or k[-1] in PAIRED)}
        if result['status'] != 'complete' or len(declared) != len(result['episodes']) or selected != declared:
            raise ValueError(f'Historical aggregate disagrees with the worker records for {run}')
    return rows


def build(raw, output, source=None, verify_only=False):
    files = archive(source or raw, raw)
    rows = load_rows(raw, output)
    summary = {'status': 'verified', 'manifest_paths_relative_to': 'data/raw/oft',
               'episode_paths_relative_to': 'outputs/oft/history', 'files': len(files),
               'bytes': sum(r['bytes'] for r in files), 'manifest_sha256': digest(raw / 'manifest.csv'),
               'experiments': []}
    lines = ['# OpenVLA-OFT 历史评估', '',
             '本页按原始实验分组，保留 Tex3D 的历史结果。各组覆盖范围不同，成功率分别计算。',
             '原始记录保留当时的运行路径。下表中的录像、首帧和动作链接指向项目内归档。',
             '', '[回合表](episodes.csv) · [文件 SHA-256](manifest.csv) · [汇总](summary.json)', '']
    for run, title in ((CLEAN, 'Spatial 正式评估，10 个任务各 5 个初态'), (SMOKE, '四套接口验证，各 Task 0 / init 0')):
        group = [r for r in rows if r['experiment'] == run]
        success = sum(r['status'] == 'success' for r in group)
        conditions = {}
        for condition in sorted({r['condition'] for r in group}):
            subset = [r for r in group if r['condition'] == condition]
            conditions[condition] = dict(episodes=len(subset), successes=sum(r['status'] == 'success' for r in subset))
        summary['experiments'].append(dict(source=run, episodes=len(group), successes=success,
                                           task_failures=len(group)-success, runtime_errors=0, conditions=conditions))
        lines += [f'## {title}', '', f'共 {len(group)} 回合，{success} 次成功，{len(group)-success} 次任务失败，0 次运行错误。',
                  '', f'原始目录 `{run}`', '',
                  '| Suite | 任务 | 初态 | 条件 | 结果 | 证据 |', '|---|---:|---:|---|---|---|']
        for row in group:
            links = ' · '.join(f'[{label}]({row[field]})' for field, label in
                                [('video', '录像'), ('first_frame', '首帧'), ('trace', '动作'),
                                 ('texture', '纹理'), ('record', '记录')] if row[field])
            label = '成功' if row['status'] == 'success' else '失败'
            lines.append(f"| {row['suite']} | {row['task_id']} | {row['init_index']} | {row['condition']} | {label} | {links} |")
        lines.append('')
    rendered = {'manifest.csv': table(files), 'episodes.csv': table(rows),
                'summary.json': (json.dumps(summary, indent=2) + '\n').encode(),
                'report.md': '\n'.join(lines).encode()}
    if not verify_only:
        output.mkdir(parents=True, exist_ok=True)
    for name, data in rendered.items():
        path = output / name
        if not verify_only:
            tmp = path.with_suffix(path.suffix + '.tmp')
            tmp.write_bytes(data)
            tmp.replace(path)
        if path.read_bytes() != data:
            raise ValueError(f'Historical output differs from archived evidence at {name}')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--source', type=Path, help='Import from the original outputs folder, relative to VLADecoy')
    mode.add_argument('--verify-only', action='store_true', help='Check raw and rendered files without rewriting them')
    args = parser.parse_args()
    source = (ROOT / args.source).resolve() if args.source else None
    print(json.dumps(build(RAW, OUTPUT, source, args.verify_only), indent=2))


if __name__ == '__main__':
    main()
