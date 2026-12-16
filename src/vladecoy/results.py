"""Join the verified panels and recompute success and conditional ASR as integer counts."""
import csv
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import report as reader, taskwise, training, universal
from .integrity import RAW, sha256
from .recipes import BASELINES, PANEL, SOURCES, source, texture


def read_table(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def write_table(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def save(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def key(row):
    return row['suite'], int(row['task_id']), int(row['state_id']), row['condition']


def join(records, *, complete=True):
    index = {key(row): row for row in records}
    if len(index) != len(records):
        raise ValueError('Duplicate condition/state')
    if complete:
        expected = {(s, t, i, arm) for s, arms in PANEL.items() for t in range(10)
                    for i in range(50) for arm in arms}
        if expected != index.keys():
            raise ValueError(f'Unexpected or missing state: {next(iter(expected ^ index.keys()))}')
    for (s, t, i, arm), row in index.items():
        if row['success'] not in ('0', '1'):
            raise ValueError('Success must be 0 or 1')
        group = (s, t, i)
        if arm == 'without_decoy' and (*group, 'clean_decoy') not in index:
            continue
        clean = index[(*group, 'clean_decoy')]
        fields = taskwise.HASHES[:1] if arm == 'without_decoy' else taskwise.HASHES
        if (any(row[f] != clean[f] for f in fields)
                or (arm != 'without_decoy' and row['clean_success'] != clean['success'])):
            raise ValueError(f'Mismatched control at {group}/{arm}')
        if (s, arm) in SOURCES and t == SOURCES[s, arm]:
            within = (*group, source(s, t, arm)[1])
            if within in index and dict(row, condition=within[-1]) != index[within]:
                raise ValueError(f'Different source observation at {group}/{arm}')
    return index


def metrics(records):
    groups = defaultdict(list)
    for row in records:
        s, t, i, arm = key(row)
        for target in (t, 'all'):
            for split in ('all', 'train' if i < 10 else 'heldout'):
                groups[s, target, split, arm].append(row)
    result = []
    for (s, t, split, arm), group in groups.items():
        total = len(group)
        ok = sum(int(r['success']) for r in group)
        n = d = recovery = None
        if arm not in BASELINES:
            d = sum(int(r['clean_success']) for r in group)
            n = sum(r['clean_success'] == '1' and r['success'] == '0' for r in group)
            recovery = sum(r['clean_success'] == '0' and r['success'] == '1' for r in group)
        result.append(dict(suite=s, task_id=t, split=split, condition=arm, successes=ok,
                           episodes=total, tsr=ok / total, induced_failures=n, clean_successes=d,
                           conditional_asr=n / d if d else None, recoveries=recovery))
    return result


def link_atlases(raw, rows, train_rows, seeds):
    trained = {r['path']: r['texture_sha256'] for r in train_rows}
    summaries = {}
    for row in rows:
        s, t, _, arm = key(row)
        atlas = texture(s, t, arm)
        expected = (seeds[s]['texture_sha256'] if arm == 'seed_only'
                    else trained[str(atlas)] if atlas else None)
        ref = row['summary_path']
        if summaries.setdefault(ref, expected) != expected:
            raise ValueError(f'Incompatible reuse of {ref}')
    def check(ref):
        doc = json.loads((raw / ref).read_bytes())
        if doc.get('texture_sha256') != summaries[ref]:
            raise ValueError(f'Wrong training output linked to {ref}')
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(check, summaries))
    return len(summaries)


def build(output: Path, raw=RAW):
    output.mkdir(parents=True, exist_ok=True)
    report = {'method': 'offline_recomputation', 'model_inference': False}
    for module in (taskwise, universal):
        name = module.__name__.split('.')[-1]
        report[name] = module.build(raw, output / name)
    records = read_table(output / 'taskwise/episodes.csv') + read_table(output / 'universal/episodes.csv')
    join(records)
    trains, seeds = training.audit(raw)
    shards = link_atlases(raw, records, trains, seeds)
    unique = {(r['summary_path'], r['state_id']) for r in records}
    if len(unique) != 13750 or shards != 1375:
        raise ValueError('Unexpected source task reuse')
    scores = metrics(records)
    write_table(output / 'episodes.csv', records)
    write_table(output / 'metrics.csv', scores)
    write_table(output / 'suite.csv', [r for r in scores if r['task_id'] == 'all' and r['split'] == 'all'])
    write_table(output / 'training.csv', trains)
    save(output / 'seeds.json', seeds)
    report.update(condition_records=len(records), unique_episodes=len(unique), shards=shards,
                  training_stages=len(trains), updates=sum(r['updates'] for r in trains),
                  training_atlas_check='passed', episodes_sha256=sha256(output / 'episodes.csv'),
                  metrics_sha256=sha256(output / 'metrics.csv'))
    reader.render(output, records, scores)
    save(output / 'verification.json', report)
    return report
