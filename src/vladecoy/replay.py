"""Build and run a deterministic, resumable queue from historical evaluation shards."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
import fcntl
import json
from pathlib import Path
import re
import subprocess

from decoy_attack import engine
from decoy_attack.config import Request, SUITES
from decoy_attack.layout import Project

from .integrity import ROOT, sha256
from .recipes import BASELINES, PANEL, SEEDS, seed_name, source, texture
from .results import join, key, metrics, read_table, save, write_table
from .taskwise import HASHES

PROJECT = Project.discover(ROOT)
RESULTS = ROOT / 'outputs/results'


def reference():
    path = RESULTS / 'episodes.csv'
    proof = json.loads((RESULTS / 'verification.json').read_bytes())
    if sha256(path) != proof['episodes_sha256']:
        raise ValueError('Run ./vladecoy rebuild to restore the verified reference')
    data = read_table(path)
    return join(data)


def make_plan(name, mode, suites, tasks, states, conditions=(), seed_override=None):
    """Expand only requested conditions. A paired comparison always includes its control."""
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}', name):
        raise ValueError('Use a simple run name without path separators')
    if mode not in ('evaluate', 'adapt', 'full'):
        raise ValueError(mode)
    external_seed = None
    if seed_override is not None:
        if mode != 'full' or list(suites) != ['spatial']:
            raise ValueError('An external Spatial seed is supported only for a Spatial full-mode run')
        candidate = (ROOT / seed_override).resolve()
        if (candidate.suffix != '.npy' or not candidate.is_file()
                or not candidate.is_relative_to(ROOT / 'outputs/runs')):
            raise ValueError('Spatial seed must be an existing .npy under outputs/runs')
        proof = candidate.with_name('validation.json')
        if not proof.is_file():
            raise ValueError('Spatial seed needs a completed 5000-update validation proof')
        validation = json.loads(proof.read_text())
        if validation.get('passed') is not True or validation.get('optimizer_updates') != 5000:
            raise ValueError('Spatial seed validation did not complete the historical protocol')
        if sha256(candidate) != validation.get('texture_sha256'):
            raise ValueError('Spatial seed differs from its completed validation proof')
        external_seed = dict(path=str(candidate.relative_to(ROOT)), sha256=sha256(candidate),
                             validation_sha256=sha256(proof))
    baseline = reference()
    directory = Path('outputs/runs') / name
    stages = {}
    selected = []
    conditions = set(conditions)
    missing = conditions - set().union(*(PANEL[s] for s in suites))
    if missing:
        raise ValueError(f'No historical coverage for {sorted(missing)} in the requested suites')

    def add(job, request):
        if job not in stages:
            planned = engine.plan(PROJECT, request)
            profile = planned['profile_provenance']
            stages[job] = dict(kind=request.workflow, request=asdict(request), output=request.output,
                               profile=profile['profile'], options_sha256=profile['options_sha256'],
                               version=profile['source_version'], updates=planned['optimizer_updates'])
        return Path(request.output)

    def seed(s):
        if s == 'spatial' and external_seed is not None:
            return Path(external_seed['path'])
        if mode != 'full' or s == 't0':
            return Path('data/raw') / SEEDS[s]
        job = f'seed_{s}'
        folder = directory / job
        if s == 'spatial':
            stages[job] = dict(kind='legacy-spatial-seed', output=str(folder), updates=5000)
        else:
            add(job, Request('seed', s, 0, str(folder)))
        if s in ('goal', 'long'):
            sub = folder / 'canonical_seed'
            stages[f'project_{s}'] = dict(kind='project', stage=str(folder), output=str(sub), updates=0)
            return sub / 'derived_seed.npy'
        return folder / 'final_texture.npy'

    def resolve(s, t, arm):
        if arm in BASELINES:
            return None
        if mode == 'evaluate':
            return str(Path('data/raw') / texture(s, t, arm))
        if arm == 'seed_only':
            return str(seed(s))
        src, label = source(s, t, arm)
        job = f'adapt_{s}_{src:02d}_{label}'
        path = seed(seed_name(s, label))
        request = Request('adapt', s, src, str(directory / job), texture=str(path),
                          strategy='refresh' if label.endswith('refresh') else 'full_phase',
                          updates=1000 if label.endswith('_1000') else 100)
        return str(add(job, request) / 'final_texture.npy')

    for s in suites:
        arms = [a for a in PANEL[s] if not conditions or a in conditions]
        if any(a not in BASELINES for a in arms) and 'clean_decoy' not in arms:
            arms.insert(0, 'clean_decoy')
        for t in tasks:
            for arm in arms:
                atlas = resolve(s, t, arm)
                src, label = source(s, t, arm)
                actual = label if src == t else arm
                shards = defaultdict(list)
                for i in states:
                    row = baseline[s, t, i, arm]
                    shards[row['summary_path']].append(i)
                for ref, ids in shards.items():
                    ids = tuple(sorted(ids))
                    job = f'eval_{s}_{t:02d}_{actual}_{ids[0]:02d}'
                    version = 'current' if s == 'spatial' and actual in ('seed_only', 'universal') else 'auto'
                    request = Request('evaluate', s, t, str(directory / job), texture=atlas, states=ids,
                                      original_scene=arm == 'without_decoy', spatial_version=version)
                    add(job, request)
                    record = stages[job]
                    if record.setdefault('reference', ref) != ref or record['request'] != asdict(request):
                        raise ValueError(f'Conflicting evaluation job: {job}')
                    record.setdefault('conditions', []).append(arm)
                    selected.extend((s, t, i, arm) for i in ids)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError('Empty or duplicate evaluation request')
    outputs = set()
    for job, stage in stages.items():
        dep = stage.get('request', {}).get('texture')
        if dep and not (dep in outputs or (dep.startswith('data/raw/') and (ROOT / dep).is_file())
                        or (external_seed is not None and dep == external_seed['path'])):
            raise FileNotFoundError(f'Unresolved input: {dep}')
        if stage['kind'] != 'evaluate':
            outputs.add(stage['output'] + ('/derived_seed.npy' if stage['kind'] == 'project' else '/final_texture.npy'))
    totals = dict(jobs=dict(Counter(stage['kind'] for stage in stages.values())),
                  updates=sum(stage['updates'] for stage in stages.values()),
                  episodes=sum(len(st['request']['states']) for st in stages.values() if st['kind'] == 'evaluate'),
                  condition_records=len(selected))
    return dict(schema=1, name=name, mode=mode, totals=totals, stages=stages,
                external_seed=external_seed,
                reference_sha256=sha256(RESULTS / 'episodes.csv'))


def input_hashes(plan):
    paths = {s['request']['texture'] for s in plan['stages'].values()
             if (s.get('request', {}).get('texture') or '').startswith('data/raw/')}
    expected = {r['path']: r['sha256'] for r in read_table(ROOT / 'data/manifest.csv')}
    result = {}
    for name in sorted(paths):
        value = sha256(ROOT / name)
        if value != expected[str(Path(name).relative_to('data/raw'))]:
            raise ValueError(f'Historical texture changed: {name}')
        result[name] = value
    return result


def validate_stage(stage):
    folder = ROOT / stage['output']
    kind = stage['kind']
    def read(name):
        return json.loads((folder / name).read_bytes())

    if kind == 'project':
        proof = read('proof.json')
        if (proof['passed'] is not True or proof['derived_seed_file_sha256'] != sha256(folder / 'derived_seed.npy')
                or proof['raw_seed_file_sha256'] != sha256(folder.parent / 'final_texture.npy')):
            raise ValueError(f'Invalid seed projection at {folder}')
        return proof['derived_seed_file_sha256']
    proof = read('validation.json')
    if proof['passed'] is not True or proof['optimizer_updates'] != stage['updates']:
        raise ValueError(f'Invalid completion proof at {folder}')
    if kind == 'legacy-spatial-seed':
        if proof['texture_sha256'] != sha256(folder / 'final_texture.npy'):
            raise ValueError('Spatial seed changed')
        return proof['texture_sha256']
    if (read('launcher_status.json')['status'] != 'complete'
            or proof['summary_sha256'] != sha256(folder / 'summary.json')):
        raise ValueError(f'Unverified result at {folder}')
    saved = read('plan.json')
    saved_request = dict(saved['request'], gpu=None)
    if (saved['profile_provenance']['options_sha256'] != stage['options_sha256']
            or saved_request != json.loads(json.dumps(stage['request']))
            or saved['profile_provenance']['source_version'] != stage['version']):
        raise ValueError('Engine options changed')
    atlas = stage['request']['texture']
    if atlas and sha256(ROOT / atlas) != saved['input_sha256']:
        raise ValueError(f'Changed input at {folder}')
    if kind == 'evaluate':
        if stage['request']['original_scene'] and not (folder / 'original_scene_proof.json').is_file():
            raise ValueError('Missing unmodified scene proof')
        return proof['summary_sha256']
    from .training import array_hashes
    final = folder / 'final_texture.npy'
    if array_hashes(final)['texture_sha256'] != read('summary.json')['texture_sha256']:
        raise ValueError('Adapted texture differs from the completed training record')
    return sha256(final)


def run_stage(stage, gpu):
    if stage['kind'] == 'legacy-spatial-seed':
        subprocess.run(['./decoy', 'legacy-spatial-seed', '--output', stage['output'], '--execute'],
                       cwd=ROOT, check=True)
    elif stage['kind'] == 'project':
        subprocess.run([PROJECT.python, '-B', 'tools/canonicalize_native_seed.py', '--stage', stage['stage'],
                        '--original', 'assets/original_texture.png', '--output', stage['output']], cwd=ROOT, check=True)
    else:
        request = Request(**dict(stage['request'], gpu=gpu))
        engine.execute(PROJECT, request)


def compare(plan, directory):
    expected = reference()
    actual = {}
    comparisons = []
    for stage in plan['stages'].values():
        if stage['kind'] != 'evaluate':
            continue
        doc = json.loads((ROOT / stage['output'] / 'summary.json').read_bytes())
        if doc['status'] != 'complete' or [r['state_id'] for r in doc['episodes']] != list(stage['request']['states']):
            raise ValueError(f"Unfinished evaluation: {stage['output']}")
        spec = stage['request']
        s = next(s for s, v in SUITES.items() if spec['suite'] == v)
        t = spec['task']
        for episode in doc['episodes']:
            i = episode['state_id']
            if episode['complete'] is not True or type(episode['success']) is not bool:
                raise ValueError('Truncated evaluation')
            for arm in stage['conditions']:
                ref = expected[s, t, i, arm]
                if any(episode[h] != ref[h] for h in HASHES):
                    raise ValueError(f'Different initial state: {s}/{t}/{i}/{arm}')
                r = dict(ref, success=str(int(episode['success'])), policy_steps=str(episode['policy_steps']),
                         summary_path=stage['output'] + '/summary.json')
                actual[key(r)] = r
                comparisons.append(dict(suite=s, task_id=t, state_id=i, condition=arm,
                                        reference_success=ref['success'], success=r['success'],
                                        reference_steps=ref['policy_steps'], steps=r['policy_steps']))
    if len(actual) != plan['totals']['condition_records']:
        raise ValueError('Reproduction panel incomplete')
    for (s, t, i, arm), row in actual.items():
        if arm != 'without_decoy':
            row['clean_success'] = actual[s, t, i, 'clean_decoy']['success']
    rows = list(actual.values())
    join(rows, complete=False)
    write_table(directory / 'episodes.csv', rows)
    write_table(directory / 'metrics.csv', metrics(rows))
    write_table(directory / 'historical_metrics.csv', metrics([expected[k] for k in actual]))
    write_table(directory / 'comparison.csv', comparisons)
    differences = sum(r['reference_success'] != r['success'] for r in comparisons)
    steps = sum(r['reference_steps'] != r['steps'] for r in comparisons)
    report = dict(status='different' if differences or steps else 'matched', records=len(actual),
                  outcome_differences=differences, step_count_differences=steps, mode=plan['mode'])
    save(directory / 'comparison.json', report)
    return report


def execute(plan, gpu, resume=False):
    if gpu is None or gpu < 0:
        raise ValueError('Specify --gpu with a free physical GPU')
    if 'seed_spatial' in plan['stages'] and gpu != 1:
        raise ValueError('Legacy Spatial pretraining requires physical GPU 1')
    external_seed = plan.get('external_seed')
    if external_seed and sha256(ROOT / external_seed['path']) != external_seed['sha256']:
        raise ValueError('External Spatial seed changed before queue execution')
    folder = PROJECT.new_output('outputs/runs/' + plan['name'])
    if resume and not (folder / 'plan.json').is_file():
        raise ValueError('Cannot resume a missing plan')
    if not resume and folder.exists():
        raise FileExistsError(f'Use a new name or --resume: {folder}')
    plan['archive_inputs'] = input_hashes(plan)
    # Normalize tuples before checking an on-disk plan.
    plan = json.loads(json.dumps(plan))
    folder.mkdir(parents=True, exist_ok=resume)
    with (folder / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            if json.loads((folder / 'plan.json').read_bytes()) != plan:
                raise ValueError('Requested settings differ from the saved plan')
            done = json.loads((folder / 'completed.json').read_bytes())
        else:
            save(folder / 'plan.json', plan)
            done = {}
            save(folder / 'completed.json', done)
        for name, stage in plan['stages'].items():
            if external_seed and sha256(ROOT / external_seed['path']) != external_seed['sha256']:
                raise ValueError('External Spatial seed changed during queue execution')
            if name in done:
                if validate_stage(stage) != done[name]:
                    raise ValueError(f'Previously accepted output changed: {name}')
                continue
            if (ROOT / stage['output']).exists():
                raise ValueError(f'Unaccepted stage exists. Inspect it before retrying: {name}')
            print(f"[{len(done) + 1}/{len(plan['stages'])}] {name}", flush=True)
            run_stage(stage, gpu)
            done[name] = validate_stage(stage)
            save(folder / 'completed.json', done)
        return compare(plan, folder)
