#!/usr/bin/env python3
"""Exercise all plans and the post-run comparator using the archived shards as fixtures."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from decoy_attack.config import Request, SUITES
from decoy_attack.profiles import configuration
from vladecoy.integrity import RAW
from vladecoy.recipes import PANEL, RAW_SEEDS, training_path
from vladecoy.replay import compare, make_plan
from vladecoy.results import read_table, save

OUTPUT = ROOT / 'outputs/validation'


def check_request(item):
    name, stage = item
    if 'request' not in stage:
        return stage['kind']
    request = Request(**stage['request'])
    suite = next(s for s, v in SUITES.items() if v == request.suite)
    if request.workflow == 'evaluate':
        path = RAW / stage['reference']
    elif request.workflow == 'seed':
        path = RAW / RAW_SEEDS[suite] / 'summary.json'
    else:
        arm = name.split('_', 3)[3]
        path = RAW / training_path(suite, request.task, arm) / 'summary.json'
    recorded = json.loads(path.read_bytes())
    historical = recorded['config']
    active, _ = configuration(request)
    differences = {k for k in active.keys() & historical.keys() if active[k] != historical[k]}
    if differences or recorded['status'] != 'complete':
        raise ValueError(f'{name}: {path} differs in {differences}')
    if request.workflow == 'evaluate':
        if list(request.states) != [ep['state_id'] for ep in recorded['episodes']]:
            raise ValueError(f'Wrong shard states for {name}')
        if historical['num_trials_per_task'] != len(request.states):
            raise ValueError(f'Wrong number of trials at {name}')
    return request.workflow


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = {'mode': 'historical_fixtures_only', 'model_inference': False, 'plans': {}}
    for mode, updates in [('evaluate', 0), ('adapt', 22000), ('full', 42000)]:
        plan = make_plan('check', mode, list(PANEL), range(10), range(50))
        totals = plan['totals']
        if totals['episodes'] != 13750 or totals['condition_records'] != 14000 or totals['updates'] != updates:
            raise ValueError('Wrong replay coverage')
        report['plans'][mode] = totals
        save(OUTPUT / f'{mode}_plan.json', plan)
    with ThreadPoolExecutor(6) as pool:
        report['stages'] = dict(Counter(pool.map(check_request, plan['stages'].items())))
    for stage in plan['stages'].values():
        if stage['kind'] == 'evaluate':
            stage['output'] = str(Path('data/raw') / Path(stage['reference']).parent)
    with TemporaryDirectory(dir=OUTPUT) as temporary:
        folder = Path(temporary)
        evaluation = compare(plan, folder)
        if evaluation['status'] != 'matched':
            raise ValueError(evaluation)
        actual = read_table(folder / 'metrics.csv')
        reference = read_table(ROOT / 'outputs/results/metrics.csv')
        if sorted(map(str, actual)) != sorted(map(str, reference)):
            raise ValueError('Offline comparator and reference metrics differ')
        report['fixture_comparison'] = evaluation
        report['verified_metric_rows'] = len(actual)
    save(OUTPUT / 'replay_check.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
