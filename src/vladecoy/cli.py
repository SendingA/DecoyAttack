"""OpenVLA and OpenVLA-OFT on LIBERO. Offline audit and GPU evaluation."""
import argparse
import json
import subprocess
import sys

from decoy_attack.config import state_ids

from . import replay, results, rollouts, supplement
from .integrity import ROOT, RAW, verify_archive, verify_assets
from .recipes import PANEL
from .oft import cli as oft_cli
from . import object_tasks_cli


def parser():
    p = argparse.ArgumentParser(prog='vladecoy', description=__doc__)
    cmd = p.add_subparsers(dest='command', required=True)
    oft_cli.add_parser(cmd)
    object_tasks_cli.add_parser(cmd)
    cmd.add_parser('rebuild', help='Recompute task, suite and supplemental tables from the archived episodes')
    verify = cmd.add_parser('verify', help='Hash all saved evidence, and optionally model weights and LIBERO')
    verify.add_argument('--assets', action='store_true')
    verify.add_argument('--rollouts', action='store_true', help='Recheck the per-episode trajectory, video, image and JSON files')
    cmd.add_parser('devices', help='Read physical GPU availability using the original exclusive guard')
    q = cmd.add_parser('replay', help='Plan or execute training and native evaluation')
    q.add_argument('--name', default='openvla_all', help='Directory name beneath outputs/runs')
    q.add_argument('--mode', choices=['evaluate', 'adapt', 'full'], default='evaluate',
                   help='Use archived final textures, retrain from archived seeds, or include seed training')
    q.add_argument('--suite', choices=list(PANEL), nargs='+', default=list(PANEL))
    q.add_argument('--tasks', default='0-9')
    q.add_argument('--states', default='0-49')
    q.add_argument('--conditions', nargs='+', choices=sorted(set().union(*PANEL.values())))
    q.add_argument('--gpu', type=int)
    q.add_argument('--seed-path', help='Completed new Spatial 5000-update seed for full-mode replay')
    q.add_argument('--execute', action='store_true')
    q.add_argument('--resume', action='store_true', help='Revalidate and skip accepted stages')
    q.add_argument('--json', action='store_true', help='Show full ordered job definitions')
    return p


def devices():
    from decoy_attack.engine import helpers
    helpers(replay.PROJECT)
    import decoy_gpu_admission as admission
    indices = subprocess.check_output(['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'],
                                      text=True, timeout=15).splitlines()
    rows = []
    for index in map(int, indices):
        record = admission.query_gpu(index)
        try:
            record = admission.admit_gpu(index, expected_uuid=record['gpu_uuid'])
        except admission.GPUAdmissionError as error:
            record.update(admitted=False, reason=str(error))
        rows.append(record)
    return {'available': [r['physical_gpu'] for r in rows if r['admitted']], 'devices': rows}


def invoke(args):
    if args.command == 'oft':
        return oft_cli.invoke(args)
    if args.command == 'object-tasks':
        return object_tasks_cli.invoke(args)
    if args.command == 'devices':
        return devices()
    if args.command == 'rebuild':
        report = results.build(ROOT / 'outputs/results')
        extra = supplement.build(RAW, ROOT / 'outputs/supplement')
        return dict(report, supplementary_rows=extra['rows'])
    if args.command == 'verify':
        report = {'archive': verify_archive()}
        if args.rollouts:
            report['rollouts'] = rollouts.process()
        if args.assets:
            report['assets'] = verify_assets()
        return report
    tasks = state_ids(args.tasks)
    if max(tasks) > 9:
        raise ValueError('Tasks must be in 0..9')
    if args.resume and not args.execute:
        raise ValueError('--resume requires --execute')
    if len(set(args.suite)) != len(args.suite):
        raise ValueError('Duplicate suite')
    plan = replay.make_plan(args.name, args.mode, args.suite, tasks, state_ids(args.states),
                            args.conditions or (), seed_override=args.seed_path)
    if args.execute:
        return replay.execute(plan, args.gpu, args.resume)
    if not args.json:
        plan.pop('stages')
    return dict(plan, executed=False)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        report = invoke(args)
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        if args.command == 'oft':
            return 0 if report.get('status') in ('complete', 'planned', 'ready', 'verified') else 1
        return 1 if report.get('status') == 'different' else 0
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError, KeyError) as error:
        print(f'VLADecoy: {error}', file=sys.stderr)
        return 2
