"""The historical task/condition matrix and the precise atlas dependencies."""
from pathlib import Path

from .taskwise import CONDITIONS
from .universal import CAMPAIGNS, DECOY, TEX

PANEL = {s: ('without_decoy', *arms, 'universal') + (('universal_1000',) if s == 'long' else ())
         for s, arms in CONDITIONS.items()}
SOURCES = {(c.suite, c.condition): c.source for c in CAMPAIGNS}
BASELINES = ('without_decoy', 'clean_decoy')
OBJECT_PILOT = TEX / 'object_seed_ablation_tasks0_6_20261021_01'
OBJECT_ALL = TEX / 'object_seed_ablation_all10_20261021_01'
NATIVE = {'goal': DECOY / 'goal_native_seed_all10_20261024_02',
          'long': DECOY / 'long_native_seed_all10_20261024_01'}
SEEDS = {
    'spatial': TEX / 'spatial_seed_only_all10_20261021_01/inputs/seed_texture.npy',
    'object': OBJECT_PILOT / 'jobs/b_seed_5000/attempt_001/final_texture.npy',
    't0': OBJECT_ALL / 'inputs/t0_seed.npy',
    **{s: p / 'jobs/task0_seed_5000/attempt_001/canonical_seed/derived_seed.npy'
       for s, p in NATIVE.items()},
}
RAW_SEEDS = {
    'object': SEEDS['object'].parent,
    'goal': DECOY / 'goal_native_seed_all10_20261023_01/jobs/goal_task0_seed_5000/attempt_001',
    'long': SEEDS['long'].parents[1],
}


def source(suite: str, task: int, condition: str) -> tuple[int, str]:
    """Universal panels reuse the source task's original within-task evaluation."""
    if condition not in PANEL[suite] or task not in range(10):
        raise ValueError(f'No historical recipe: {suite}/{task}/{condition}')
    if (suite, condition) in SOURCES:
        return SOURCES[suite, condition], condition.replace('universal', 'full_phase')
    return task, condition


def seed_name(suite: str, condition: str) -> str:
    if condition.startswith('A_'):
        return 'spatial'
    if condition.startswith('C_'):
        return 't0'
    return suite


def training_path(suite: str, task: int, condition: str) -> Path:
    if condition in BASELINES or condition == 'seed_only':
        raise ValueError('No adaptation in this condition')
    task, arm = source(suite, task, condition)
    job = f'task_{task:02d}_{arm}_train'
    attempt = 'attempt_001'
    if suite == 'spatial':
        if task == 0:
            return TEX / f'added_decoy_adaptation_{arm}_20261019_03/train'
        run = TEX / 'added_decoy_spatial_tasks1_9_20261019_01'
    elif suite == 'object':
        if arm.startswith('A_'):
            run = TEX / 'added_decoy_other_suites_20261020_01/libero_object'
            job = job.replace('_A_', '_')
        else:
            run = OBJECT_PILOT if task in (0, 6) else OBJECT_ALL
            job = ('c_' if arm.startswith('C_') else 'b_') + job.replace('_C_', '_')
    elif arm == 'full_phase_1000':
        run = TEX / 'long_all10_full_phase_1000_20261117_01'
        job = f'task_{task:02d}_train_1000'
        if task == 8:
            attempt = 'attempt_002'  # first attempt interrupted before producing an atlas
    else:
        run = NATIVE[suite]
    return run / 'jobs' / job / attempt


def texture(suite: str, task: int, condition: str) -> Path | None:
    if condition in BASELINES:
        return None
    if condition == 'seed_only':
        return SEEDS[suite]
    return training_path(suite, task, condition) / 'final_texture.npy'
