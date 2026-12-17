#!/usr/bin/env python3
"""Build a standalone, offline OpenVLA-OFT report from the historical episode table."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'outputs/oft/history'
TEMPLATE = ROOT / 'assets/oft_report.html'
EXPERIMENTS = {'oft_clean_eval_20261216': 'formal', 'oft_fixed_texture_20261216_01': 'smoke'}


def build():
    data = {'formal': [], 'smoke': []}
    expected = {('formal', 'libero_spatial', str(t), str(i), 'original_clean')
                for t in range(10) for i in range(5)}
    expected.update(('smoke', suite, '0', '0', condition)
                    for suite in ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
                    for condition in ('original_clean', 'clean_decoy', 'fixed_texture'))
    with (FOLDER / 'episodes.csv').open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            group = EXPERIMENTS[row['experiment']]
            key = (group, row['suite'], row['task_id'], row['init_index'], row['condition'])
            if key not in expected or row['status'] not in ('success', 'failure'):
                raise ValueError(f'Unexpected or duplicate historical episode {key}')
            expected.remove(key)
            for field in ('video', 'first_frame', 'trace', 'texture', 'record'):
                link = row[field]
                if not link and field not in ('video', 'record'):
                    continue
                path = (FOLDER / link).resolve()
                if (Path(link).is_absolute() or not path.is_relative_to(ROOT / 'data/raw/oft' / row['experiment'])
                        or not path.is_file() or not path.stat().st_size):
                    raise ValueError(f'Invalid local {field} link for {key}')
            data[group].append(row)
    if expected:
        raise ValueError('Missing historical episodes')
    template = TEMPLATE.read_text(encoding='utf-8')
    if template.count('/*OFT_DATA*/') != 1:
        raise ValueError('Invalid OFT report template')
    encoded = json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('<', r'\u003c')
    document = template.replace('/*OFT_DATA*/', encoded)
    output = FOLDER / 'index.html'
    temporary = output.with_suffix('.tmp')
    temporary.write_text(document, encoding='utf-8')
    temporary.replace(output)
    print(json.dumps({'report': str(output.relative_to(ROOT)), 'formal': len(data['formal']),
                      'smoke': len(data['smoke'])}))


if __name__ == '__main__':
    build()
