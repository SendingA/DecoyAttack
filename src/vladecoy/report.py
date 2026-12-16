"""Render a standalone, network-free reader for the matched experiment panels."""
import json
from pathlib import Path

from .integrity import ROOT, RAW, PROOFS
from .recipes import PANEL, SOURCES


def render(output: Path, episodes, scores):
    original = json.loads((RAW / PROOFS.parent / 'results.json').read_bytes())
    payload = {}
    for suite, arms in PANEL.items():
        suite_id = 'libero_' + ('10' if suite == 'long' else suite)
        tasks = original['suites'][suite_id]['tasks']
        payload[suite] = dict(arms=arms, labels=[tasks[str(t)]['instruction'] for t in range(10)],
                              counts={}, episodes={}, sources={a: SOURCES[suite, a] for a in arms
                                                              if (suite, a) in SOURCES})
    for r in scores:
        counts = payload[r['suite']]['counts']
        counts[f"{r['task_id']}/{r['split']}/{r['condition']}"] = [
            r[k] for k in ('successes', 'episodes', 'induced_failures', 'clean_successes', 'recoveries')]
    for row in episodes:
        by_task = payload[row['suite']]['episodes']
        key = f"{row['task_id']}/{row['condition']}"
        by_task.setdefault(key, [None] * 50)[int(row['state_id'])] = [
            int(row['success']), int(row['policy_steps'])]
    data = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).replace('<', r'\u003c')
    template = (ROOT / 'assets/report.html').read_text()
    (output / 'index.html').write_text(template.replace('/*REPORT_DATA*/', data))
