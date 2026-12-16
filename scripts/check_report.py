#!/usr/bin/env python3
"""Offline report checks. Chrome enumerates every panel, Python checks the linked video paths."""
from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile
import json
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vladecoy.results import read_table, save
from vladecoy.recipes import PANEL, source

OUTPUT = ROOT / 'outputs/validation'
REPORT = ROOT / 'outputs/results/index.html'
PROBE = """
<script>
let panels=0, cases=0;
for(const s in data) {
 selectSuite(s);
 for(const t of el('task').options) for(const p of el('split').options) {
  el('task').value=t.value; el('split').value=p.value;scores();
  if(el('scores').innerText.includes('undefined') || el('scores').innerText.includes('NaN')) throw Error(s);
  panels+=el('scores').childElementCount;
 }
 for(const a of data[s].arms.slice(2)) {
  el('arm').value=a;el('videoTask').value=String(data[s].sources[a]??9);el('state').value='49';players();
  if(document.querySelectorAll('video').length!==3) throw Error('Missing players');
  cases++;
 }
}
document.body.dataset.ready=panels+'-'+cases;
</script>"""


def main():
    binary = shutil.which('google-chrome') or shutil.which('chromium')
    if not binary:
        raise RuntimeError('This optional browser check requires Chrome or Chromium')
    files = {row['path'] for row in read_table(ROOT / 'data/rollouts.csv')}
    links = set()
    for s, arms in PANEL.items():
        for arm in arms:
            for task in range(10):
                src, actual = source(s, task, arm)
                folder = actual if task == src else arm
                for i in range(50):
                    links.add(f'{s}/task_{task:02d}/{folder}/state_{i:02d}')
    if links != files:
        raise ValueError('Report media paths differ from the archived rollout index')
    with TemporaryDirectory(dir=OUTPUT) as profile:
        base = [binary, '--headless', '--disable-gpu', '--disable-dev-shm-usage', '--no-first-run',
                '--disable-background-networking', '--user-data-dir=' + profile, '--virtual-time-budget=1500']
        with NamedTemporaryFile('w', dir=REPORT.parent, suffix='.html') as check:
            check.write(REPORT.read_text().replace('</html>', PROBE + '</html>'))
            check.flush()
            dom = subprocess.check_output([*base, '--dump-dom', Path(check.name).as_uri()], timeout=60)
            if b'data-ready="924-20"' not in dom:
                raise RuntimeError('Not all report selections rendered correctly')
        subprocess.run([*base, '--window-size=1320,1430', '--screenshot=' + str(OUTPUT / 'results.png'),
                        REPORT.as_uri()], check=True, timeout=60)
    report = dict(status='passed', metric_rows=924, video_selectors=20, rollout_paths=len(links))
    save(OUTPUT / 'browser.json', report)
    print(report)


if __name__ == '__main__':
    main()
