#!/usr/bin/env python3
"""Copy the accepted episode files without modifying experiment directories."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vladecoy.rollouts import process

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Parent of DecoyAttack and tex3d_runtime')
    print(process(parser.parse_args().source.resolve()))
