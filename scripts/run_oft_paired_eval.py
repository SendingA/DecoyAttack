#!/usr/bin/env python3
"""Evaluate original and predetermined fixed textures on the same added decoy."""

import sys

from run_oft_clean_eval import main


if __name__ == "__main__":
    raise SystemExit(main(["--paired-textures", *sys.argv[1:]]))
