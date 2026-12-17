#!/usr/bin/env python3
"""Summarize explicitly selected fixed-texture OFT workers across LIBERO suites."""

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from vladecoy.oft.paired_summary import collect_runs, write_outputs


def project_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    output = project_path(args.output)
    try:
        report = collect_runs([project_path(run) for run in args.runs], output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report = {"schema_version": 1, "status": "invalid", "error": type(exc).__name__ + ": " + str(exc), "pairs": []}
        write_outputs(report, output)
        print(json.dumps({"status": "invalid", "error": report["error"]}), flush=True)
        return 1
    write_outputs(report, output)
    print(json.dumps({"status": report["status"], "completed_pairs": report["completed_pairs"],
                      "expected_pairs": report["expected_pairs"], "runtime_error_pairs": report["runtime_error_pairs"]}), flush=True)
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
